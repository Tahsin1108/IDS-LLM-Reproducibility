"""
Phase 5 analysis: semantic faithfulness of the generated reports from the two
NLI models' judgements.

Pre-specified decisions (fixed before the NLI results were seen):
  * Primary judgement = ensemble: mean of the two models' class probabilities, argmax.
    Each model on its own is reported as a sensitivity analysis.
  * Claims labelled limitation/meta (statements about the report itself) and the
    final claim of a report cut off mid-sentence are excluded from the primary metrics
    and reported separately.
  * Report-level metrics: share of a report's claims that are entailed (supported),
    and whether a report has at least one contradicted claim.

Usage: python analyse_nli.py <claims.csv> <nli_dir> <unsw_strict.csv> <cic_strict.csv> <out_dir>
"""
import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest, fisher_exact, mannwhitneyu
from statsmodels.stats.contingency_tables import cochrans_q
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.proportion import proportion_confint

LABELS = ["entailment", "neutral", "contradiction"]
CFG_ORDER = ["A0", "A1", "A2", "A3", "A4", "C"]
CFG_NAME = {"A0": "A0 Template", "A1": "A1 Unconstrained", "A2": "A2 No SHAP", "A3": "A3 Full Evidence",
            "A4": "A4 Verified", "C": "C Submitted CIC prompt"}
LLM_CFGS = ["A1", "A2", "A3", "C"]
SEED = 42


def pct(k, n):
    if n == 0:
        return "n/a"
    lo, hi = proportion_confint(k, n, method="wilson")
    return f"{100 * k / n:.1f}% [{100 * lo:.1f}, {100 * hi:.1f}]"


def boot_mean(x, B=2000, seed=SEED):
    x = np.asarray(x, float)
    if len(x) == 0:
        return "n/a"
    rng = np.random.default_rng(seed)
    bs = rng.choice(x, size=(B, len(x)), replace=True).mean(1)
    return f"{100 * x.mean():.1f}% [{100 * np.percentile(bs, 2.5):.1f}, {100 * np.percentile(bs, 97.5):.1f}]"


def load(claims_path, nli_dir):
    c = pd.read_csv(claims_path, low_memory=False)
    for tag in ("deberta", "roberta"):
        r = pd.read_csv(Path(nli_dir) / f"nli_{tag}.csv.gz")
        r = r.rename(columns={k: f"{tag}_{k}" for k in r.columns if k != "claim_id"})
        c = c.merge(r, on="claim_id", how="left", validate="one_to_one")
    assert c.deberta_label.notna().all() and c.roberta_label.notna().all()
    for lab in LABELS:
        c[f"ens_p_{lab}"] = (c[f"deberta_p_{lab}"] + c[f"roberta_p_{lab}"]) / 2
    c["ens_label"] = np.array(LABELS)[c[[f"ens_p_{l}" for l in LABELS]].values.argmax(1)]
    c["models_agree"] = c.deberta_label == c.roberta_label
    c["primary"] = c.control.isin(["none", "positive"]) & ~c.truncated_final_claim & (c.claim_type != "limitation/meta")
    return c


def controls_table(c):
    rows = []
    pos = c[(c.control == "positive") & ~c.truncated_final_claim]
    neg = c[c.control == "negative"]
    for judge in ("ens", "deberta", "roberta"):
        col = f"{judge}_label"
        for ds in ("UNSW-NB15", "CIC-IDS2017"):
            for cfg in ("A0", "A4"):
                x = pos[(pos.dataset == ds) & (pos.configuration == cfg)]
                x = x[x.claim_type != "limitation/meta"]
                rows.append({"Judge": judge, "Dataset": ds, "Control": f"positive: {cfg} template claims",
                             "n": len(x), "Entailed": pct(int((x[col] == "entailment").sum()), len(x)),
                             "Contradicted": pct(int((x[col] == "contradiction").sum()), len(x))})
            for p in sorted(neg.perturbation.unique()):
                x = neg[(neg.dataset == ds) & (neg.perturbation == p)]
                rows.append({"Judge": judge, "Dataset": ds, "Control": f"negative: planted {p} error",
                             "n": len(x), "Entailed": pct(int((x[col] == "entailment").sum()), len(x)),
                             "Contradicted": pct(int((x[col] == "contradiction").sum()), len(x))})
            for kind in ("rounding-raw", "rounding-canonicalised"):
                x = c[(c.dataset == ds) & (c.control == kind)]
                if len(x):
                    rows.append({"Judge": judge, "Dataset": ds,
                                 "Control": f"positive: correct numbers rounded ({kind[9:]})", "n": len(x),
                                 "Entailed": pct(int((x[col] == "entailment").sum()), len(x)),
                                 "Contradicted": pct(int((x[col] == "contradiction").sum()), len(x))})
        # balanced accuracy of "entailed" vs "not entailed" on the controls, both datasets
        xp = pos[pos.claim_type != "limitation/meta"]
        tpr = (xp[col] == "entailment").mean()
        tnr = (neg[col] != "entailment").mean()
        rows.append({"Judge": judge, "Dataset": "both", "Control": "balanced accuracy (supported vs not)",
                     "n": len(xp) + len(neg), "Entailed": f"{100 * (tpr + tnr) / 2:.1f}%", "Contradicted": ""})
    return pd.DataFrame(rows)


def claim_level(c):
    rows = []
    x = c[c.primary]
    for judge in ("ens", "deberta", "roberta"):
        for ds in ("UNSW-NB15", "CIC-IDS2017"):
            for cfg in CFG_ORDER:
                y = x[(x.dataset == ds) & (x.configuration == cfg)]
                if not len(y):
                    continue
                n = len(y)
                rows.append({"Judge": judge, "Dataset": ds, "Configuration": CFG_NAME[cfg], "Claims": n,
                             **{f"{l.capitalize()}": pct(int((y[f'{judge}_label'] == l).sum()), n) for l in LABELS},
                             "Models agree": pct(int(y.models_agree.sum()), n) if judge == "ens" else ""})
    return pd.DataFrame(rows)


def by_type(c):
    x = c[c.control.isin(["none", "positive"]) & ~c.truncated_final_claim]
    rows = []
    for (ds, cfg, t), y in x.groupby(["dataset", "configuration", "claim_type"]):
        n = len(y)
        rows.append({"Dataset": ds, "Configuration": CFG_NAME[cfg], "Claim type": t, "Claims": n,
                     **{l.capitalize(): pct(int((y.ens_label == l).sum()), n) for l in LABELS}})
    return pd.DataFrame(rows)


def report_level(c):
    x = c[c.primary]
    g = x.groupby(["dataset", "configuration", "event_id"])
    rep = pd.DataFrame({
        "n_claims": g.size(),
        "supported_share": g.apply(lambda y: (y.ens_label == "entailment").mean()),
        "any_contradiction": g.apply(lambda y: (y.ens_label == "contradiction").any()),
        "any_contradiction_both_models": g.apply(lambda y: ((y.deberta_label == "contradiction") &
                                                            (y.roberta_label == "contradiction")).any()),
        "classification_correct": g.classification_correct.first(),
    }).reset_index()
    return rep


def report_tables(rep):
    rows, corr_rows = [], []
    for ds in ("UNSW-NB15", "CIC-IDS2017"):
        for cfg in CFG_ORDER:
            y = rep[(rep.dataset == ds) & (rep.configuration == cfg)]
            if not len(y):
                continue
            rows.append({"Dataset": ds, "Configuration": CFG_NAME[cfg], "Reports": len(y),
                         "Mean share of claims supported": boot_mean(y.supported_share),
                         "Reports with no contradicted claim": pct(int((~y.any_contradiction).sum()), len(y)),
                         "No claim contradicted by both models": pct(int((~y.any_contradiction_both_models).sum()), len(y))})
            if cfg in LLM_CFGS:
                a, b = y[y.classification_correct], y[~y.classification_correct]
                p_f = fisher_exact([[int(a.any_contradiction.sum()), int((~a.any_contradiction).sum())],
                                    [int(b.any_contradiction.sum()), int((~b.any_contradiction).sum())]])[1]
                p_u = mannwhitneyu(a.supported_share, b.supported_share).pvalue
                corr_rows.append({"Dataset": ds, "Configuration": CFG_NAME[cfg],
                                  "Supported share, correct": f"{100 * a.supported_share.mean():.1f}%",
                                  "Supported share, misclassified": f"{100 * b.supported_share.mean():.1f}%",
                                  "Mann-Whitney p": round(p_u, 4),
                                  "No contradiction, correct": pct(int((~a.any_contradiction).sum()), len(a)),
                                  "No contradiction, misclassified": pct(int((~b.any_contradiction).sum()), len(b)),
                                  "Fisher p": round(p_f, 4)})
    return pd.DataFrame(rows), pd.DataFrame(corr_rows)


def tests(rep):
    om, pw = [], []
    for ds in ("UNSW-NB15", "CIC-IDS2017"):
        fam = [f for f in LLM_CFGS if ((rep.dataset == ds) & (rep.configuration == f)).any()]
        wide = rep[rep.dataset == ds].pivot(index="event_id", columns="configuration",
                                            values="any_contradiction")[fam].dropna()
        ok = (~wide.astype(bool)).astype(int)
        q = cochrans_q(ok.values)
        om.append({"Dataset": ds, "Metric": "report has no contradicted claim", "Configurations": ", ".join(fam),
                   "Reports": len(ok), "Cochran's Q": round(q.statistic, 2), "df": len(fam) - 1, "p": f"{q.pvalue:.2e}"})
        pairs = list(itertools.combinations(fam, 2))
        res = []
        for a, b in pairs:
            b10 = int(((ok[a] == 1) & (ok[b] == 0)).sum())
            b01 = int(((ok[a] == 0) & (ok[b] == 1)).sum())
            res.append((b10, b01, 1.0 if b10 + b01 == 0 else binomtest(b10, b10 + b01, 0.5).pvalue))
        adj = multipletests([r[2] for r in res], method="holm")[1]
        for (a, b), (b10, b01, p), pa in zip(pairs, res, adj):
            pw.append({"Dataset": ds, "Comparison": f"{CFG_NAME[a]} vs {CFG_NAME[b]}", "Only first clean": b10,
                       "Only second clean": b01, "Exact McNemar p": f"{p:.2e}", "Holm-adjusted p": f"{pa:.2e}"})
        # supported share: Friedman-like paired comparison A3 vs others via Wilcoxon would also work;
    return pd.DataFrame(om), pd.DataFrame(pw)


def vs_strict(rep, unsw_strict, cic_strict):
    s = pd.concat([pd.read_csv(unsw_strict).assign(dataset="UNSW-NB15"),
                   pd.read_csv(cic_strict).assign(dataset="CIC-IDS2017")])
    s["configuration"] = s.configuration_id.str.split("_").str[0]
    m = rep.merge(s[["dataset", "configuration", "event_id", "strict_r2_pass"]],
                  on=["dataset", "configuration", "event_id"], how="inner")
    m = m[m.configuration.isin(LLM_CFGS)]
    rows = []
    for (ds, cfg), y in m.groupby(["dataset", "configuration"]):
        t = pd.crosstab(y.strict_r2_pass.astype(bool), y.any_contradiction.astype(bool))
        t = t.reindex(index=[True, False], columns=[True, False], fill_value=0)
        rows.append({"Dataset": ds, "Configuration": CFG_NAME[cfg],
                     "Strict pass, NLI clean": int(t.loc[True, False]), "Strict pass, NLI contradiction": int(t.loc[True, True]),
                     "Strict fail, NLI clean": int(t.loc[False, False]), "Strict fail, NLI contradiction": int(t.loc[False, True]),
                     "Supported share | strict pass": f"{100 * y[y.strict_r2_pass.astype(bool)].supported_share.mean():.1f}%",
                     "Supported share | strict fail": f"{100 * y[~y.strict_r2_pass.astype(bool)].supported_share.mean():.1f}%"})
    return pd.DataFrame(rows)


def main(claims_path, nli_dir, unsw_strict, cic_strict, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    c = load(claims_path, nli_dir)
    c.to_csv(out / "nli_claim_level.csv.gz", index=False, compression="gzip")
    ctrl = controls_table(c)
    ctrl.to_csv(out / "table_nli_controls.csv", index=False)
    cl = claim_level(c)
    cl.to_csv(out / "table_nli_claim_level.csv", index=False)
    by_type(c).to_csv(out / "table_nli_by_claim_type.csv", index=False)
    rep = report_level(c)
    rep.to_csv(out / "nli_report_level.csv", index=False)
    rt, corr = report_tables(rep)
    rt.to_csv(out / "table_nli_report_level.csv", index=False)
    corr.to_csv(out / "table_nli_by_correctness.csv", index=False)
    om, pw = tests(rep)
    om.to_csv(out / "table_nli_omnibus_tests.csv", index=False)
    pw.to_csv(out / "table_nli_pairwise_mcnemar_holm.csv", index=False)
    vs = vs_strict(rep, unsw_strict, cic_strict)
    vs.to_csv(out / "table_nli_vs_strict_checker.csv", index=False)
    agree = c[c.primary].groupby(["dataset", "configuration"]).models_agree.mean().mul(100).round(1)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 20)
    for name, t in [("CONTROLS", ctrl[ctrl.Judge == "ens"]), ("CLAIM LEVEL", cl[cl.Judge == "ens"]),
                    ("REPORT LEVEL", rt), ("BY CORRECTNESS", corr), ("OMNIBUS", om), ("PAIRWISE", pw),
                    ("VS STRICT", vs)]:
        print(f"\n===== {name}\n{t.to_string(index=False)}")
    print("\nmodel agreement (%):\n", agree.unstack(0).to_string())
    return c, rep


if __name__ == "__main__":
    main(*sys.argv[1:6])
