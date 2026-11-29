"""
Statistics and manuscript tables for the strict factual-consistency check.

Reads strict_factual_report_level.csv (from strict_factual_check.py), the
original lexical report-level metrics, and the A4 verifier audit; writes:

  table_strict_factual_by_config.csv     rates + Wilson 95% CIs per configuration
  table_strict_factual_by_correctness.csv  same, split correct / misclassified,
                                           with Fisher exact tests
  table_lexical_vs_strict.csv            original lexical indicator next to the
                                           strict checks
  table_omnibus_tests.csv                Cochran's Q across A0-A4
  table_pairwise_mcnemar_holm.csv        exact McNemar, Holm-adjusted
  table_a3_verifier_crosstab.csv         A3 strict result vs. A4 fallback
  table_failure_types.csv                failure categories per configuration

Usage:
  python strict_factual_stats.py --results out/strict_factual_report_level.csv \
      --lexical path/to/A0_A4_report_level_metrics_v2.csv \
      --verifier path/to/A4_verifier_audit.csv --out out
"""
import argparse
import itertools
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest, fisher_exact
from statsmodels.stats.contingency_tables import cochrans_q
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.proportion import proportion_confint

ORDER = ["A0 Template", "A1 Unconstrained", "A2 No SHAP", "A3 Full Evidence", "A4 Verified"]

METRICS = [
    ("strict_r2_pass", "All five R2 checks pass"),
    ("label_ok", "Correct predicted label, no conflict"),
    ("stage_ok", "Correct attack stage, no conflict"),
    ("action_ok", "Correct action, no unsupported remediation"),
    ("risk_ok", "Correct risk score, no conflict"),
    ("features_ok", "Only in-evidence features"),
    ("strict_extended_pass", "Extended check passes"),
    ("strict_r2_pass_explicit_stage", "Sensitivity: R2 checks with stage named explicitly"),
]
DETAIL = [
    ("stage_correct", "Stage stated"),
    ("stage_conflict", "Stage contradicted"),
    ("label_correct", "Label stated"),
    ("label_conflict", "Label contradicted"),
    ("risk_conflict", "Risk score contradicted"),
    ("risk_language_conflict", "Risk wording contradicts zone"),
    ("zone_correct", "Policy zone stated"),
    ("confidence_correct", "Confidence stated correctly"),
    ("confidence_conflict", "Confidence contradicted"),
    ("review_correct", "Human-review decision correct"),
    ("direction_flipped", "SHAP direction reversed"),
    ("fabricated_indicator", "Fabricated IP/port/CVE/tool"),
    ("unobserved_entity_reference", "Refers to unobserved entity"),
    ("overclaim", "Overclaims prediction as fact"),
]


def wilson(k, n):
    lo, hi = proportion_confint(k, n, alpha=0.05, method="wilson")
    return 100 * k / n, 100 * lo, 100 * hi


def fmt(k, n):
    p, lo, hi = wilson(k, n)
    return f"{p:.1f}% [{lo:.1f}, {hi:.1f}]"


def exact_mcnemar(a, b):
    b10 = int(((a == 1) & (b == 0)).sum())
    b01 = int(((a == 0) & (b == 1)).sum())
    n = b10 + b01
    p = 1.0 if n == 0 else binomtest(b10, n, 0.5).pvalue
    return b10, b01, p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--lexical", required=True)
    ap.add_argument("--verifier", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out)
    d = pd.read_csv(args.results)
    d["configuration"] = pd.Categorical(d["configuration"], ORDER, ordered=True)

    # 1. Rates per configuration --------------------------------------------
    rows = []
    for col, name in METRICS + DETAIL:
        row = {"Metric": name, "column": col}
        for cfg in ORDER:
            x = d.loc[d.configuration == cfg, col].astype(bool)
            row[cfg] = fmt(int(x.sum()), len(x))
        rows.append(row)
    cov = {"Metric": "Mean coverage of the five supplied features", "column": "feature_coverage"}
    for cfg in ORDER:
        v = d.loc[d.configuration == cfg, "feature_coverage"]
        cov[cfg] = "n/a (no features supplied)" if v.isna().all() else f"{100 * v.mean():.1f}%"
    rows.append(cov)
    pd.DataFrame(rows).to_csv(out / "table_strict_factual_by_config.csv", index=False)

    # 2. Correct vs misclassified events --------------------------------------
    rows = []
    for col, name in METRICS:
        for cfg in ORDER:
            x = d[d.configuration == cfg]
            c = x.loc[x.classification_correct, col].astype(bool)
            m = x.loc[~x.classification_correct, col].astype(bool)
            table = [[c.sum(), len(c) - c.sum()], [m.sum(), len(m) - m.sum()]]
            p = fisher_exact(table)[1] if (c.nunique() > 1 or m.nunique() > 1 or c.iloc[0] != m.iloc[0]) else 1.0
            rows.append({"Metric": name, "Configuration": cfg,
                         "Correct predictions (n=150)": fmt(int(c.sum()), len(c)),
                         "Misclassified (n=150)": fmt(int(m.sum()), len(m)),
                         "Fisher exact p": round(p, 4)})
    pd.DataFrame(rows).to_csv(out / "table_strict_factual_by_correctness.csv", index=False)

    # 3. Lexical indicator vs strict checks -----------------------------------
    lex = pd.read_csv(args.lexical)
    lex_map = dict(zip(
        ["A0_deterministic_template", "A1_unconstrained_full", "A2_constrained_no_shap",
         "A3_constrained_full", "A4_verified_full"], ORDER))
    lex["configuration"] = lex.configuration_id.map(lex_map)
    rows = []
    for cfg in ORDER:
        lx = lex[lex.configuration == cfg]
        x = d[d.configuration == cfg]
        rows.append({
            "Configuration": cfg,
            "Original lexical unsupported-claim indicator": fmt(int(lx.automatic_unsupported_claim_flag.sum()), len(lx)),
            "Strict: fails at least one R2 check": fmt(int((~x.strict_r2_pass).sum()), len(x)),
            "Strict: fails extended check": fmt(int((~x.strict_extended_pass).sum()), len(x)),
            "Strict: contradicts the evidence (any conflict, reversal or fabrication)": fmt(int((
                x.label_conflict | x.stage_conflict | x.risk_conflict | x.action_conflict |
                x.confidence_conflict | x.zone_conflict | x.risk_language_conflict | x.direction_flipped |
                x.out_of_evidence_features | x.fabricated_indicator | x.unobserved_entity_reference).sum()), len(x)),
            "Strict: omits a required fact only": fmt(int((~x.strict_extended_pass & ~(
                x.label_conflict | x.stage_conflict | x.risk_conflict | x.action_conflict |
                x.confidence_conflict | x.zone_conflict | x.risk_language_conflict | x.direction_flipped |
                x.out_of_evidence_features | x.fabricated_indicator | x.unobserved_entity_reference)).sum()), len(x)),
        })
    pd.DataFrame(rows).to_csv(out / "table_lexical_vs_strict.csv", index=False)

    # 4. Omnibus and pairwise tests ------------------------------------------
    rows, prow = [], []
    for col, name in [("strict_r2_pass", "All five R2 checks pass"), ("strict_extended_pass", "Extended check passes"),
                      ("stage_ok", "Correct attack stage")]:
        wide = d.pivot(index="event_id", columns="configuration", values=col).astype(int)[ORDER]
        q = cochrans_q(wide.values)
        rows.append({"Metric": name, "Cochran's Q": round(q.statistic, 2), "df": len(ORDER) - 1,
                     "p": f"{q.pvalue:.2e}"})
        pairs = list(itertools.combinations(ORDER, 2))
        res = [exact_mcnemar(wide[a].values, wide[b].values) for a, b in pairs]
        adj = multipletests([r[2] for r in res], method="holm")[1]
        for (a, b), (b10, b01, p), pa in zip(pairs, res, adj):
            prow.append({"Metric": name, "Comparison": f"{a} vs {b}",
                         f"Only first passes": b10, f"Only second passes": b01,
                         "Exact McNemar p": f"{p:.2e}", "Holm-adjusted p": f"{pa:.2e}",
                         "Significant (alpha=0.05)": pa < 0.05})
    pd.DataFrame(rows).to_csv(out / "table_omnibus_tests.csv", index=False)
    pd.DataFrame(prow).to_csv(out / "table_pairwise_mcnemar_holm.csv", index=False)

    # 5. A3 strict result vs the original A4 verifier decision ----------------
    au = pd.read_csv(args.verifier)[["event_id", "verifier_fallback_triggered", "raw_structural_pass", "raw_all_five_shap_mentions"]]
    a3 = d[d.configuration_id == "A3_constrained_full"].drop(columns=["verifier_fallback_triggered"], errors="ignore").merge(au, on="event_id")
    ct = pd.crosstab(a3.strict_extended_pass.map({True: "A3 passes strict extended check", False: "A3 fails strict extended check"}),
                     a3.verifier_fallback_triggered.map({True: "A4 verifier rejected A3 (fallback)", False: "A4 verifier accepted A3"}),
                     margins=True, margins_name="Total")
    ct.to_csv(out / "table_a3_verifier_crosstab.csv")

    # 6. Failure categories ----------------------------------------------------
    cats = (d.dropna(subset=["failure_reasons"]).assign(r=lambda x: x.failure_reasons.str.split(r" \| "))
            .explode("r").assign(category=lambda x: x.r.str.replace(r":.*", "", regex=True).str.replace(r" \(.*", "", regex=True)))
    miss = []
    for cfg in ORDER:
        x = d[d.configuration == cfg]
        miss += [{"configuration": cfg, "category": "stage not stated", "n": int((~x.stage_correct).sum())},
                 {"configuration": cfg, "category": "label not stated", "n": int((~x.label_correct).sum())},
                 {"configuration": cfg, "category": "risk score not stated", "n": int((~x.risk_correct).sum())},
                 {"configuration": cfg, "category": "confidence not stated", "n": int((~x.confidence_correct).sum())},
                 {"configuration": cfg, "category": "policy zone not stated", "n": int((~x.zone_correct).sum())}]
    ft = pd.concat([cats.groupby(["configuration", "category"], observed=True).size().rename("n").reset_index(),
                    pd.DataFrame(miss)])
    ft = ft[ft.n > 0].pivot_table(index="category", columns="configuration", values="n", aggfunc="sum", fill_value=0, observed=False)
    ft = ft.reindex(columns=ORDER, fill_value=0)
    ft.to_csv(out / "table_failure_types.csv")

    print((d.groupby("configuration", observed=True)[[c for c, _ in METRICS]].mean() * 100).round(1).T.to_string())
    print()
    print(ct.to_string())


if __name__ == "__main__":
    main()
