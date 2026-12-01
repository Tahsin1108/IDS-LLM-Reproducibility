"""
Statistics and tables for the CIC-IDS2017 report evaluation (Phase 4).

Usage: python cic_stats.py <strict_factual_report_level.csv> <reports_dir> <A4_verified_full.csv>
       <unsw_strict_report_level.csv> <submitted_cic_reports.csv> <out_dir>
"""
import itertools
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest, fisher_exact
from statsmodels.stats.contingency_tables import cochrans_q
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.proportion import proportion_confint

res_path, rep_dir, a4_path, unsw_path, submitted_path, out = sys.argv[1:7]
out = Path(out)
out.mkdir(parents=True, exist_ok=True)
d = pd.read_csv(res_path)
ORDER = ["A0 Template", "A1 Unconstrained", "A2 No SHAP", "A3 Full Evidence", "A4 Verified", "C Submitted CIC prompt"]
d["configuration"] = pd.Categorical(d["configuration"], ORDER, ordered=True)
CONTRA = ["label_conflict", "stage_conflict", "risk_conflict", "action_conflict", "confidence_conflict",
          "zone_conflict", "risk_language_conflict", "direction_flipped", "out_of_evidence_features",
          "fabricated_indicator"]


def fmt(k, n):
    lo, hi = proportion_confint(k, n, method="wilson")
    return f"{100 * k / n:.1f}% [{100 * lo:.1f}, {100 * hi:.1f}]"


def rate(x):
    x = x.dropna().astype(bool)
    return fmt(int(x.sum()), len(x)) if len(x) else "n/a"


d["contradicts_evidence"] = d[CONTRA].fillna(False).astype(bool).any(axis=1)
d["omits_only"] = ~d.strict_r2_pass.astype(bool) & ~d.contradicts_evidence

METRICS = [("strict_r2_pass", "All five R2 checks pass"), ("label_ok", "Correct label, no conflict"),
           ("stage_ok", "Correct stage, no conflict"), ("action_ok", "Correct action, no unsupported remediation"),
           ("risk_ok", "Correct risk score, no conflict"), ("features_ok", "Only in-evidence features"),
           ("strict_extended_pass", "Extended check passes"),
           ("strict_r2_pass_explicit_stage", "Sensitivity: stage named explicitly"),
           ("contradicts_evidence", "Contradicts the evidence"), ("omits_only", "Fails R2 checks by omission only"),
           ("stage_correct", "Stage stated"), ("label_correct", "Label stated"), ("risk_correct", "Risk score stated"),
           ("direction_flipped", "SHAP direction reversed"), ("fabricated_indicator", "Fabricated IP/port/CVE/tool"),
           ("unobserved_entity_reference", "Refers to entities absent from evidence"),
           ("action_conflict", "Adds unsupported remediation")]
rows = []
for col, name in METRICS:
    row = {"Metric": name}
    for cfg in ORDER:
        row[cfg] = rate(d.loc[d.configuration == cfg, col])
    rows.append(row)
pd.DataFrame(rows).to_csv(out / "table_cic_strict_by_config.csv", index=False)

rows = []
for col, name in METRICS[:8]:
    for cfg in ORDER:
        x = d[d.configuration == cfg]
        c, m = x.loc[x.classification_correct, col].dropna().astype(bool), x.loc[~x.classification_correct, col].dropna().astype(bool)
        if not len(c):
            continue
        p = fisher_exact([[c.sum(), len(c) - c.sum()], [m.sum(), len(m) - m.sum()]])[1]
        rows.append({"Metric": name, "Configuration": cfg, "Correct predictions (n=150)": fmt(int(c.sum()), len(c)),
                     "Misclassified (n=150)": fmt(int(m.sum()), len(m)), "Fisher exact p": round(p, 4)})
pd.DataFrame(rows).to_csv(out / "table_cic_by_correctness.csv", index=False)


def mcnemar(a, b):
    b10, b01 = int(((a == 1) & (b == 0)).sum()), int(((a == 0) & (b == 1)).sum())
    return b10, b01, (1.0 if b10 + b01 == 0 else binomtest(b10, b10 + b01, 0.5).pvalue)


om, pw = [], []
for fam_name, fam in [("A0-A4", ORDER[:5]), ("A1, A2, A3, C (language-model runs)", ORDER[1:4] + ORDER[5:])]:
    wide = d.pivot(index="event_id", columns="configuration", values="strict_r2_pass").astype(int)[fam]
    q = cochrans_q(wide.values)
    om.append({"Family": fam_name, "Metric": "All five R2 checks pass", "Cochran's Q": round(q.statistic, 2),
               "df": len(fam) - 1, "p": f"{q.pvalue:.2e}"})
    pairs = list(itertools.combinations(fam, 2))
    r = [mcnemar(wide[a].values, wide[b].values) for a, b in pairs]
    adj = multipletests([x[2] for x in r], method="holm")[1]
    for (a, b), (b10, b01, p), pa in zip(pairs, r, adj):
        pw.append({"Family": fam_name, "Comparison": f"{a} vs {b}", "Only first passes": b10,
                   "Only second passes": b01, "Exact McNemar p": f"{p:.2e}", "Holm-adjusted p": f"{pa:.2e}",
                   "Significant (0.05)": pa < 0.05})
pd.DataFrame(om).to_csv(out / "table_cic_omnibus_tests.csv", index=False)
pd.DataFrame(pw).to_csv(out / "table_cic_pairwise_mcnemar_holm.csv", index=False)

# failure categories
cats = (d[d.failure_reasons.fillna("") != ""].assign(r=lambda x: x.failure_reasons.str.split(r" \| ")).explode("r")
        .assign(category=lambda x: x.r.str.replace(r":.*", "", regex=True).str.replace(r" \(.*", "", regex=True)))
ft = cats.pivot_table(index="category", columns="configuration", values="event_id", aggfunc="count",
                      fill_value=0, observed=False).reindex(columns=ORDER, fill_value=0)
omis = pd.DataFrame({cfg: {"stage not stated": int((~d.loc[d.configuration == cfg, "stage_correct"].astype(bool)).sum()),
                           "label not stated": int((~d.loc[d.configuration == cfg, "label_correct"].astype(bool)).sum()),
                           "risk score not stated": int((~d.loc[d.configuration == cfg, "risk_correct"].astype(bool)).sum())}
                     for cfg in ORDER})
pd.concat([ft, omis]).to_csv(out / "table_cic_failure_types.csv")

# A3 strict result vs verifier gate
a4 = pd.read_csv(a4_path)[["event_id", "verifier_fallback_triggered", "raw_structural_pass", "raw_reached_token_limit"]]
a3 = d[d.configuration_id == "A3_constrained_full"][["event_id", "strict_extended_pass", "strict_r2_pass"]].merge(a4, on="event_id")
ct = pd.crosstab(a3.strict_extended_pass.map({True: "A3 passes strict extended check", False: "A3 fails strict extended check"}),
                 a3.verifier_fallback_triggered.map({True: "Verifier rejected A3 (fallback)", False: "Verifier accepted A3"}),
                 margins=True, margins_name="Total")
ct.to_csv(out / "table_cic_a3_verifier_crosstab.csv")
reasons = pd.Series({"headings not exactly once / in order": int((~a4.raw_structural_pass.astype(bool)).sum()),
                     "reached token limit": int(a4.raw_reached_token_limit.astype(bool).sum())})


# truncation / completeness of generated reports
def completeness(texts, last_heading, limit_flags=None):
    t = texts.fillna("").astype(str).str.rstrip()
    last_line = t.str.split("\n").str[-1].str.strip().str.rstrip("*").str.strip()
    mid = ~last_line.str[-1:].isin(list(".!?)\"'”:"))
    has_last = t.str.contains(last_heading, case=False, regex=False)
    r = {"reports": len(t), "ends mid-sentence": f"{100 * mid.mean():.1f}%",
         f"contains final heading '{last_heading}'": f"{100 * has_last.mean():.1f}%",
         "mean words": round(t.str.split().str.len().mean(), 1)}
    if limit_flags is not None:
        r["reached 420-token limit"] = f"{100 * limit_flags.astype(bool).mean():.1f}%"
    return r


comp = {}
for cid in ["A1_unconstrained_full", "A2_constrained_no_shap", "A3_constrained_full", "C_submitted_cic_prompt"]:
    x = pd.read_csv(Path(rep_dir) / f"{cid}.csv")
    last = "Analyst Verification" if cid.startswith("C") else "Limitations"
    comp[cid + " (new set)"] = completeness(x.report_text, last, x.reached_token_limit)
sub = pd.read_csv(submitted_path)
comp["Submitted CIC evaluation (300 correct events)"] = completeness(sub.llm_report, "Analyst Verification")
pd.DataFrame(comp).T.to_csv(out / "table_report_completeness.csv")

# cross-dataset comparison with UNSW-NB15 (Phase 1)
u = pd.read_csv(unsw_path)
u["contradicts_evidence"] = u[[c for c in CONTRA if c in u.columns]].fillna(False).astype(bool).any(axis=1)
rows = []
for cfg in ORDER[:5]:
    for name, df in [("UNSW-NB15", u), ("CIC-IDS2017", d)]:
        x = df[df.configuration == cfg]
        c, m = x[x.classification_correct], x[~x.classification_correct]
        rows.append({"Configuration": cfg, "Dataset": name, "All five R2 checks pass": rate(x.strict_r2_pass),
                     "Extended check": rate(x.strict_extended_pass), "Contradicts evidence": rate(x.contradicts_evidence),
                     "R2 pass, correct predictions": rate(c.strict_r2_pass), "R2 pass, misclassified": rate(m.strict_r2_pass)})
pd.DataFrame(rows).to_csv(out / "table_cross_dataset_summary.csv", index=False)

print(pd.DataFrame(rows).to_string(index=False))
print()
print(pd.DataFrame(comp).T.to_string())
print()
print(ct.to_string())
print(reasons.to_string())
print()
print(pd.DataFrame(om).to_string(index=False))
