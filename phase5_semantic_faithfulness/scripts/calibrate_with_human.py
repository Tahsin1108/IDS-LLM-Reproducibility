"""
Phase 5: human-calibrated faithfulness estimates.

The 100 human-labelled claims were sampled stratified by the ensemble NLI label
(34 entailment, 33 neutral, 33 contradiction) from the primary claims of the
language-model runs (A1, A2, A3, C). Within each stratum the human labels estimate
P(human label | NLI label). Applying these to each configuration's NLI label counts
gives human-calibrated rates of supported / not supported / contradicted claims
(assumes the per-stratum human mix is the same across configurations).
95% CIs: 2,000 bootstrap resamples of the labelled items within strata.

Usage: python calibrate_with_human.py <nli_claim_level.csv.gz> <human_validation_merged.csv> <out_dir>
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

LABELS = ["entailment", "neutral", "contradiction"]
NAMES = {"entailment": "Supported", "neutral": "Not supported", "contradiction": "Contradicted"}
CFG = {"A1": "A1 Unconstrained", "A2": "A2 No SHAP", "A3": "A3 Full Evidence", "C": "C Submitted CIC prompt"}
B, SEED = 2000, 42

claims_path, merged_path, out = sys.argv[1:4]
out = Path(out)
c = pd.read_csv(claims_path, low_memory=False)
m = pd.read_csv(merged_path)
pool = c[c.primary & c.configuration.isin(list(CFG))]


def cond(mm):
    """P(human = h | ensemble = e) as a 3x3 array [e, h]."""
    return np.array([[((mm.ens_label == e) & (mm.human == h)).sum() / max((mm.ens_label == e).sum(), 1)
                      for h in LABELS] for e in LABELS])


def calibrated(counts, P):
    return counts @ P / counts.sum()


rng = np.random.default_rng(SEED)
strata = {e: m[m.ens_label == e] for e in LABELS}
boots = [cond(pd.concat([s.sample(len(s), replace=True, random_state=int(rng.integers(1e9))) for s in strata.values()]))
         for _ in range(B)]
P = cond(m)

rows = []
groups = [("All language-model runs", "", pool)] + \
         [(ds, CFG[cfg], g) for (ds, cfg), g in pool.groupby(["dataset", "configuration"])]
for ds, cfg, g in groups:
    counts = np.array([(g.ens_label == e).sum() for e in LABELS], float)
    est = calibrated(counts, P)
    bs = np.array([calibrated(counts, Pb) for Pb in boots])
    row = {"Dataset": ds, "Configuration": cfg, "Claims": int(counts.sum())}
    for j, h in enumerate(LABELS):
        row[f"NLI {NAMES[h].lower()}"] = f"{100 * counts[j] / counts.sum():.1f}%"
    for j, h in enumerate(LABELS):
        lo, hi = np.percentile(bs[:, j], [2.5, 97.5])
        row[f"Human-calibrated {NAMES[h].lower()}"] = f"{100 * est[j]:.1f}% [{100 * lo:.1f}, {100 * hi:.1f}]"
    rows.append(row)
cal = pd.DataFrame(rows)
cal.to_csv(out / "table_human_calibrated_rates.csv", index=False)

# P(human | NLI) table
pt = pd.DataFrame(P * 100, index=[f"NLI {NAMES[e].lower()} (n={len(strata[e])})" for e in LABELS],
                  columns=[f"human {NAMES[h].lower()}" for h in LABELS]).round(1)
pt.to_csv(out / "table_human_given_nli.csv")

# kappa with bootstrap CI, all items and without item 2 (seen as an example by the labeller)
def kappa_ci(mm, col):
    k = cohen_kappa_score(mm.human, mm[col])
    ks = []
    for _ in range(B):
        s = mm.sample(len(mm), replace=True, random_state=int(rng.integers(1e9)))
        ks.append(cohen_kappa_score(s.human, s[col]))
    lo, hi = np.percentile(ks, [2.5, 97.5])
    return f"{k:.3f} [{lo:.3f}, {hi:.3f}]"


kr = []
for name, mm in [("all 100 items", m), ("without item 2", m[m.item != 2])]:
    for judge in ("ens", "deberta", "roberta"):
        kr.append({"Items": name, "Judge": judge, "Cohen's kappa (3 classes) [95% CI]": kappa_ci(mm, f"{judge}_label"),
                   "Exact agreement": f"{100 * (mm.human == mm[f'{judge}_label']).mean():.1f}%"})
    both = np.where((mm.deberta_label == "contradiction") & (mm.roberta_label == "contradiction"), "contradiction",
                    np.where(mm.ens_label == "contradiction", "neutral", mm.ens_label))
    mm = mm.assign(both_rule=both)
    kr.append({"Items": name, "Judge": "sensitivity (post hoc): contradiction only if both models agree",
               "Cohen's kappa (3 classes) [95% CI]": kappa_ci(mm, "both_rule"),
               "Exact agreement": f"{100 * (mm.human == mm.both_rule).mean():.1f}%"})
pd.DataFrame(kr).to_csv(out / "table_human_kappa.csv", index=False)

pd.set_option("display.width", 250)
print(pt.to_string(), "\n")
print(pd.DataFrame(kr).to_string(index=False), "\n")
print(cal.to_string(index=False))
