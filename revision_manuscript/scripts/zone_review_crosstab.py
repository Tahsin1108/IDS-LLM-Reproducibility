"""Zone x review-flag cross-tab used in Section 5.3 (Fig. 4 text) of the revised manuscript.

For every test event of UNSW-NB15 (official, conservative) and CIC-IDS2017 Protocol B, the policy zone is computed
with raw and with out-of-fold calibrated confidence (phase6_risk_policy/scripts/sensitivity.py), and the share of
Monitor-zone attack predictions that are flagged for analyst review (confidence < 0.70) is reported.

usage (from the repository root):  python revision_manuscript/scripts/zone_review_crosstab.py
output: revision_manuscript/results/table_zone_by_review_flag.csv
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[2]
sys.argv = ["sensitivity.py", str(ROOT), str(ROOT / "phase6_risk_policy" / "results"), "/tmp/_unused"]
sys.path.insert(0, str(ROOT / "phase6_risk_policy" / "scripts"))
import sensitivity as S
OUT = ROOT / "revision_manuscript" / "results"
rows = []
for name, (y, P, classes) in S.load_sets().items():
    pred = P.argmax(1); labels = np.asarray(classes)[pred]
    sev = np.array([S.SEV[S.MAP[c]] for c in labels])
    attack = np.array([S.MAP[c] != "Normal" for c in labels])
    for cname, conf in [("raw", P.max(1)), ("calibrated", S.oof_conf(y, P))]:
        z = S.zones(sev, conf); h = conf < 0.70; correct = pred == y
        mon_att = attack & (z == 0)
        rows.append({"Dataset": name, "Confidence": cname, "Events": len(y),
                     "Attack predictions": int(attack.sum()),
                     "Attack predictions in Monitor": int(mon_att.sum()),
                     "Share of attack predictions in Monitor": mon_att.sum() / attack.sum(),
                     "Monitor-zone attack predictions flagged for review": h[mon_att].mean() if mon_att.any() else np.nan,
                     "Accuracy of Monitor-zone attack predictions": correct[mon_att].mean() if mon_att.any() else np.nan,
                     "Review fraction (all events)": h.mean(),
                     "Attack predictions flagged for review": h[attack].mean(),
                     "Monitor share": (z == 0).mean(), "Alert": (z == 1).mean(), "Block": (z == 2).mean(),
                     "Isolation": (z == 3).mean(), "Critical": (z == 4).mean()})
t = pd.DataFrame(rows); OUT.mkdir(parents=True, exist_ok=True)
t.to_csv(OUT / "table_zone_by_review_flag.csv", index=False)
print(t.T.to_string())
