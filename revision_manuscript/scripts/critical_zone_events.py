"""Which events reach the Isolation and Critical Escalation zones under calibrated confidence (Section 5.3 and Fig. 4 caption).

usage (from the repository root):  python revision_manuscript/scripts/critical_zone_events.py
"""
import sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.argv = ["sensitivity.py", str(ROOT), str(ROOT / "phase6_risk_policy" / "results"), "/tmp/_unused"]
sys.path.insert(0, str(ROOT / "phase6_risk_policy" / "scripts"))
import sensitivity as S

ZONE = {3: "Isolation", 4: "Critical Escalation"}
for name, (y, P, classes) in S.load_sets().items():
    lab = np.asarray(classes)[P.argmax(1)]
    sev = np.array([S.SEV[S.MAP[c]] for c in lab])
    c = S.oof_conf(y, P)
    z = S.zones(sev, c)
    for k in (3, 4):
        m = z == k
        if m.any():
            print(f"{name} | {ZONE[k]} | {int(m.sum())} events | predicted classes {dict(zip(*np.unique(lab[m], return_counts=True)))} | share with confidence 1.0: {(c[m] == 1).mean():.3f}")
