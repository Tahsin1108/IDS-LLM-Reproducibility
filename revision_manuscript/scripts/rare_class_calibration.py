"""Raw vs calibrated confidence of the rare CIC-IDS2017 classes on the submitted split (Protocol A), Section 5.4.

usage (from the repository root):  python revision_manuscript/scripts/rare_class_calibration.py
"""
import sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.argv = ["sensitivity.py", str(ROOT), str(ROOT / "phase6_risk_policy" / "results"), "/tmp/_unused"]
sys.path.insert(0, str(ROOT / "phase6_risk_policy" / "scripts"))
import sensitivity as S
from calibration_analysis import load_cic

y, P, classes, _ = load_cic(ROOT / "datasets/cicids2017/phase2_leakage/results/predictions/test_predictions_A.csv.gz")
c = S.oof_conf(y, P); cl = np.asarray(classes); pred = P.argmax(1)
for name in ["Infiltration", "Web Attack - Sql Injection", "Web Attack - XSS", "Web Attack - Brute Force"]:
    m = cl[y] == name
    print(name, int(m.sum()), "predicted:", dict(zip(*np.unique(cl[pred[m]], return_counts=True))),
          "raw mean %.2f" % P.max(1)[m].mean(), "calibrated mean %.2f" % c[m].mean(),
          "flagged (calibrated) %.2f" % (c[m] < 0.7).mean(), "flagged (raw) %.2f" % (P.max(1)[m] < 0.7).mean())
