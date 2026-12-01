"""
Phase 4, step 1: select the CIC-IDS2017 reporting set (Reviewer 1, point 3).

Source: Protocol B (leakage-controlled) test predictions from Phase 2.
Design: 150 correctly and 150 incorrectly classified events.
  - Correct events are spread as evenly as possible over the true classes
    ("water-filling": every class gets the same quota, classes with fewer
    events contribute all they have, and the remainder is shared out).
  - Misclassified events are spread as evenly as possible over error types
    (true class -> predicted class), so that BENIGN->Bot (234 of 401 errors)
    does not dominate.
Sampling within a stratum is random with a fixed seed.

Each event also receives its out-of-fold calibrated confidence from Phase 3
(per-predicted-class top-label isotonic, cross-fitting repeat 0), so no
event's confidence was calibrated using its own label.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "phase3_calibration"))
from calibration_analysis import TopLabelIsoPerClass, load_cic  # noqa: E402

SEED = 42
PRED = Path(sys.argv[1])
OUT = Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)


def water_fill(sizes, total):
    """Equal quota per stratum, capped by availability."""
    sizes = dict(sizes)
    quota = {k: 0 for k in sizes}
    remaining = total
    active = {k for k, v in sizes.items() if v > 0}
    while remaining > 0 and active:
        share = max(1, remaining // len(active))
        for k in sorted(active, key=lambda k: (sizes[k] - quota[k], k)):
            if remaining == 0:
                break
            add = min(share, sizes[k] - quota[k], remaining)
            quota[k] += add
            remaining -= add
        active = {k for k in active if quota[k] < sizes[k]}
    return quota


d = pd.read_csv(PRED)
y, P, classes, _ = load_cic(PRED)

# out-of-fold calibrated confidence (Phase 3, repeat 0)
strat = y.copy()
counts = np.bincount(y, minlength=P.shape[1])
strat[counts[y] < 2] = -1
cal_conf = np.zeros(len(y))
for cal, ev in StratifiedKFold(n_splits=2, shuffle=True, random_state=0).split(P, strat):
    cb = TopLabelIsoPerClass().fit(P[cal], y[cal])
    Q = cb.transform(P[ev])
    cal_conf[ev] = Q[np.arange(len(ev)), P[ev].argmax(1)]
d["raw_confidence"] = P.max(1)
d["calibrated_confidence"] = cal_conf
d["correct"] = d.true_label == d.predicted_label

rng_seed = SEED
parts = []
# correct events: balanced over true classes
corr = d[d.correct]
q = water_fill(corr.true_label.value_counts().to_dict(), 150)
for i, (cls, n) in enumerate(sorted(q.items())):
    if n:
        parts.append(corr[corr.true_label == cls].sample(n=n, random_state=SEED + i).assign(stratum=f"correct:{cls}"))
# misclassified events: balanced over error types
err = d[~d.correct].copy()
err["error_type"] = err.true_label + " -> " + err.predicted_label
q = water_fill(err.error_type.value_counts().to_dict(), 150)
for i, (et, n) in enumerate(sorted(q.items())):
    if n:
        parts.append(err[err.error_type == et].sample(n=n, random_state=SEED + 100 + i).assign(stratum=f"error:{et}"))

sel = pd.concat(parts).drop(columns=["error_type"], errors="ignore")
sel = sel.sample(frac=1, random_state=SEED).reset_index(drop=True)  # shuffle order
sel.insert(0, "event_id", [f"CIC-B-{i + 1:03d}" for i in range(len(sel))])
keep = ["event_id", "_source_file", "_row", "true_label", "predicted_label", "correct",
        "raw_confidence", "calibrated_confidence", "stratum"]
sel[keep].to_csv(OUT / "selected_events.csv", index=False)

print("selected:", len(sel), "correct:", int(sel.correct.sum()), "misclassified:", int((~sel.correct).sum()))
print("\nCorrect events by true class:")
print(sel[sel.correct].true_label.value_counts().to_string())
print("\nMisclassified events by error type:")
print((sel[~sel.correct].true_label + " -> " + sel[~sel.correct].predicted_label).value_counts().to_string())
print("\nCalibrated confidence < 0.70 (human review):",
      int((sel.calibrated_confidence < 0.70).sum()), " | raw < 0.70:", int((sel.raw_confidence < 0.70).sum()))
