"""Builds Phase4A_TreeSHAP_CICIDS2017.ipynb with the selected events embedded."""
import json
import sys

import nbformat as nbf
import pandas as pd

sel = pd.read_csv(sys.argv[1])
compact = json.dumps(sel[["event_id", "_source_file", "_row", "true_label", "predicted_label",
                          "raw_confidence", "calibrated_confidence", "correct", "stratum"]]
                     .to_dict(orient="split")["data"], separators=(",", ":"))

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip("\n")))

md(r"""
# Phase 4A: Local TreeSHAP evidence for the new CIC-IDS2017 reporting set

**Revision item:** Reviewer 1, point 3. The CIC-IDS2017 explanation evaluation must include misclassified detections.

This notebook takes the 300 events selected from the leakage-controlled test set (Protocol B, Phase 2): 150 classified correctly and 150 misclassified, spread over classes and error types. For each event it:
1. rebuilds the model input from the original MachineLearningCVE CSV row;
2. checks that the saved Protocol B model reproduces the Phase 2 prediction and confidence exactly;
3. computes TreeSHAP values for the predicted class (path-dependent TreeExplainer, as in the UNSW-NB15 pipeline);
4. exports the top-5 features.

**Runtime:** about 5–15 minutes on a standard CPU runtime. No GPU is needed.

**Send back:** `phase4A_shap_to_send.zip`, created at the end.
""")

md("## 1. Settings")
code(r'''
import os, sys, json, time, platform
from pathlib import Path

IN_COLAB = "google.colab" in sys.modules
if IN_COLAB:
    from google.colab import drive
    drive.mount("/content/drive")

BASE = Path(os.environ.get("CIC_BASE_DIR", "/content/drive/MyDrive/Colab Notebooks/CIC-IDS-2017"))
DATA_DIR = Path(os.environ.get("CIC_DATA_DIR", str(BASE / "MachineLearningCVE")))
MODEL_PATH = Path(os.environ.get("PHASE2_MODEL", str(BASE / "results/phase2_leakage/models/rf_B.joblib")))
OUT_DIR = Path(os.environ.get("PHASE4A_OUT_DIR", str(BASE / "results/phase4_cic_reports/4A_shap")))
OUT_DIR.mkdir(parents=True, exist_ok=True)
TOP_K = 5
print("Data :", DATA_DIR, "\nModel:", MODEL_PATH, "\nOut  :", OUT_DIR)
assert MODEL_PATH.exists(), "Protocol B model not found. It was saved by the Phase 2 notebook in results/phase2_leakage/models/."
''')

md("## 2. Selected events (fixed; produced by `select_events.py` from the Phase 2 predictions)")
code("SELECTED_EVENTS_JSON = r'''" + compact + "'''")
code(r'''
import numpy as np
import pandas as pd

COLS = ["event_id", "_source_file", "_row", "true_label", "predicted_label",
        "raw_confidence", "calibrated_confidence", "correct", "stratum"]
if os.environ.get("PHASE4_SELECTION_CSV"):
    selected = pd.read_csv(os.environ["PHASE4_SELECTION_CSV"])[COLS]
else:
    selected = pd.DataFrame(json.loads(SELECTED_EVENTS_JSON), columns=COLS)
print(len(selected), "events;", int(selected.correct.sum()), "correct,", int((~selected.correct).sum()), "misclassified")
''')

md("## 3. Load the Protocol B model\nThe `Preprocessor` class must be defined exactly as in the Phase 2 notebook so that the saved model file can be opened.")
code(r'''
from collections import Counter
import joblib

class Preprocessor:
    """Same class as in the Phase 2 notebook (needed to unpickle the model)."""
    def fit(self, X):
        X = X.replace([np.inf, -np.inf], np.nan)
        self.cols = list(X.columns[X.notna().any()])
        X = X[self.cols]
        self.median = X.median()
        Xf = X.fillna(self.median)
        self.lower, self.upper = Xf.quantile(0.001), Xf.quantile(0.999)
        return self
    def transform(self, X):
        X = X.replace([np.inf, -np.inf], np.nan)[self.cols].fillna(self.median)
        return X.clip(lower=self.lower, upper=self.upper, axis=1)

bundle = joblib.load(MODEL_PATH)
rf, prep, le, FEATURES = bundle["model"], bundle["preprocessor"], bundle["label_encoder"], bundle["features"]
CLASSES = list(le.classes_)
print("Model trees:", len(rf.estimators_), "| features:", len(FEATURES), "| classes:", len(CLASSES))
''')

md("## 4. Rebuild the model inputs from the original CSV rows")
code(r'''
def unique_names(cols):
    seen, out = Counter(), []
    for c in cols:
        out.append(c if seen[c] == 0 else f"{c}.{seen[c]}")
        seen[c] += 1
    return out

def normalise_label(s):
    return (s.astype(str).str.strip().str.replace("�", "-", regex=False)
             .str.replace("–", "-", regex=False).str.replace(r"\s+", " ", regex=True))

rows = []
for fname, grp in selected.groupby("_source_file"):
    t = pd.read_csv(DATA_DIR / fname, low_memory=False)
    t.columns = unique_names(t.columns.str.strip())
    t["Label"] = normalise_label(t["Label"])
    r = t.iloc[grp["_row"].to_numpy()].copy()
    r["event_id"] = grp["event_id"].to_numpy()
    rows.append(r)
    print(f"{fname:60s} {len(grp):3d} events")
raw = pd.concat(rows).set_index("event_id").loc[selected.event_id]

label_ok = (raw["Label"].to_numpy() == selected["true_label"].to_numpy())
assert label_ok.all(), f"{(~label_ok).sum()} rows do not match their recorded true label"

X_raw = raw[FEATURES]
X = prep.transform(X_raw)
proba = rf.predict_proba(X)
pred = le.inverse_transform(rf.classes_[proba.argmax(1)])
pred_ok = pred == selected["predicted_label"].to_numpy()
conf_ok = np.abs(proba.max(1) - selected["raw_confidence"].to_numpy()) < 1e-6
print("Prediction reproduced:", pred_ok.mean(), "| confidence reproduced:", conf_ok.mean())
assert pred_ok.all() and conf_ok.all(), "The saved model does not reproduce the Phase 2 predictions."
''')

md("## 5. TreeSHAP for the predicted class")
code(r'''
try:
    import shap
except ImportError:
    !pip -q install shap
    import shap

explainer = shap.TreeExplainer(rf)          # path-dependent, as in the UNSW-NB15 pipeline
pred_idx = proba.argmax(1)                  # index into rf.classes_
n, k = len(X), len(FEATURES)
sv_pred = np.zeros((n, k))
base_pred = np.zeros(n)
ev = np.array(explainer.expected_value).reshape(-1)
t0 = time.time()
BATCH = 25
for s in range(0, n, BATCH):
    e = min(n, s + BATCH)
    vals = explainer.shap_values(X.iloc[s:e], check_additivity=False)
    vals = np.stack(vals, axis=-1) if isinstance(vals, list) else np.asarray(vals)   # (rows, features, classes)
    for j in range(s, e):
        sv_pred[j] = vals[j - s, :, pred_idx[j]]
        base_pred[j] = ev[pred_idx[j]]
    print(f"  {e}/{n} events  ({time.time() - t0:.0f}s)")

additivity_error = np.abs(base_pred + sv_pred.sum(1) - proba.max(1))
print("Max additivity error (base + sum SHAP vs predicted probability):", additivity_error.max())
''')

md("## 6. Export the top-5 evidence and send-back zip")
code(r'''
import sklearn, shutil
long_rows = []
for j, eid in enumerate(selected.event_id):
    order = np.argsort(-np.abs(sv_pred[j]), kind="mergesort")[:TOP_K]
    for rank, fi in enumerate(order, start=1):
        v = float(sv_pred[j, fi])
        rv = X_raw.iloc[j, fi]
        long_rows.append({
            "event_id": eid, "rank": rank, "feature_index": int(fi), "feature_name": FEATURES[fi],
            "observed_value": float(X.iloc[j, fi]),
            "raw_value": None if pd.isna(rv) else (str(rv) if not np.isfinite(float(rv)) else float(rv)),
            "shap_value": v, "absolute_shap_value": abs(v),
            "direction": "supports predicted class" if v > 0 else "opposes predicted class"})
top5 = pd.DataFrame(long_rows)
top5.to_csv(OUT_DIR / "shap_top5_long.csv", index=False)
pd.DataFrame(sv_pred, columns=FEATURES, index=selected.event_id).to_csv(OUT_DIR / "shap_predicted_class_all_features.csv")
X.set_index(selected.event_id).to_csv(OUT_DIR / "model_inputs.csv")
check = selected.copy()
check["reproduced_prediction"] = pred
check["reproduced_raw_confidence"] = proba.max(1)
check["shap_base_value"] = base_pred
check["shap_additivity_error"] = additivity_error
check.to_csv(OUT_DIR / "events_with_checks.csv", index=False)
manifest = {"phase": "4A - TreeSHAP for CIC-IDS2017 reporting set", "created": time.strftime("%Y-%m-%d %H:%M:%S"),
            "python": platform.python_version(), "sklearn": sklearn.__version__, "shap": shap.__version__,
            "explainer": "shap.TreeExplainer(model), tree_path_dependent", "events": int(n), "top_k": TOP_K,
            "max_additivity_error": float(additivity_error.max()), "classes": CLASSES, "features": FEATURES}
with open(OUT_DIR / "manifest.json", "w") as fh:
    json.dump(manifest, fh, indent=2)
print(top5.head(10).to_string(index=False))
print("\nDirections:", top5.direction.value_counts().to_dict())
zip_base = OUT_DIR.parent / "phase4A_shap_to_send"
shutil.make_archive(str(zip_base), "zip", OUT_DIR)
print(f"\nDone. Send this file: {zip_base}.zip")
''')

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"] = {"kernelspec": {"name": "python3", "display_name": "Python 3"},
                  "language_info": {"name": "python"}, "colab": {"provenance": []}}
nbf.write(nb, sys.argv[2])
print("written", len(cells), "cells")
