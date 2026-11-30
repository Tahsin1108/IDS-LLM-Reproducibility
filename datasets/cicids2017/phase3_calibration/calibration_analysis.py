"""
Phase 3: Calibration of the Random Forest confidence used for risk scoring
and human-review routing (Reviewer 1, point 8).

Works from saved test-set probabilities; no retraining. Calibration maps are
fitted and evaluated with repeated, stratified 2-fold cross-fitting: each
event's calibrated probability comes from a calibrator that never saw that
event. Review thresholds chosen from data are also selected on the
calibration fold and evaluated on the other fold.

Methods
  raw            maximum predicted probability, as in the submission
  temperature    temperature scaling of log-probabilities (Guo et al., 2017)
  toplabel_iso   isotonic map of the top-label confidence (Kumar et al., 2019)
  toplabel_iso_c the same, fitted separately per predicted class (Gupta and
                 Ramdas, 2022); classes with too few events fall back to the
                 pooled map
  ovr_isotonic   one-vs-rest isotonic per class, renormalised (Zadrozny and
                 Elkan, 2002; scikit-learn CalibratedClassifierCV); may change
                 the predicted class

Metrics follow the submitted notebooks: top-label ECE with 15 equal-width
bins, multiclass Brier score (sum over classes), log loss (probabilities
clipped at 1e-7, the float32 resolution used in the submitted run), error-
detection AUROC, and the review-routing table.

Usage
  python calibration_analysis.py --dataset cic   --pred <test_predictions_X.csv.gz> --name CIC_B --out out
  python calibration_analysis.py --dataset unsw  --unsw-dir <dir> --unsw-protocol official --name UNSW_A --out out
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold

EPS = 1e-7
N_BINS = 15
REPEATS = 5
METHODS = ["raw", "temperature", "toplabel_iso", "toplabel_iso_c", "ovr_isotonic"]
THRESHOLDS = [0.50, 0.60, 0.70, 0.80, 0.90, 0.95, 0.99]
TARGET_RETAINED_ACC = [0.95, 0.99, 0.999]
TARGET_ERROR_CAPTURE = [0.80, 0.90]
MIN_CLASS_EVENTS = 50


# ------------------------------------------------------------------ loading
def load_cic(path):
    d = pd.read_csv(path)
    pcols = [c for c in d.columns if c.startswith("p_")]
    classes = [c[2:] for c in pcols]
    P = d[pcols].to_numpy(float)
    y = pd.Categorical(d["true_label"], categories=classes).codes.astype(int)
    assert (y >= 0).all()
    meta = d[["_source_file", "_row"]].copy()
    return y, P, classes, meta


UNSW_CLASSES = ["Analysis", "Backdoor", "DoS", "Exploits", "Fuzzers", "Generic",
                "Normal", "Reconnaissance", "Shellcode", "Worms"]


def load_unsw(folder, protocol):
    f = Path(folder)
    pick = lambda stem: next(p for p in [f / f"{protocol}_{stem}", f / protocol / stem] if p.exists())
    y = np.load(pick("y_test_int64.npy")).astype(int)
    P = np.load(pick("y_proba_float32.npy")).astype(float)
    pred_saved = np.load(pick("y_pred_int64.npy")).astype(int)
    meta = pd.read_csv(pick("test_metadata.csv"))
    assert (P.argmax(1) == pred_saved).mean() > 0.999, "saved predictions differ from argmax"
    classes = UNSW_CLASSES
    for c in ["attack_cat", "true_label", "label_name"]:
        if c in meta.columns and meta[c].dtype == object:
            names = meta[c].astype(str).str.strip()
            mapping = pd.Series(names.values, index=y).groupby(level=0).agg(lambda s: s.mode().iloc[0])
            classes = [mapping.get(i, f"class_{i}") for i in range(P.shape[1])]
            break
    return y, P, classes, meta


# ------------------------------------------------------------- calibrators
def _redistribute(P, conf_new):
    """Replace the top-label probability by conf_new and rescale the rest."""
    top = P.argmax(1)
    c = P[np.arange(len(P)), top]
    rest = 1.0 - c
    scale = np.divide(1.0 - conf_new, rest, out=np.zeros_like(rest), where=rest > 1e-12)
    Q = P * scale[:, None]
    Q[np.arange(len(P)), top] = conf_new
    # rows with all mass on the top class and conf_new < 1: spread evenly
    flat = rest <= 1e-12
    if flat.any():
        k = P.shape[1]
        Q[flat] = ((1.0 - conf_new[flat]) / (k - 1))[:, None]
        Q[flat, top[flat]] = conf_new[flat]
    return Q


class Raw:
    def fit(self, P, y):
        return self

    def transform(self, P):
        return P

    def params(self):
        return {}


class Temperature:
    def fit(self, P, y):
        L = np.log(np.clip(P, EPS, 1))

        def nll(t):
            Z = L / t
            Z -= Z.max(1, keepdims=True)
            lp = Z - np.log(np.exp(Z).sum(1, keepdims=True))
            return -lp[np.arange(len(y)), y].mean()

        self.T = float(minimize_scalar(nll, bounds=(0.05, 20.0), method="bounded").x)
        return self

    def transform(self, P):
        Z = np.log(np.clip(P, EPS, 1)) / self.T
        Z -= Z.max(1, keepdims=True)
        E = np.exp(Z)
        return E / E.sum(1, keepdims=True)

    def params(self):
        return {"temperature": self.T}


def _iso():
    return IsotonicRegression(y_min=0.0, y_max=1.0, increasing=True, out_of_bounds="clip")


class TopLabelIso:
    def fit(self, P, y):
        c, correct = P.max(1), (P.argmax(1) == y).astype(float)
        self.iso = _iso().fit(c, correct)
        return self

    def transform(self, P):
        return _redistribute(P, self.iso.predict(P.max(1)))

    def params(self):
        return {"x": self.iso.X_thresholds_.tolist(), "y": self.iso.y_thresholds_.tolist()}


class TopLabelIsoPerClass:
    def fit(self, P, y):
        c, top = P.max(1), P.argmax(1)
        correct = (top == y).astype(float)
        self.pooled = _iso().fit(c, correct)
        self.per = {}
        for k in np.unique(top):
            m = top == k
            if m.sum() >= MIN_CLASS_EVENTS and 0 < correct[m].mean() < 1:
                self.per[int(k)] = _iso().fit(c[m], correct[m])
        return self

    def transform(self, P):
        c, top = P.max(1), P.argmax(1)
        new = self.pooled.predict(c)
        for k, iso in self.per.items():
            m = top == k
            if m.any():
                new[m] = iso.predict(c[m])
        return _redistribute(P, new)

    def params(self):
        return {"pooled": {"x": self.pooled.X_thresholds_.tolist(), "y": self.pooled.y_thresholds_.tolist()},
                "per_predicted_class": {k: {"x": v.X_thresholds_.tolist(), "y": v.y_thresholds_.tolist()}
                                        for k, v in self.per.items()}}


class OvRIso:
    def fit(self, P, y):
        self.isos = [_iso().fit(P[:, k], (y == k).astype(float)) for k in range(P.shape[1])]
        return self

    def transform(self, P):
        Q = np.column_stack([iso.predict(P[:, k]) for k, iso in enumerate(self.isos)])
        s = Q.sum(1, keepdims=True)
        Q = np.where(s > 0, Q / np.where(s > 0, s, 1), P)
        return Q

    def params(self):
        return {"per_class": [{"x": i.X_thresholds_.tolist(), "y": i.y_thresholds_.tolist()} for i in self.isos]}


CALIBRATORS = {"raw": Raw, "temperature": Temperature, "toplabel_iso": TopLabelIso,
               "toplabel_iso_c": TopLabelIsoPerClass, "ovr_isotonic": OvRIso}


def predicted_and_conf(method, P_raw, Q):
    """Top-label methods keep the raw predicted class; OvR may change it."""
    if method in ("toplabel_iso", "toplabel_iso_c"):
        pred = P_raw.argmax(1)
        return pred, Q[np.arange(len(Q)), pred]
    pred = Q.argmax(1)
    return pred, Q.max(1)


# ------------------------------------------------------------------ metrics
def reliability(conf, correct, n_bins=N_BINS, equal_mass=False):
    if equal_mass:
        order = np.argsort(conf, kind="mergesort")
        bins = np.empty(len(conf), int)
        bins[order] = np.minimum((np.arange(len(conf)) * n_bins) // len(conf), n_bins - 1)
    else:
        edges = np.linspace(0, 1, n_bins + 1)
        bins = np.clip(np.digitize(conf, edges, right=False) - 1, 0, n_bins - 1)
    rows = []
    for b in range(n_bins):
        m = bins == b
        if m.sum():
            rows.append({"bin": b, "events": int(m.sum()), "mean_confidence": conf[m].mean(),
                         "accuracy": correct[m].mean(), "gap": abs(correct[m].mean() - conf[m].mean())})
    t = pd.DataFrame(rows)
    ece = float((t.events * t.gap).sum() / len(conf))
    mce = float(t.gap.max())
    return t, ece, mce


def brier(Q, y):
    Y = np.zeros_like(Q)
    Y[np.arange(len(y)), y] = 1
    return float(((Q - Y) ** 2).sum(1).mean())


def nll(Q, y):
    return float(-np.log(np.clip(Q[np.arange(len(y)), y], EPS, 1)).mean())


def routing_row(y, pred, conf, tau):
    err = pred != y
    rev = conf < tau
    auto = ~rev
    return {"threshold": tau, "review_fraction": rev.mean(),
            "errors_captured": int((rev & err).sum()), "errors_total": int(err.sum()),
            "error_capture_rate": (rev & err).sum() / max(err.sum(), 1),
            "retained_accuracy": (pred[auto] == y[auto]).mean() if auto.any() else np.nan,
            "uncaught_errors": int((auto & err).sum())}


def choose_threshold(y, pred, conf, kind, target):
    """Smallest review threshold meeting the target on the calibration fold."""
    cands = np.unique(np.concatenate([[0.0], np.round(conf, 6), [1.0 + 1e-9]]))
    err = pred != y
    order = np.argsort(conf)
    c_sorted, e_sorted = conf[order], err[order]
    n, n_err = len(y), max(err.sum(), 1)
    cum_err = np.concatenate([[0], np.cumsum(e_sorted)])
    for tau in cands:
        k = np.searchsorted(c_sorted, tau, side="left")  # events with conf < tau are reviewed
        if kind == "retained_accuracy":
            auto = n - k
            if auto == 0:
                return float(tau)
            acc = 1 - (cum_err[-1] - cum_err[k]) / auto
            if acc >= target:
                return float(tau)
        else:  # error capture
            if cum_err[k] / n_err >= target:
                return float(tau)
    return float(cands[-1])


def summarise(name, method, y, pred, Q, conf):
    correct = (pred == y).astype(float)
    _, ece, mce = reliability(conf, correct)
    _, aece, _ = reliability(conf, correct, equal_mass=True)
    err = pred != y
    r70 = routing_row(y, pred, conf, 0.70)
    return {"dataset_protocol": name, "method": method, "events": len(y),
            "accuracy": correct.mean(), "macro_f1": f1_score(y, pred, average="macro", zero_division=0),
            "ece_15_equal_width": ece, "ece_15_equal_mass": aece, "mce": mce,
            "brier": brier(Q, y), "log_loss": nll(Q, y),
            "error_detection_auroc": roc_auc_score(err, -conf) if 0 < err.mean() < 1 else np.nan,
            "mean_conf_correct": conf[~err].mean(), "mean_conf_errors": conf[err].mean() if err.any() else np.nan,
            "errors_with_conf_ge_0_9": int((err & (conf >= 0.9)).sum()),
            "review_fraction_at_0_70": r70["review_fraction"], "error_capture_at_0_70": r70["error_capture_rate"],
            "retained_accuracy_at_0_70": r70["retained_accuracy"]}


# ------------------------------------------------------------ cross-fitting
def cross_fit(y, P, seed):
    """Return out-of-fold calibrated outputs per method, plus threshold
    choices made on each calibration fold and applied to the other fold."""
    n, k = P.shape
    oof = {m: np.zeros_like(P) for m in METHODS}
    temps = []
    chosen = []
    skf = StratifiedKFold(n_splits=2, shuffle=True, random_state=seed)
    # classes with a single event cannot be stratified; give them a shared stratum
    strat = y.copy()
    counts = np.bincount(y, minlength=k)
    strat[counts[y] < 2] = -1
    for fold, (cal, ev) in enumerate(skf.split(P, strat)):
        for m in METHODS:
            cb = CALIBRATORS[m]().fit(P[cal], y[cal])
            if m == "temperature":
                temps.append(cb.T)
            Qc, Qe = cb.transform(P[cal]), cb.transform(P[ev])
            oof[m][ev] = Qe
            pc, cc = predicted_and_conf(m, P[cal], Qc)
            pe, ce = predicted_and_conf(m, P[ev], Qe)
            rules = [("fixed", None, 0.70)]
            rules += [("retained_accuracy", t, None) for t in TARGET_RETAINED_ACC]
            rules += [("error_capture", t, None) for t in TARGET_ERROR_CAPTURE]
            for kind, target, fixed in rules:
                tau = fixed if fixed is not None else choose_threshold(y[cal], pc, cc, kind, target)
                rr = routing_row(y[ev], pe, ce, tau)
                chosen.append({"seed": seed, "fold": fold, "method": m, "rule": kind,
                               "target": target, "threshold": tau, "eval_events": len(ev),
                               "reviewed": int((ce < tau).sum()), "errors_captured": rr["errors_captured"],
                               "errors_total": rr["errors_total"], "uncaught_errors": rr["uncaught_errors"],
                               "auto_correct": int(((ce >= tau) & (pe == y[ev])).sum()),
                               "auto_events": int((ce >= tau).sum())})
    return oof, temps, chosen


def run(name, y, P, classes, out, primary_seed=0, focus_classes=()):
    out = Path(out)
    (out / name).mkdir(parents=True, exist_ok=True)
    P = P / P.sum(1, keepdims=True)
    summaries, chosen_all, temps_all = [], [], []
    primary = None
    for r in range(REPEATS):
        oof, temps, chosen = cross_fit(y, P, seed=r)
        temps_all += temps
        chosen_all += chosen
        for m in METHODS:
            pred, conf = predicted_and_conf(m, P, oof[m])
            s = summarise(name, m, y, pred, oof[m], conf)
            s["repeat"] = r
            summaries.append(s)
        if r == primary_seed:
            primary = oof
    S = pd.DataFrame(summaries)
    num = [c for c in S.columns if c not in ("dataset_protocol", "method", "repeat", "events")]
    agg = S.groupby("method", sort=False)[num].agg(["mean", "min", "max"])
    agg.columns = [f"{a}_{b}" for a, b in agg.columns]
    agg = agg.reindex(METHODS).reset_index()
    agg.insert(0, "dataset_protocol", name)
    agg.to_csv(out / name / "calibration_summary.csv", index=False)
    S.to_csv(out / name / "calibration_summary_by_repeat.csv", index=False)

    # routing sweep and reliability tables (primary repeat)
    sweep, rel = [], []
    for m in METHODS:
        pred, conf = predicted_and_conf(m, P, primary[m])
        for t in THRESHOLDS:
            sweep.append({"method": m, **routing_row(y, pred, conf, t)})
        t_rel, _, _ = reliability(conf, (pred == y).astype(float))
        t_rel.insert(0, "method", m)
        rel.append(t_rel)
    pd.DataFrame(sweep).to_csv(out / name / "routing_sweep.csv", index=False)
    pd.concat(rel).to_csv(out / name / "reliability_bins.csv", index=False)

    # data-selected thresholds, evaluated out of fold
    C = pd.DataFrame(chosen_all)
    g = (C.groupby(["method", "rule", "target", "seed"], dropna=False)
         .agg(threshold_mean=("threshold", "mean"), threshold_fold_min=("threshold", "min"),
              threshold_fold_max=("threshold", "max"), events=("eval_events", "sum"),
              reviewed=("reviewed", "sum"), errors_captured=("errors_captured", "sum"),
              errors_total=("errors_total", "sum"), auto_correct=("auto_correct", "sum"),
              auto_events=("auto_events", "sum")).reset_index())
    g["review_fraction"] = g.reviewed / g.events
    g["error_capture_rate"] = g.errors_captured / g.errors_total
    g["retained_accuracy"] = g.auto_correct / g.auto_events.where(g.auto_events > 0)
    h = (g.groupby(["method", "rule", "target"], dropna=False)
         [["threshold_mean", "review_fraction", "error_capture_rate", "retained_accuracy"]]
         .agg(["mean", "min", "max"]))
    h.columns = [f"{a}_{b}" for a, b in h.columns]
    h = h.reset_index()
    h["method"] = pd.Categorical(h["method"], METHODS, ordered=True)
    h = h.sort_values(["rule", "target", "method"])
    h.insert(0, "dataset_protocol", name)
    h.to_csv(out / name / "selected_thresholds_out_of_fold.csv", index=False)

    # per predicted class, raw vs best top-label calibration (primary repeat)
    rows = []
    for m in ["raw", "temperature", "toplabel_iso", "toplabel_iso_c"]:
        pred, conf = predicted_and_conf(m, P, primary[m])
        for k in np.unique(pred):
            sel = pred == k
            corr = (y[sel] == k)
            rows.append({"method": m, "predicted_class": classes[k], "predicted_events": int(sel.sum()),
                         "precision": corr.mean(), "mean_confidence": conf[sel].mean(),
                         "confidence_minus_precision": conf[sel].mean() - corr.mean(),
                         "wrong_predictions": int((~corr).sum()),
                         "wrong_routed_at_0_70": int(((~corr) & (conf[sel] < 0.70)).sum()),
                         "correct_routed_at_0_70": int((corr & (conf[sel] < 0.70)).sum())})
    pcl = pd.DataFrame(rows)
    pcl.to_csv(out / name / "per_predicted_class.csv", index=False)

    # deployment calibrators fitted on the whole held-out set (for Phase 4)
    params = {m: CALIBRATORS[m]().fit(P, y).params() for m in METHODS if m != "raw"}
    with open(out / name / "deployment_calibrators.json", "w") as fh:
        json.dump({"classes": classes, "fitted_on_events": int(len(y)), "methods": params,
                   "temperature_cross_fit_values": temps_all}, fh)

    means = agg.set_index("method")
    show = ["accuracy_mean", "ece_15_equal_width_mean", "ece_15_equal_width_min", "ece_15_equal_width_max",
            "ece_15_equal_mass_mean", "brier_mean", "log_loss_mean", "error_detection_auroc_mean",
            "review_fraction_at_0_70_mean", "error_capture_at_0_70_mean", "retained_accuracy_at_0_70_mean"]
    print(f"\n=== {name}: {len(y):,} events, accuracy {np.mean(P.argmax(1) == y):.4f}; "
          f"temperature T = {np.mean(temps_all):.3f} [{min(temps_all):.3f}, {max(temps_all):.3f}]")
    print(means[show].round(4).to_string())
    if focus_classes:
        print(pcl[pcl.predicted_class.isin(focus_classes)].round(3).to_string(index=False))
    return agg, h, pcl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["cic", "unsw"], required=True)
    ap.add_argument("--pred")
    ap.add_argument("--unsw-dir")
    ap.add_argument("--unsw-protocol", choices=["official", "conservative"])
    ap.add_argument("--name", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--focus", nargs="*", default=[])
    a = ap.parse_args()
    if a.dataset == "cic":
        y, P, classes, _ = load_cic(a.pred)
    else:
        y, P, classes, _ = load_unsw(a.unsw_dir, a.unsw_protocol)
    run(a.name, y, P, classes, a.out, focus_classes=a.focus)


if __name__ == "__main__":
    main()
