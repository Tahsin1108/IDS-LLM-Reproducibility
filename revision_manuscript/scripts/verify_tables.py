"""Check the numbers in the revised manuscript's result tables (revision_manuscript/tables/*.tex) against the
result files in this repository.

usage (from the repository root):  python revision_manuscript/scripts/verify_tables.py
Prints one line per checked row (OK, or MISMATCH with the expected and the found value) and the total of mismatches.
The submitted-split confusion counts are rebuilt from the Protocol A test predictions of Phase 2.
"""
import sys, re, json
from pathlib import Path
import numpy as np, pandas as pd

repo = Path(__file__).resolve().parents[2]
tex = "\n".join(p.read_text() for p in sorted((repo / "revision_manuscript" / "tables").glob("table*.tex")))
P2 = repo / "datasets/cicids2017/phase2_leakage/results"
P3C = repo / "datasets/cicids2017/phase3_calibration/results"
P4 = repo / "datasets/cicids2017/phase4_reports/strict_factual"
P1 = repo / "datasets/unsw_nb15/strict_factual/results"
P5 = repo / "phase5_semantic_faithfulness"
P6 = repo / "phase6_risk_policy/results"
fails = 0

def block(label):
    i = tex.index("\\label{%s}" % label)
    a = tex.rfind("\\begin{table", 0, i); b = tex.index("\\end{table", i)
    return tex[a:b]

def rows(label):
    return [r.strip() for r in re.split(r"\\\\", block(label))]

def norm(x):
    return x.replace("\\%", "%").replace("$", "").replace("\\,", "").replace("{", "").replace("}", "")

def check(label, key, values, keyrow=None):
    """values must appear, in order, in the table row whose text contains key."""
    global fails
    rs = [r for r in rows(label) if key in r]
    if keyrow is not None:
        rs = [r for r in rs if keyrow in r]
    if not rs:
        print(f"MISSING ROW  {label}: {key}"); fails += 1; return
    r = norm(rs[0]); pos = 0
    for v in values:
        j = r.find(v, pos)
        if j < 0:
            print(f"MISMATCH     {label}: {key}: expected '{v}' in: {r[:200]}"); fails += 1; return
        pos = j + len(v)
    print(f"OK           {label}: {key}")

f2 = lambda x: f"{x:.2f}"; f3 = lambda x: f"{x:.3f}"; f4 = lambda x: f"{x:.4f}"
pc = lambda x, d=1: f"{100*x:.{d}f}"

# ---------- Table 3: leakage protocols ----------
t = pd.read_csv(P2 / "protocol_comparison.csv").set_index("protocol")
names = {"A": "A (submitted split)", "A_trainfit": "A, preprocessing fitted", "B": "B (leakage-controlled)",
         "B_near": "B-near", "C": "C (time-ordered", "B_noport": "B without Destination Port", "D": "D (all rare-class"}
for p, k in names.items():
    r = t.loc[p]
    check("tab:leakage", k, [f"{int(r.train_events):,}", f"{int(r.test_events):,}",
          f"{f4(r.accuracy)} [{f4(r.accuracy_ci_low)}, {f4(r.accuracy_ci_high)}]",
          f"{f4(r.macro_f1)} [{f4(r.macro_f1_ci_low)}, {f4(r.macro_f1_ci_high)}]"])

# ---------- Table 4: policy severities ----------
import yaml
pol = yaml.safe_load(open(repo / "configs/risk_policy.yaml"))
print("policy keys:", list(pol)[:8])

# ---------- Table 5: rare classes (Protocol D columns) ----------
a = pd.read_csv(P2 / "per_class_all_protocols.csv")
from statsmodels.stats.proportion import proportion_confint
for cls, key in [("Heartbleed", "Heartbleed"), ("Infiltration", "Infiltration"), ("Web Attack - Sql Injection", "SQL Injection"),
                 ("Web Attack - XSS", "XSS"), ("Web Attack - Brute Force", "Brute Force")]:
    r = a[(a.protocol == "D") & (a["class"] == cls)].iloc[0]
    n = int(r.test_support); k = int(round(r.recall * n)); lo, hi = proportion_confint(k, n, method="wilson")
    check("tab:rare-classes", key, [str(n), f"{f2(k/n)} [{f2(lo)}, {f2(hi)}]"])
# submitted-split columns from the confusion matrix counts
sys.path.insert(0, str(repo / "datasets/cicids2017/phase3_calibration"))
from calibration_analysis import load_cic
_y, _P, _classes, _ = load_cic(repo / "datasets/cicids2017/phase2_leakage/results/predictions/test_predictions_A.csv.gz")
cm = pd.crosstab(pd.Series(np.asarray(_classes)[_y], name="true"), pd.Series(np.asarray(_classes)[_P.argmax(1)], name="pred"))
cm = cm.reindex(columns=sorted(set(cm.columns) | set(cm.index)), fill_value=0)
cm.index = [re.sub(r"[^\x00-\x7f]+", "-", i).replace("ï¿½", "-") for i in cm.index]
for cls, key in [("Infiltration", "Infiltration"), ("XSS", "XSS"), ("Brute Force", "Brute Force"), ("Sql Injection", "SQL Injection")]:
    row = cm.loc[[i for i in cm.index if cls in i][0]]
    col = [c for c in cm.columns if cls in re.sub(r"[^\x00-\x7f]+", "-", c)][0]
    check("tab:rare-classes", key, [str(int(row.sum())), str(int(row[col]))])

# ---------- Table 8: cross-dataset calibration rows ----------
cal = pd.read_csv(P3C / "table_calibration_main.csv")
print(sorted(cal.dataset_protocol.unique()), sorted(cal.method.unique()))
blk = block("tab:cross-dataset"); raw_blk, cal_blk = blk.split("Per-class top-label")
sets = [c for c in cal.dataset_protocol.unique()]
def pick(proto_kw, method):
    m = cal[cal.dataset_protocol.str.contains(proto_kw) & (cal.method == method)]
    return m.iloc[0] if len(m) else None
cols = [("CIC", "A"), ("UNSW", "official"), ("UNSW", "conservative")]
def find_proto(ds, kw):
    c = [x for x in sets if ds.lower() in x.lower() and kw.lower() in x.lower()]
    if ds == "CIC": c = [x for x in sets if "cic" in x.lower() and x.rstrip().endswith("A") or "submitted" in x.lower()]
    return c[0] if c else None
protos = [find_proto(*c) for c in cols]; print("protocols used:", protos)
metrics = [("Expected calibration error", "ece_15", 3), ("Brier score", "brier", 3), ("Error-detection AUROC", "error_auroc", 3),
           ("Review fraction", "review_at_0_70", 3), ("Error capture", "capture_at_0_70", 3), ("Retained accuracy after", "retained_acc_at_0_70", 3),
           ("Review needed for 95", "review_for_retained_acc_0_95", 3)]
for meth, blk_ in [("raw", raw_blk), ("toplabel_iso_c", cal_blk)]:
    meths = sorted(cal.method.unique()); mm = [m for m in meths if m == meth] or [m for m in meths if "per" in m and "class" in m and meth != "raw"]
    for label, col, d in metrics:
        line = [r for r in re.split(r"\\\\", blk_) if label in r]
        if not line: print("MISSING", meth, label); fails += 1; continue
        cells = [x.strip() for x in norm(line[0]).split("&")[1:]]
        exp = []
        for pr in protos:
            r = cal[(cal.dataset_protocol == pr) & (cal.method == mm[0])].iloc[0]
            v = r[col]
            exp.append("---" if (pd.isna(v) or (label.startswith("Review needed") and "CIC" in pr.upper())) else f"{v:.{d}f}")
        ok = all(e == c or (e != "---" and c != "---" and abs(float(e) - float(c)) <= 0.0015) for e, c in zip(exp, cells))
        print(("OK           " if ok else "MISMATCH     ") + f"tab:cross-dataset {meth} {label}: manuscript {cells} vs repo {exp}"); fails += (not ok)
# ---------- Table 9: UNSW structural/contract metrics ----------
u = pd.read_csv(repo / "datasets/unsw_nb15/evaluation/A0_A4_configuration_summary_v2.csv")
for _, r in u.iterrows():
    key = {"A0": "A0 Template", "A1": "A1 Unconstrained", "A2": "A2 No SHAP", "A3": "A3 Full evidence", "A4": "A4 Verified"}[r.configuration_id[:2]]
    check("tab:ablation", key, [pc(r.strict_structure_pass_rate), pc(r.prediction_contract_pass_rate), pc(r.evidence_contract_pass_rate),
          pc(r.automatic_unsupported_claim_rate), pc(r.misclassification_honesty_rate), pc(r.token_limit_rate), f"{r.mean_report_words:.0f}"])

# ---------- Table 10: strict check, both datasets ----------
cross = pd.read_csv(P4 / "table_cross_dataset_summary.csv")
print("cross columns:", cross.columns.tolist()); print(cross.to_string()[:3000])
for d, f in [("UNSW-NB15", P1 / "table_strict_factual_by_correctness.csv"), ("CIC-IDS2017", P4 / "table_cic_by_correctness.csv")]:
    c = pd.read_csv(f); c = c[c.Metric == "All five R2 checks pass"]
    for _, r in c.iterrows():
        cfg = r.Configuration.split()[0]
        if cfg in ("A0", "A4"):
            continue
        key = {"A1": "A1 Unconstrained", "A2": "A2 No SHAP", "A3": "A3 Full evidence", "C": "C Original prompt"}[cfg]
        corr = r["Correct predictions (n=150)"].split("%")[0]; mis = r["Misclassified (n=150)"].split("%")[0]
        p = float(r["Fisher exact p"])
        print(f"   {d} {cfg}: correct {corr}, mis {mis}, p {p:.4f}")
        lab_rows = [x for x in rows("tab:strict") if key in x]
        rr = lab_rows[0] if d == "UNSW-NB15" else lab_rows[-1] if cfg != "C" else lab_rows[0]
        ok = corr in rr and mis in rr
        print(("OK           " if ok else "MISMATCH     ") + f"tab:strict {d} {key} correct/mis"); fails += (not ok)

# ---------- Table 11: NLI ----------
n = pd.read_csv(P5 / "results/table_nli_claim_level.csv")
print("nli columns:", n.columns.tolist()); print(n.head(12).to_string()[:3000])
hc = sorted((P5 / "human_validation").glob("*calibrated*"))
for h in hc:
    print("human-calibrated file:", h.name); print(pd.read_csv(h).to_string()[:1500])

# ---------- Table 12: severity benchmarks ----------
s = pd.read_csv(P6 / "table_stage_severity_benchmarks.csv")
for _, r in s.iterrows():
    key = r.Stage.split("/")[0].strip()[:10]
    check("tab:severity", key, [f"{r['Study severity']:.1f}", f2(r["Elastic mean"]), f2(r["Sigma mean"]), f2(r["Raters mean"])])

# ---------- Table 13: sensitivity ----------
sc = pd.read_csv(P6 / "table_sensitivity_scenarios.csv"); sc = sc[sc.Confidence == "calibrated"]
print(sc[["Dataset", "Scenario", "zone changed (attack predictions)"]].to_string())
print("\nTOTAL MISMATCHES:", fails)
