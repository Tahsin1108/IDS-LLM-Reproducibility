"""
Phase 6: independent rater survey (Reviewer 1, points 6 and 9) and two policy
edge cases.

Raters. Two people with security background, not authors, answered the
"Attack Stage Survey" independently and blind to the study's policy
(rater_form/index.html). They are anonymised as Rater A and B. The study's
mapping, severities and zones are the reference; nothing is changed.
  - stage mapping: agreement and Cohen's kappa (rater vs rater, rater vs study,
    rater vs ATT&CK-implied stage);
  - stage severity: rank agreement with the study's severities;
  - first response at high confidence (about 95%): compared with the zone the
    policy gives at confidence 0.95.

Edge cases.
  - Events with calibrated confidence 0 (CIC-IDS2017 Protocol B, full test set).
  - Label spelling: "Web Attack - SQL Injection" (configs/risk_policy.yaml) vs
    "Web Attack - Sql Injection" (dataset label); Heartbleed's stage differs
    between the config (Impact) and the submitted notebook (Exploitation / Credential).

Usage: python raters_and_edge_cases.py <raters_dir> <results_dir> <repo_root>
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, spearmanr
from sklearn.metrics import cohen_kappa_score

RATERS, RES, REPO = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]).resolve()
STAGES = ["Reconnaissance", "Credential Access", "Exploitation", "Impact / Availability",
          "Command and Control", "Advanced Intrusion"]
SEV = {"Reconnaissance": 3.0, "Credential Access": 6.0, "Exploitation": 6.5, "Impact / Availability": 7.0,
       "Command and Control": 8.0, "Advanced Intrusion": 8.5}
THR = (2.0, 5.0, 7.0, 8.5)
ACTIONS = ["Monitor only (log it)", "Alert a SOC analyst", "Block the source IP", "Isolate the affected host",
           "Isolate the host and escalate immediately"]
ZONES = ["Monitor", "Alert", "Block", "Isolation", "Critical Escalation"]


def norm(c):
    return c.replace("–", "-")


raters = {chr(65 + i): json.load(open(p, encoding="utf-8")) for i, p in enumerate(sorted(RATERS.glob("rater_*.json")))}
att = pd.read_csv(RES / "table_attack_mapping.csv")
att["class"] = att["class"].map(norm)

# ---- profiles (no names)
pd.DataFrame([{"Rater": k, "Years of security experience": v["respondent"]["years_experience"],
               "Background": v["respondent"]["background"], "Form version": v["form_version"]}
              for k, v in raters.items()]).to_csv(RES / "table_rater_profiles.csv", index=False)

# ---- stage mapping
rows = []
for i, ref in att.iterrows():
    row = {"Dataset": ref.dataset, "Class": ref["class"], "Study stage": ref.study_stage,
           "ATT&CK-implied stage": ref.attack_implied_stage if isinstance(ref.attack_implied_stage, str) else "",
           "ATT&CK verdict": ref.verdict}
    for k, v in raters.items():
        m = next(x for x in v["stage_mapping"] if norm(x["class"]) == ref["class"])
        row[f"Rater {k}"] = m["best_stage"]
        row[f"Rater {k} also plausible"] = m["also_plausible"]
        row[f"Rater {k} certainty"] = m["certainty"]
    rows.append(row)
mp = pd.DataFrame(rows)
mp.to_csv(RES / "table_rater_stage_mapping.csv", index=False)

ks = list(raters)
agree = []


def add(name, a, b):
    agree.append({"Comparison": name, "Classes": len(a), "Same stage": int((a == b).sum()),
                  "Agreement": f"{100 * (a == b).mean():.1f}%", "Cohen's kappa": round(cohen_kappa_score(a, b), 3)})


for i in range(len(ks)):
    for j in range(i + 1, len(ks)):
        add(f"Rater {ks[i]} vs Rater {ks[j]}", mp[f"Rater {ks[i]}"], mp[f"Rater {ks[j]}"])
for k in ks:
    add(f"Rater {k} vs study mapping", mp[f"Rater {k}"], mp["Study stage"])
has_att = mp["ATT&CK-implied stage"].str.len() > 0
single = has_att & ~mp["ATT&CK-implied stage"].str.contains("/")
for k in ks:
    add(f"Rater {k} vs ATT&CK-implied stage (classes with one)", mp.loc[single, f"Rater {k}"],
        mp.loc[single, "ATT&CK-implied stage"])
add("Study mapping vs ATT&CK-implied stage (classes with one)", mp.loc[single, "Study stage"],
    mp.loc[single, "ATT&CK-implied stage"])
all_same = np.logical_and.reduce([mp[f"Rater {k}"] == mp["Study stage"] for k in ks])
agree.append({"Comparison": "All raters choose the study stage", "Classes": len(mp), "Same stage": int(all_same.sum()),
              "Agreement": f"{100 * all_same.mean():.1f}%", "Cohen's kappa": ""})
lenient = np.logical_and.reduce([(mp[f"Rater {k}"] == mp["Study stage"]) |
                                 (mp[f"Rater {k} also plausible"] == mp["Study stage"]) for k in ks])
agree.append({"Comparison": "Study stage named as best or 'also plausible' by every rater", "Classes": len(mp),
              "Same stage": int(lenient.sum()), "Agreement": f"{100 * lenient.mean():.1f}%", "Cohen's kappa": ""})
pd.DataFrame(agree).to_csv(RES / "table_rater_mapping_agreement.csv", index=False)
cons = mp[np.logical_and.reduce([mp[f"Rater {k}"] == mp[f"Rater {ks[0]}"] for k in ks]) &
          (mp[f"Rater {ks[0]}"] != mp["Study stage"])]
cons.to_csv(RES / "table_rater_consensus_differs_from_study.csv", index=False)

# ---- severity
sv = pd.DataFrame({"Stage": STAGES, "Study severity": [SEV[s] for s in STAGES],
                   **{f"Rater {k}": [raters[k]["stage_severity"][s] for s in STAGES] for k in ks}})
sv["Raters mean"] = sv[[f"Rater {k}" for k in ks]].mean(axis=1)
sv.to_csv(RES / "table_rater_severity.csv", index=False)
sc = []
for col in [f"Rater {k}" for k in ks] + ["Raters mean"]:
    rho, p = spearmanr(sv["Study severity"], sv[col])
    tau, _ = kendalltau(sv["Study severity"], sv[col])
    sc.append({"Rater": col, "Spearman rho vs study": round(rho, 3), "p": round(p, 3), "Kendall tau": round(tau, 3),
               "Mean difference (rater - study)": round((sv[col] - sv["Study severity"]).mean(), 2)})
if len(ks) == 2:
    rho, p = spearmanr(sv[f"Rater {ks[0]}"], sv[f"Rater {ks[1]}"])
    sc.append({"Rater": "Rater A vs Rater B", "Spearman rho vs study": round(rho, 3), "p": round(p, 3),
               "Kendall tau": round(kendalltau(sv["Rater A"], sv["Rater B"])[0], 3), "Mean difference (rater - study)": ""})
pd.DataFrame(sc).to_csv(RES / "table_rater_severity_agreement.csv", index=False)

# ---- first response vs policy zone at confidence 0.95
zone95 = {s: int(np.searchsorted(THR, round(SEV[s] * 0.95, 4), side="right")) for s in STAGES}
fr = pd.DataFrame({"Stage": STAGES, "Policy zone at confidence 0.95": [ZONES[zone95[s]] for s in STAGES],
                   **{f"Rater {k}": [raters[k]["first_response_at_high_confidence"][s] for s in STAGES] for k in ks}})
fr.to_csv(RES / "table_rater_first_response.csv", index=False)
fa = []
for k in ks:
    r = np.array([ACTIONS.index(raters[k]["first_response_at_high_confidence"][s]) for s in STAGES])
    z = np.array([zone95[s] for s in STAGES])
    fa.append({"Rater": k, "Stages": len(STAGES), "Same as policy": int((r == z).sum()),
               "Within one step": int((np.abs(r - z) <= 1).sum()),
               "Rater stricter": int((r > z).sum()), "Rater milder": int((r < z).sum()),
               "Linear weighted kappa": round(cohen_kappa_score(r, z, weights="linear", labels=list(range(5))), 3)})
pd.DataFrame(fa).to_csv(RES / "table_rater_first_response_agreement.csv", index=False)

# ---- edge case: calibrated confidence 0 on the full CIC-IDS2017 Protocol B test set
sys.path.insert(0, str(Path(__file__).parent))
sys.argv = [sys.argv[0], str(REPO), str(RES), str(RES)]
import sensitivity as S  # noqa: E402
y, P, classes, _ = S.load_cic(REPO / "datasets" / "cicids2017" / "phase2_leakage" / "results" / "predictions"
                              / "test_predictions_B.csv.gz")
conf = S.oof_conf(y, P)
pred = np.asarray(classes)[P.argmax(1)]
z0 = conf == 0
zc = pd.DataFrame({"predicted": pred[z0], "correct": (P.argmax(1) == y)[z0]})
zt = zc.groupby("predicted").agg(events=("correct", "size"), correct=("correct", "sum")).reset_index()
zt.loc[len(zt)] = ["All", int(z0.sum()), int(zc.correct.sum())]
zt["note"] = "risk 0 -> Monitor zone; confidence < 0.70 -> always routed to human review"
zt.to_csv(RES / "table_zero_calibrated_confidence.csv", index=False)

# ---- edge case: label spelling and Heartbleed
import yaml  # noqa: E402
pol = yaml.safe_load(open(REPO / "configs" / "risk_policy.yaml"))
labels = {c[2:] for c in pd.read_csv(REPO / "datasets" / "cicids2017" / "phase2_leakage" / "results" / "predictions" /
                                     "test_predictions_D.csv.gz", nrows=1).columns if c.startswith("p_")}
notes = [{"Item": "Model classes (Protocol D, all 15 labels)", "Finding": ", ".join(sorted(labels))},
         {"Item": "Policy labels missing from the dataset labels",
          "Finding": ", ".join(sorted(set(pol["raw_label_to_stage"]) - labels)) or "none"},
         {"Item": "Dataset labels missing from the policy", "Finding": ", ".join(sorted(labels - set(pol["raw_label_to_stage"]))) or "none"},
         {"Item": "Heartbleed stage in configs/risk_policy.yaml", "Finding": pol["raw_label_to_stage"].get("Heartbleed")},
         {"Item": "Heartbleed in the Phase 4 report set and in Protocol B predictions",
          "Finding": f"{int((pred == 'Heartbleed').sum())} predictions in Protocol B; none in the report sets"}]
pd.DataFrame(notes).to_csv(RES / "table_policy_label_notes.csv", index=False)

pd.set_option("display.width", 250)
for f in ["table_rater_mapping_agreement", "table_rater_consensus_differs_from_study", "table_rater_severity_agreement",
          "table_rater_first_response", "table_rater_first_response_agreement", "table_zero_calibrated_confidence",
          "table_policy_label_notes"]:
    t = pd.read_csv(RES / f"{f}.csv")
    if f == "table_rater_consensus_differs_from_study":
        t = t[["Dataset", "Class", "Study stage", "ATT&CK-implied stage", "Rater A", "Rater B"]]
    print(f"\n== {f}\n{t.to_string(index=False)}")
