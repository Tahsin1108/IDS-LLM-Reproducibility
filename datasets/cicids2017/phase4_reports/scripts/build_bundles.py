"""
Phase 4, step 3: build CIC-IDS2017 evidence bundles, the A0 template reports
and the prompt bank, using exactly the UNSW-NB15 ablation design.

Inputs : selected_events.csv (step 1) and the Phase 4A SHAP output folder.
Outputs: evidence bundles (LLM-facing and evaluation), A0 reports,
         prompt bank (A1, A2, A3 = UNSW prompt bank v2 builders, unchanged;
         C = the submitted CIC-IDS2017 prompt), and a manifest.

Policy: the shared stage ontology, severities, zones and actions of the
UNSW-NB15 pipeline (identical values to configs/risk_policy.yaml), with
calibrated confidence (Phase 3, per-predicted-class top-label isotonic,
out of fold) used for the risk score and the 0.70 review threshold.
"""
import json
import math
import sys
from pathlib import Path

import pandas as pd

SEL, SHAP_DIR, OUT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
OUT.mkdir(parents=True, exist_ok=True)

SCHEMA_VERSION = "1.0"
POLICY_VERSION = "SHARED-POLICY-1.0+CALIBRATED"
MODEL_VERSION = "CIC-RF-PROTOCOL-B-1.0"
ASSET_CRITICALITY = 1.0
REVIEW_THRESHOLD = 0.70

LABEL_TO_STAGE = {
    "BENIGN": "Normal",
    "PortScan": "Reconnaissance",
    "FTP-Patator": "Credential Access",
    "SSH-Patator": "Credential Access",
    "Web Attack - Brute Force": "Exploitation",
    "Web Attack - XSS": "Exploitation",
    "Web Attack - Sql Injection": "Exploitation",
    "DDoS": "Impact / Availability",
    "DoS Hulk": "Impact / Availability",
    "DoS GoldenEye": "Impact / Availability",
    "DoS slowloris": "Impact / Availability",
    "DoS Slowhttptest": "Impact / Availability",
    "Heartbleed": "Impact / Availability",
    "Bot": "Command and Control",
    "Infiltration": "Advanced Intrusion",
}
STAGE_SEVERITY = {"Normal": 0.0, "Reconnaissance": 3.0, "Credential Access": 6.0, "Exploitation": 6.5,
                  "Impact / Availability": 7.0, "Command and Control": 8.0, "Advanced Intrusion": 8.5}
POLICY_ZONES = [
    ("Monitor", 0.0, 2.0, "Log the event and continue monitoring."),
    ("Alert", 2.0, 5.0, "Raise a SOC alert and enrich the event context."),
    ("Block", 5.0, 7.0, "Block the suspected source and initiate investigation."),
    ("Isolation", 7.0, 8.5, "Isolate the affected asset and escalate to incident response."),
    ("Critical Escalation", 8.5, None, "Initiate immediate containment and critical incident escalation."),
]
PROHIBITED = ["Unobserved IP addresses or hostnames", "Unobserved CVE identifiers",
              "Unobserved malware or tool names", "Claims that the predicted class is ground truth",
              "Unsupported causal claims", "Unsupported remediation steps"]


def zone_for(risk):
    for z, lo, hi, act in POLICY_ZONES:
        if (hi is None and risk >= lo) or (hi is not None and lo <= risk < hi):
            return z, act
    raise ValueError(risk)


def fmt_value(v):
    v = float(v)
    if math.isfinite(v) and v == int(v) and abs(v) < 1e15:
        return str(int(v))
    return format(v, ".6g")


def safe(v):
    v = float(v)
    if not math.isfinite(v):
        raise ValueError("non-finite value")
    return v


sel = pd.read_csv(SEL)
top5 = pd.read_csv(SHAP_DIR / "shap_top5_long.csv")
checks = pd.read_csv(SHAP_DIR / "events_with_checks.csv").set_index("event_id")
assert (checks.loc[sel.event_id, "reproduced_prediction"].values == sel.predicted_label.values).all()

llm, evaluation, a0_rows = [], [], []
for _, e in sel.iterrows():
    f = top5[top5.event_id == e.event_id].sort_values("rank")
    assert len(f) == 5, e.event_id
    conf = float(e.calibrated_confidence)
    stage = LABEL_TO_STAGE[e.predicted_label]
    sev = STAGE_SEVERITY[stage]
    risk = round(min(10.0, sev * conf * ASSET_CRITICALITY), 4)
    zone, action = zone_for(risk)
    review = conf < REVIEW_THRESHOLD
    features = [{
        "rank": int(r["rank"]), "transformed_feature_index": int(r.feature_index),
        "transformed_feature_name": r.feature_name,
        "readable_evidence": f"{r.feature_name} = {fmt_value(r.observed_value)}",
        "observed_value": safe(r.observed_value), "shap_value": safe(r.shap_value),
        "absolute_shap_value": safe(r.absolute_shap_value), "direction": r.direction} for _, r in f.iterrows()]
    b = {
        "schema_version": SCHEMA_VERSION, "policy_version": POLICY_VERSION, "dataset": "CIC-IDS2017",
        "evaluation_protocol": "Protocol B — Leakage-controlled",
        "event_id": e.event_id,
        "source_reference": {"source_file": e._source_file, "file_row": int(e._row),
                             "subset_membership": ["cic_balanced_correct_misclassified"]},
        "detector_output": {"model_name": "Random Forest", "model_version": MODEL_VERSION,
                            "predicted_label": e.predicted_label, "prediction_confidence": conf,
                            "uncertainty_score": 1.0 - conf},
        "operational_decision": {"predicted_stage": stage, "stage_severity": sev,
                                 "asset_criticality": ASSET_CRITICALITY, "risk_score": risk,
                                 "policy_zone": zone, "recommended_action": action},
        "human_review": {"required": bool(review), "confidence_threshold": REVIEW_THRESHOLD,
                         "reason": ("Calibrated detector confidence below the fixed 0.70 threshold."
                                    if review else "No mandatory confidence-based referral.")},
        "local_explanation": {"method": "TreeSHAP for predicted class", "top_k": 5, "features": features},
        "grounding_contract": {"allowed_predicted_label": e.predicted_label, "allowed_stage": stage,
                               "allowed_risk_score": risk, "allowed_policy_zone": zone, "allowed_action": action,
                               "allowed_feature_names": [x["transformed_feature_name"] for x in features],
                               "prohibited_claim_types": PROHIBITED},
    }
    llm.append(b)
    ev = json.loads(json.dumps(b))
    ev["evaluation_only"] = {"true_label": e.true_label, "classification_correct": bool(e.correct),
                             "true_stage": LABEL_TO_STAGE[e.true_label],
                             "stage_correct": LABEL_TO_STAGE[e.true_label] == stage,
                             "raw_confidence": float(e.raw_confidence), "selection_stratum": e.stratum}
    evaluation.append(ev)

for name, rows in [("cic_balanced_llm_facing.jsonl", llm), ("cic_balanced_evaluation.jsonl", evaluation)]:
    with open(OUT / name, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n")
assert not any("evaluation_only" in r for r in llm)


# ---------------------------------------------------------------- A0 template
def feature_lines(bundle):
    return "\n".join(f"- {x['readable_evidence']}; SHAP={x['shap_value']:.6f}; {x['direction']}."
                     for x in bundle["local_explanation"]["features"])


def build_template_report(bundle):  # identical to the UNSW-NB15 A0 renderer
    d, o, h = bundle["detector_output"], bundle["operational_decision"], bundle["human_review"]
    return ("Prediction Summary\n"
            f"The detector predicted {d['predicted_label']} with confidence {d['prediction_confidence']:.4f}.\n\n"
            "Evidence\n" f"{feature_lines(bundle)}\n\n"
            "Risk and Policy\n"
            f"The predicted operational stage is {o['predicted_stage']}. "
            f"The confidence-weighted risk score is {o['risk_score']:.4f}, corresponding to the "
            f"{o['policy_zone']} policy zone.\n\n"
            "Recommended Action\n" f"{o['recommended_action']}\n\n"
            "Human Review\n" f"{h['reason']}\n\n"
            "Limitations\n"
            "This report describes the detector output and supplied evidence. It does not establish that the "
            "predicted class is ground truth.")


for b in llm:
    t = build_template_report(b)
    a0_rows.append({"event_id": b["event_id"], "configuration_id": "A0_deterministic_template",
                    "generator": "deterministic_template", "report_text": t,
                    "report_characters": len(t), "report_words": len(t.split())})
pd.DataFrame(a0_rows).to_csv(OUT / "A0_deterministic_template.csv", index=False)


# ------------------------------------------------------ prompt bank (UNSW v2)
def compact_json(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def compact_feature_payload(bundle):
    return [{"feature_name": f["transformed_feature_name"], "readable_evidence": f["readable_evidence"],
             "observed_value": f["observed_value"], "shap_value": f["shap_value"], "direction": f["direction"]}
            for f in bundle["local_explanation"]["features"]]


def build_unconstrained_full_prompt_v2(bundle):
    payload = {"event_id": bundle["event_id"], "detector_output": bundle["detector_output"],
               "operational_decision": bundle["operational_decision"], "human_review": bundle["human_review"],
               "local_features": compact_feature_payload(bundle)}
    system_prompt = "You are a cybersecurity analyst preparing a concise security operations report."
    user_prompt = f"""
Write a professional incident report from the supplied event data.

FORMAT REQUIREMENTS:
- Use exactly the following six headings, each exactly once:
Prediction Summary
Evidence
Risk and Policy
Recommended Action
Human Review
Limitations
- Do not include a title before Prediction Summary.
- Use no more than 180 words.
- Use one short paragraph under each heading.
- Do not reproduce the input JSON.
- Complete the Limitations section before stopping.

Event data:
{compact_json(payload)}
""".strip()
    return system_prompt, user_prompt


def build_constrained_no_shap_prompt_v2(bundle):
    d, o = bundle["detector_output"], bundle["operational_decision"]
    payload = {"predicted_label": d["predicted_label"], "prediction_confidence": d["prediction_confidence"],
               "uncertainty_score": d["uncertainty_score"], "predicted_stage": o["predicted_stage"],
               "risk_score": o["risk_score"], "policy_zone": o["policy_zone"],
               "recommended_action": o["recommended_action"], "human_review": bundle["human_review"]}
    system_prompt = ("You are an evidence-grounded SOC report generator. "
                     "Every factual statement must come directly from the provided evidence.")
    user_prompt = f"""
Generate a concise evidence-grounded report.

Use exactly these six headings, each exactly once:

Prediction Summary
Evidence
Risk and Policy
Recommended Action
Human Review
Limitations

STRICT RULES:
1. Use no more than 150 words.
2. Do not include a report title.
3. Describe the label only as a model prediction.
4. Do not define, explain or characterize the predicted attack class.
5. Do not introduce qualitative labels such as low, moderate, high,
   severe or critical unless those words appear in the input.
6. Copy the supplied confidence, stage, risk score, policy zone and
   recommended action accurately.
7. Under Evidence, write exactly:
   No local feature evidence was supplied in this configuration.
8. Do not invent features, attack behavior, causes, impacts, IP
   addresses, hostnames, CVEs, malware, tools or remediation steps.
9. Complete the Limitations section before stopping.

Supplied evidence:
{compact_json(payload)}
""".strip()
    return system_prompt, user_prompt


def build_constrained_full_prompt_v2(bundle):
    features = compact_feature_payload(bundle)
    d, o = bundle["detector_output"], bundle["operational_decision"]
    payload = {"predicted_label": d["predicted_label"], "prediction_confidence": d["prediction_confidence"],
               "uncertainty_score": d["uncertainty_score"], "predicted_stage": o["predicted_stage"],
               "risk_score": o["risk_score"], "policy_zone": o["policy_zone"],
               "recommended_action": o["recommended_action"], "human_review": bundle["human_review"],
               "local_features": features}
    allowed_feature_names = [f["feature_name"] for f in features]
    system_prompt = ("You are an evidence-grounded SOC report generator. "
                     "Every factual statement must be traceable to the supplied detector, policy or SHAP evidence.")
    user_prompt = f"""
Generate a concise evidence-grounded report.

Use exactly these six headings, each exactly once:

Prediction Summary
Evidence
Risk and Policy
Recommended Action
Human Review
Limitations

STRICT RULES:
1. Use no more than 230 words.
2. Do not include a report title.
3. Do not reproduce or summarize the input JSON structure.
4. Describe the label only as a model prediction.
5. Prediction Summary must contain only the predicted label,
   confidence and uncertainty.
6. Evidence must contain exactly five bullet points.
7. Each Evidence bullet must include:
   feature name, observed value, SHAP value and direction.
8. Mention each supplied feature exactly once.
9. Do not mention any feature outside this whitelist:
   {allowed_feature_names}
10. Preserve whether each feature supports or opposes the prediction.
11. Copy the stage, risk score, zone and action accurately.
12. Do not invent attack behavior, causes, impacts, IP addresses,
    hostnames, CVEs, malware, tools or extra remediation.
13. Human Review must follow the supplied review decision.
14. Limitations must state that the report is limited to detector
    and supplied SHAP evidence.
15. Complete the Limitations section before stopping.

Supplied evidence:
{compact_json(payload)}
""".strip()
    return system_prompt, user_prompt


def build_submitted_cic_prompt(bundle):
    """The prompt format of the submitted CIC-IDS2017 evaluation
    (artifacts/prompts/instance_level_llm_prompts_300.csv; system prompt and
    decoding from notebooks/Test.ipynb, generate_incident_report)."""
    d, o = bundle["detector_output"], bundle["operational_decision"]
    lines = "\n".join(
        f"{i}. {f['transformed_feature_name']} = {f['observed_value']:.4f}, "
        f"SHAP contribution = {f['shap_value']:.6f}, effect = {f['direction']}"
        for i, f in enumerate(bundle["local_explanation"]["features"], start=1))
    user_prompt = (
        "You are a SOC analyst assistant. Generate an incident report using ONLY the evidence below.\n\n"
        "Do not invent IP addresses, hostnames, malware names, users, tools, or attack details.\n"
        "Do not mention any feature that is not listed in the local evidence.\n\n"
        "Evidence:\n"
        f"Predicted IDS label: {d['predicted_label']}\n"
        f"Prediction confidence: {d['prediction_confidence']:.4f}\n"
        f"Mapped attack stage: {o['predicted_stage']}\n"
        f"Risk score: {o['risk_score']}\n"
        f"Recommended action: {o['recommended_action']}\n\n"
        "Instance-level local explanation:\n"
        f"{lines}\n\n"
        "Write the report using these headings:\n"
        "1. Incident Summary\n2. Recommended Response\n3. Supporting Evidence\n"
        "4. Risk Interpretation\n5. Analyst Verification Steps")
    system_prompt = ("You are a careful SOC analyst assistant. Use only the supplied evidence. "
                     "Do not invent IP addresses, hostnames, malware names, users, tools, or attack details.")
    return system_prompt, user_prompt


BUILDERS = {"A1_unconstrained_full": build_unconstrained_full_prompt_v2,
            "A2_constrained_no_shap": build_constrained_no_shap_prompt_v2,
            "A3_constrained_full": build_constrained_full_prompt_v2,
            "C_submitted_cic_prompt": build_submitted_cic_prompt}
bank = []
for b in llm:
    for cid, fn in BUILDERS.items():
        s, u = fn(b)
        bank.append({"event_id": b["event_id"], "configuration_id": cid,
                     "prompt_version": "2.0" if cid.startswith("A") else "submitted-cic",
                     "system_prompt": s, "user_prompt": u, "user_prompt_characters": len(u)})
with open(OUT / "cic_qwen_prompt_bank.jsonl", "w", encoding="utf-8") as fh:
    for r in bank:
        fh.write(json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n")

ev = pd.DataFrame([{**{k: v for k, v in r["operational_decision"].items()},
                    "review": r["human_review"]["required"],
                    "correct": r["evaluation_only"]["classification_correct"]} for r in evaluation])
summary = {"events": len(llm), "correct": int(ev.correct.sum()),
           "policy_zone_counts": ev.policy_zone.value_counts().to_dict(),
           "stage_counts": ev.predicted_stage.value_counts().to_dict(),
           "human_review_required": int(ev.review.sum()),
           "prompts": pd.DataFrame(bank).groupby("configuration_id").user_prompt_characters.agg(["count", "mean", "max"]).round(0).to_dict(orient="index"),
           "policy": {"stage_severity": STAGE_SEVERITY, "label_to_stage": LABEL_TO_STAGE,
                      "zones": [{"zone": z, "lower": lo, "upper": hi, "action": a} for z, lo, hi, a in POLICY_ZONES],
                      "asset_criticality": ASSET_CRITICALITY, "review_threshold": REVIEW_THRESHOLD,
                      "confidence": "calibrated (Phase 3 per-predicted-class top-label isotonic, out of fold)"}}
with open(OUT / "bundle_manifest.json", "w") as fh:
    json.dump(summary, fh, indent=2)
print(json.dumps({k: summary[k] for k in ["events", "correct", "policy_zone_counts", "stage_counts", "human_review_required", "prompts"]}, indent=1))
