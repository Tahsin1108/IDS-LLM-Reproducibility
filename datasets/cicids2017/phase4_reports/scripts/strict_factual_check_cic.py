"""
CIC-IDS2017 profile for the Phase 1 strict factual-consistency checker.

The checking logic is imported unchanged from
datasets/unsw_nb15/strict_factual/strict_factual_check.py; only the
vocabulary (labels, stages, zones, actions, feature names and aliases) is
replaced with the CIC-IDS2017 equivalents, and the configuration list gains
C (the prompt of the submitted CIC-IDS2017 evaluation).

For configuration C, the prompt supplied no policy zone, uncertainty or
human-review decision, so only Reviewer 2's five checks (label, stage,
action, risk score, in-evidence features) and the evidence-contradiction
checks are applied; the extended composite is left empty.

Usage:
  python strict_factual_check_cic.py --checker <path/to/strict_factual_check.py>
      --evidence cic_balanced_evaluation.jsonl --reports <dir with <config>.csv> --out <dir>
"""
import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd

CIC_FEATURES = [
    "Destination Port", "Flow Duration", "Total Fwd Packets", "Total Backward Packets",
    "Total Length of Fwd Packets", "Total Length of Bwd Packets", "Fwd Packet Length Max",
    "Fwd Packet Length Min", "Fwd Packet Length Mean", "Fwd Packet Length Std", "Bwd Packet Length Max",
    "Bwd Packet Length Min", "Bwd Packet Length Mean", "Bwd Packet Length Std", "Flow Bytes/s",
    "Flow Packets/s", "Flow IAT Mean", "Flow IAT Std", "Flow IAT Max", "Flow IAT Min", "Fwd IAT Total",
    "Fwd IAT Mean", "Fwd IAT Std", "Fwd IAT Max", "Fwd IAT Min", "Bwd IAT Total", "Bwd IAT Mean",
    "Bwd IAT Std", "Bwd IAT Max", "Bwd IAT Min", "Fwd PSH Flags", "Bwd PSH Flags", "Fwd URG Flags",
    "Bwd URG Flags", "Fwd Header Length", "Bwd Header Length", "Fwd Packets/s", "Bwd Packets/s",
    "Min Packet Length", "Max Packet Length", "Packet Length Mean", "Packet Length Std",
    "Packet Length Variance", "FIN Flag Count", "SYN Flag Count", "RST Flag Count", "PSH Flag Count",
    "ACK Flag Count", "URG Flag Count", "CWE Flag Count", "ECE Flag Count", "Down/Up Ratio",
    "Average Packet Size", "Avg Fwd Segment Size", "Avg Bwd Segment Size", "Fwd Header Length.1",
    "Fwd Avg Bytes/Bulk", "Fwd Avg Packets/Bulk", "Fwd Avg Bulk Rate", "Bwd Avg Bytes/Bulk",
    "Bwd Avg Packets/Bulk", "Bwd Avg Bulk Rate", "Subflow Fwd Packets", "Subflow Fwd Bytes",
    "Subflow Bwd Packets", "Subflow Bwd Bytes", "Init_Win_bytes_forward", "Init_Win_bytes_backward",
    "act_data_pkt_fwd", "min_seg_size_forward", "Active Mean", "Active Std", "Active Max", "Active Min",
    "Idle Mean", "Idle Std", "Idle Max", "Idle Min",
]

# Own-label patterns (lenient) and the patterns used to detect a *different*
# class being presented as the prediction (strict, specific names only).
CIC_LABEL_PATTERNS = {
    "BENIGN": r"\bbenign\b",
    "PortScan": r"\bport[\s-]*scan(?:ning)?\b",
    "FTP-Patator": r"\bFTP[\s-]*Patator\b",
    "SSH-Patator": r"\bSSH[\s-]*Patator\b",
    "Web Attack - Brute Force": r"\bweb attack\W{0,5}brute[\s-]*force\b|\bbrute[\s-]*force\b",
    "Web Attack - XSS": r"\bXSS\b|\bcross[\s-]*site scripting\b",
    "Web Attack - Sql Injection": r"\bSQL[\s-]*injection\b|\bSQLi\b",
    "DDoS": r"\bDDoS\b",
    "DoS Hulk": r"\bHulk\b",
    "DoS GoldenEye": r"\bGolden[\s-]*Eye\b",
    "DoS slowloris": r"\bslow[\s-]*loris\b",
    "DoS Slowhttptest": r"\bslow[\s-]*http[\s-]*test\b",
    "Heartbleed": r"\bHeart[\s-]*bleed\b",
    "Bot": r"\bBot(?:net)?s?\b",
    "Infiltration": r"\bInfiltration\b",
}
CIC_CONFLICT_PATTERNS = dict(CIC_LABEL_PATTERNS)
CIC_CONFLICT_PATTERNS["Web Attack - Brute Force"] = r"\bweb attack\W{0,5}brute[\s-]*force\b"
CIC_CONFLICT_PATTERNS["BENIGN"] = r"\bBENIGN\b|\bBenign\b"
CIC_CASE_SENSITIVE = {"Bot", "DDoS", "BENIGN"}

CIC_STAGE_PATTERNS = {
    "Normal": r"\bNormal\b",
    "Reconnaissance": r"\bReconnaissance\b",
    "Credential Access": r"\bcredential[\s-]*access\b",
    "Exploitation": r"\bExploitation\b",
    "Command and Control": r"\bcommand[- ](?:and|&)[- ]control\b|\bC2\b",
    "Impact / Availability": r"\bimpact\s*(?:/|and|&)\s*availability\b",
    "Advanced Intrusion": r"\badvanced[- ]intrusion\b",
}
CIC_ZONE_PATTERNS = {
    "Monitor": r"\bmonitor\b",
    "Alert": r"\balert\b",
    "Block": r"\bblock\b",
    "Isolation": r"\bisolat(?:e|ion)\b",
    "Critical Escalation": r"\bcritical escalation\b",
}
CIC_ACTION_KEYS = {
    "Log the event and continue monitoring.": [r"\blog", r"\bmonitor"],
    "Raise a SOC alert and enrich the event context.": [r"\balert\b", r"\benrich"],
    "Block the suspected source and initiate investigation.": [r"\bblock", r"\binvestigat"],
    "Isolate the affected asset and escalate to incident response.": [r"\bisolat", r"\bescalat"],
    "Initiate immediate containment and critical incident escalation.": [r"\bcontain", r"\bescalat"],
}
# Plain-language descriptions of CIC features, and quantities that are not
# CIC-IDS2017 features at all (mapped to an impossible name, so any
# affirmative mention counts as outside the evidence).
CIC_ALIASES = {
    r"\bsource port\b": ["source port (not a CIC-IDS2017 feature)"],
    r"\bprotocol\s*(?:=|:|is\b|was\b)": ["protocol (not a CIC-IDS2017 feature)"],
    r"\b(?:time[- ]to[- ]live|TTL)\b": ["TTL (not a CIC-IDS2017 feature)"],
    r"\bflow duration\b|\bconnection duration\b|\bduration (?:is|of|=)\b": ["Flow Duration"],
    r"\bSYN flags?\b": ["SYN Flag Count"],
    r"\bACK flags?\b": ["ACK Flag Count"],
    r"\bPSH flags?\b": ["PSH Flag Count", "Fwd PSH Flags", "Bwd PSH Flags"],
    r"\bURG flags?\b": ["URG Flag Count", "Fwd URG Flags", "Bwd URG Flags"],
    r"\bFIN flags?\b": ["FIN Flag Count"],
    r"\bRST flags?\b": ["RST Flag Count"],
    r"\b(?:initial |TCP )?window size\b|\bTCP window\b": ["Init_Win_bytes_forward", "Init_Win_bytes_backward"],
    r"\binter[- ]?arrival\b|\bIAT\b": ["Flow IAT Mean", "Flow IAT Std", "Flow IAT Max", "Flow IAT Min",
                                        "Fwd IAT Total", "Fwd IAT Mean", "Fwd IAT Std", "Fwd IAT Max",
                                        "Fwd IAT Min", "Bwd IAT Total", "Bwd IAT Mean", "Bwd IAT Std",
                                        "Bwd IAT Max", "Bwd IAT Min"],
}

CONFIGS = [
    ("A0_deterministic_template", "A0 Template"),
    ("A1_unconstrained_full", "A1 Unconstrained"),
    ("A2_constrained_no_shap", "A2 No SHAP"),
    ("A3_constrained_full", "A3 Full Evidence"),
    ("A4_verified_full", "A4 Verified"),
    ("C_submitted_cic_prompt", "C Submitted CIC prompt"),
]
NOT_SUPPLIED_IN_C = ["zone_correct", "zone_conflict", "confidence_correct", "confidence_conflict",
                     "uncertainty_conflict", "review_correct", "risk_language_conflict", "strict_extended_pass"]


def load_checker(path):
    spec = importlib.util.spec_from_file_location("strict_factual_check", path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    m.LABEL_PATTERNS = CIC_LABEL_PATTERNS
    m.CASE_SENSITIVE_LABELS = CIC_CASE_SENSITIVE
    m.STAGE_PATTERNS = CIC_STAGE_PATTERNS
    m.ZONE_PATTERNS = CIC_ZONE_PATTERNS
    m.ACTION_KEYS = CIC_ACTION_KEYS
    m.UNSW_FEATURES = CIC_FEATURES
    m.COMMON_WORD_FEATURES = set()
    m.CATEGORICAL_BASES = {}
    m.FEATURE_ALIASES = CIC_ALIASES
    m.CONFIGS = CONFIGS
    # conflicts use the strict patterns; the event's own label uses LABEL_PATTERNS
    orig_label_regex = m.label_regex

    def label_regex(label):
        import re
        flags = 0 if label in CIC_CASE_SENSITIVE else re.IGNORECASE
        return re.compile(CIC_CONFLICT_PATTERNS[label], flags)
    m.label_regex = label_regex

    # Several CIC feature names are contained in longer ones ("Packet Length
    # Mean" in "Bwd Packet Length Mean"; "Fwd Header Length" in "Fwd Header
    # Length.1"). A name only counts when it is not part of a longer name.
    def feature_name_regex(name):
        import re
        pre_guards, post_guards = "", ""
        for other in CIC_FEATURES:
            if other != name and name.lower() in other.lower():
                i = other.lower().index(name.lower())
                pre, post = other[:i], other[i + len(name):]
                if pre:
                    pre_guards += f"(?<!{re.escape(pre)})"
                    # also the spelled-out forms ("backward packet length mean")
                    for long in {pre.replace("Bwd", "backward").replace("Fwd", "forward"),
                                 pre.replace("Bwd", "Backward").replace("Fwd", "Forward")} - {pre}:
                        pre_guards += f"(?<!{re.escape(long)})"
                if post:
                    post_guards += f"(?!{re.escape(post)})"
        return re.compile(r"(?<![A-Za-z0-9_])" + pre_guards + re.escape(name) + post_guards + r"(?![A-Za-z0-9_])",
                          re.IGNORECASE)
    m.feature_name_regex = feature_name_regex
    # "Credential Access" is a CIC-IDS2017 stage name, not a reference to
    # unobserved credentials.
    m.ENTITY_PATTERNS = dict(m.ENTITY_PATTERNS)
    m.ENTITY_PATTERNS["user account"] = r"\buser\s*(?:name|account)s?\b|\bcredentials?\b(?![\s-]*access)"
    return m


def refine(m, res, text, bundle):
    """Two CIC-specific refinements, both found during hand-checking:
    1. Stage conflicts count only capitalised stage names. CIC reports use
       'exploitation' and 'reconnaissance' as ordinary words ("prevent further
       exploitation"), which are not claims about the mapped stage.
    2. A port number is not fabricated when it equals the Destination Port
       value supplied in the evidence."""
    import re
    label = bundle["detector_output"]["predicted_label"]
    stage = bundle["operational_decision"]["predicted_stage"]
    reasons = [r for r in str(res.get("failure_reasons") or "").split(" | ") if r]
    sconf = set()
    for sent in m.sentences(text):
        if re.search(r"\bstage\b|kill[- ]chain|phase", sent, re.I):
            for other, pat in CIC_STAGE_PATTERNS.items():
                if other in (stage, label):
                    continue
                if re.search(pat, sent):  # case-sensitive
                    sconf.add(other)
    res["stage_conflict"] = bool(sconf)
    reasons = [r for r in reasons if not r.startswith("stage conflict")]
    if sconf:
        reasons.append("stage conflict: " + ", ".join(sorted(sconf)))
    if res.get("fabricated_indicator"):
        dport = [f["observed_value"] for f in bundle["local_explanation"]["features"]
                 if f["transformed_feature_name"] == "Destination Port"]
        ports = [float(x) for x in re.findall(r"\bport\s+(\d{1,5})\b", text, re.I)]
        others = [n for n, pat in m.INDICATOR_PATTERNS.items() if n != "port number"
                  and any(mm.group(0).lower() not in json.dumps(bundle).lower() for mm in re.finditer(pat, text, re.I))]
        if dport and ports and all(p == dport[0] for p in ports) and not others:
            res["fabricated_indicator"] = False
            reasons = [r for r in reasons if not r.startswith("fabricated indicator")]
    res["stage_ok"] = res["stage_correct"] and not res["stage_conflict"]
    res["strict_r2_pass"] = all([res["label_ok"], res["stage_ok"], res["action_ok"], res["risk_ok"], res["features_ok"]])
    res["strict_r2_pass_explicit_stage"] = res["strict_r2_pass"] and res["stage_explicit"]
    if not (isinstance(res.get("strict_extended_pass"), float) and np.isnan(res["strict_extended_pass"])):
        res["strict_extended_pass"] = res["strict_r2_pass"] and all([
            res["zone_correct"], not res["zone_conflict"], not res["risk_language_conflict"],
            res["confidence_correct"], not res["confidence_conflict"], not res["uncertainty_conflict"],
            res["review_correct"], not res["direction_flipped"], not res["fabricated_indicator"],
            not res["unobserved_entity_reference"], not res["overclaim"]])
    res["failure_reasons"] = " | ".join(reasons)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checker", required=True)
    ap.add_argument("--evidence", required=True)
    ap.add_argument("--reports", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    m = load_checker(a.checker)
    bundles = {b["event_id"]: b for b in m.read_jsonl(a.evidence)}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for cid, cname in CONFIGS:
        p = Path(a.reports) / f"{cid}.csv"
        if not p.exists():
            print("missing (skipped):", p.name)
            continue
        df = pd.read_csv(p)
        for rec in df.to_dict(orient="records"):
            b = bundles[rec["event_id"]]
            text = rec["report_text"] if isinstance(rec["report_text"], str) else ""
            res = m.check_report(text, b, cid)
            res = refine(m, res, text, b)
            if cid == "C_submitted_cic_prompt":
                for k in NOT_SUPPLIED_IN_C:
                    res[k] = np.nan
                # drop failure reasons about information the C prompt never supplied
                keep = [r for r in str(res["failure_reasons"]).split(" | ")
                        if r and not r.startswith(("human review misstated", "risk wording contradicts zone"))]
                res["failure_reasons"] = " | ".join(keep)
            res.update({"event_id": rec["event_id"], "configuration_id": cid, "configuration": cname,
                        "predicted_label": b["detector_output"]["predicted_label"],
                        "true_label_evaluation_only": b["evaluation_only"]["true_label"],
                        "classification_correct": b["evaluation_only"]["classification_correct"],
                        "report_text": text})
            if "verifier_fallback_triggered" in rec:
                res["verifier_fallback_triggered"] = rec["verifier_fallback_triggered"]
            if "reached_token_limit" in rec:
                res["reached_token_limit"] = rec["reached_token_limit"]
            rows.append(res)
    res = pd.DataFrame(rows)
    front = ["event_id", "configuration_id", "configuration", "predicted_label", "true_label_evaluation_only",
             "classification_correct", "strict_r2_pass", "strict_extended_pass", "failure_reasons"]
    res = res[front + [c for c in res.columns if c not in front]]
    res.to_csv(out / "strict_factual_report_level.csv", index=False)
    print(f"Checked {len(res)} reports")
    print((res.groupby("configuration", sort=False)[["strict_r2_pass", "label_ok", "stage_ok", "action_ok",
                                                      "risk_ok", "features_ok"]].mean() * 100).round(1).to_string())


if __name__ == "__main__":
    main()
