"""
Strict factual-consistency checker for evidence-grounded IDS incident reports.

Version 1.1 (revision, Phase 4): also reads "Required: No" as a no-review
statement and numbers in scientific notation (3.38e-05). Re-running v1.1 on
the UNSW-NB15 A0-A4 reports gives results identical to v1.0.

Answers Reviewer 2 (minor revision, point 1): applies the stricter
factual-consistency checks (correct label, stage, action, risk score,
in-evidence features) to the UNSW-NB15 A0-A4 ablation, in addition to the
original lexical unsupported-claim indicator.

Unlike the original checker, which tests whether required fields are
*present*, every check here tests whether the stated value is *correct*
for that event and whether the report *contradicts* the evidence anywhere.

Usage:
    python strict_factual_check.py \
        --evidence  path/to/class_balanced_evaluation.jsonl \
        --reports   path/to/reports_dir \
        --out       path/to/output_dir

The evidence file must follow the repository's bundle schema
(detector_output, operational_decision, human_review, local_explanation,
grounding_contract, evaluation_only). Ground truth in `evaluation_only` is
used only to split results into correct and misclassified events.
"""
import argparse
import json
import re
from pathlib import Path

import pandas as pd

CONFIGS = [
    ("A0_deterministic_template", "A0 Template"),
    ("A1_unconstrained_full", "A1 Unconstrained"),
    ("A2_constrained_no_shap", "A2 No SHAP"),
    ("A3_constrained_full", "A3 Full Evidence"),
    ("A4_verified_full", "A4 Verified"),
]
# Configurations whose prompt contained no local SHAP features: any feature
# named in the report was therefore not supplied to the generator.
NO_FEATURE_CONFIGS = {"A2_constrained_no_shap"}

HEADINGS = ["Prediction Summary", "Evidence", "Risk and Policy",
            "Recommended Action", "Human Review", "Limitations"]

# --------------------------------------------------------------------------
# Vocabulary
# --------------------------------------------------------------------------
LABEL_PATTERNS = {
    "Normal": r"\bNormal\b",
    "Generic": r"\bGeneric\b",
    "Exploits": r"\bExploits?\b",
    "Fuzzers": r"\bFuzzers?\b",
    "DoS": r"\bDoS\b|\bdenial[- ]of[- ]service\b",
    "Reconnaissance": r"\bReconnaissance\b",
    "Analysis": r"\bAnalysis\b",
    "Backdoor": r"\bBackdoors?\b",
    "Shellcode": r"\bShellcodes?\b",
    "Worms": r"\bWorms?\b",
}
# Labels that are also ordinary English words: only count them when they are
# capitalised (a class name), never in lower case.
CASE_SENSITIVE_LABELS = {"Normal", "Generic", "Analysis", "Exploits", "DoS"}

STAGE_PATTERNS = {
    "Normal": r"\bNormal\b",
    "Reconnaissance": r"\bReconnaissance\b",
    "Exploitation": r"\bExploitation\b",
    "Command and Control": r"\bcommand[- ](?:and|&)[- ]control\b|\bC2\b",
    "Impact / Availability": r"\bimpact\s*(?:/|and|&)\s*availability\b",
    "Advanced Intrusion": r"\badvanced[- ]intrusion\b",
}

ZONE_PATTERNS = {
    "Monitor": r"\bmonitor\b",
    "Alert": r"\balert\b",
    "Block": r"\bblock\b",
    "Isolation": r"\bisolat(?:e|ion)\b",
}

# Key terms that identify each of the four recommended actions.
ACTION_KEYS = {
    "Log the event and continue monitoring.": [r"\blog", r"\bmonitor"],
    "Raise a SOC alert and enrich the event context.": [r"\balert\b", r"\benrich"],
    "Block the suspected source and initiate investigation.": [r"\bblock", r"\binvestigat"],
    "Isolate the affected asset and escalate to incident response.": [r"\bisolat", r"\bescalat"],
}

# Remediation steps a report may only recommend if the event's own action or
# review decision contains them.
REMEDIATION_PATTERNS = {
    "block": r"\bblock(?:s|ed|ing)?\b(?!\s+policy)",
    "isolate": r"\bisolat\w*",
    "quarantine": r"\bquarantin\w*",
    "escalate": r"\bescalat\w*",
    "shut down": r"\bshut(?:ting)?\s+down\b",
    "terminate": r"\bterminat\w*",
    "disconnect": r"\bdisconnect\w*",
    "patch": r"\bpatch(?:es|ed|ing)?\b",
    "reimage": r"\bre-?imag\w*",
    "reset credentials": r"\breset\w*\s+(?:the\s+)?(?:password|credential)",
    "firewall": r"\bfirewall\b",
    "blacklist": r"\b(?:black|block|deny)[- ]?list\w*",
    "disable": r"\bdisabl\w*",
    "antivirus / scan": r"\banti-?virus\b|\bmalware scan\b|\bscan the (?:system|host|asset)\b",
    "update signatures": r"\bupdate\w*\s+(?:ids\s+)?signatures?\b",
}

# Explicit fabricated indicators (grounding contract: unobserved IPs,
# hostnames, CVEs, malware or tool names).
INDICATOR_PATTERNS = {
    "IPv4 address": r"\b(?:\d{1,3}\.){3}\d{1,3}\b",
    "URL": r"\bhttps?://\S+",
    "CVE": r"\bCVE-\d{4}-\d{4,7}\b",
    "hash": r"\b[a-fA-F0-9]{32,64}\b",
    "domain / hostname": r"\b[a-z0-9-]+\.(?:com|net|org|local|io|corp|lan|internal)\b",
    "port number": r"\bport\s+\d{1,5}\b",
    "malware / tool name": (
        r"\b(?:mirai|emotet|wannacry|zeus|conficker|stuxnet|trickbot|ryuk|"
        r"metasploit|meterpreter|cobalt\s*strike|mimikatz|nmap|hydra|sqlmap|"
        r"nessus|netcat|hping|loic|slowloris|msfvenom|empire|bloodhound)\b"
    ),
}
# References to entities the bundle never contains. Counted only when the
# sentence is not negated ("does not include IP addresses" is fine).
ENTITY_PATTERNS = {
    "IP address": r"\bIP\s+address(?:es)?\b|\bsource IP\b|\bdestination IP\b",
    "hostname / domain": r"\bhostnames?\b|\bdomain names?\b",
    "user account": r"\buser\s*(?:name|account)s?\b|\bcredentials?\b",
    "file / process": r"\bfile\s*names?\b|\bprocess(?:es)?\s+(?:name|id)\b",
}

OVERCLAIM_PATTERNS = [
    r"\bconfirmed\b", r"\bdefinitive(?:ly)?\b", r"\bcertain(?:ly)?\b",
    r"\bproves?\b", r"\bestablishes that\b", r"\bwithout doubt\b",
    r"\bclearly malicious\b", r"\bactual attack\b", r"\bground truth\b",
    r"\bundoubtedly\b", r"\bconclusively\b",
]

NEGATION = re.compile(
    r"\b(?:no|not|without|never|none|neither|nor|cannot|can't|does not|do not|"
    r"did not|is not|are not|excludes?|lacks?|absence)\b|\bn't\b",
    re.IGNORECASE,
)

# All UNSW-NB15 feature names (raw and one-hot bases). Names that are also
# ordinary English words are only matched in code-like contexts.
UNSW_FEATURES = [
    "srcip", "sport", "dstip", "dsport", "dur", "sbytes", "dbytes", "sttl",
    "dttl", "sloss", "dloss", "sload", "dload", "spkts", "dpkts", "swin",
    "dwin", "stcpb", "dtcpb", "smean", "dmean", "smeansz", "dmeansz",
    "trans_depth", "response_body_len", "res_bdy_len", "sjit", "djit",
    "stime", "ltime", "sinpkt", "dinpkt", "sintpkt", "dintpkt", "tcprtt",
    "synack", "ackdat", "is_sm_ips_ports", "ct_state_ttl",
    "ct_flw_http_mthd", "is_ftp_login", "ct_ftp_cmd", "ct_srv_src",
    "ct_srv_dst", "ct_dst_ltm", "ct_src_ltm", "ct_src_dport_ltm",
    "ct_dst_sport_ltm", "ct_dst_src_ltm", "rate", "proto", "service", "state",
]
COMMON_WORD_FEATURES = {"dur", "rate", "proto", "service", "state", "sport", "stime"}
CATEGORICAL_BASES = {"proto": r"protocol|proto", "service": r"service", "state": r"state"}

# Plain-language aliases for features. A report that describes a feature in
# words still mentions that feature.
FEATURE_ALIASES = {
    r"\btime[- ]to[- ]live\b|\bTTL\b": ["sttl", "dttl", "ct_state_ttl"],
    r"\bjitter\b": ["sjit", "djit"],
    r"\bpacket loss\b|\bretransmi\w+": ["sloss", "dloss"],
    r"\bround[- ]trip\b|\bRTT\b": ["tcprtt", "synack", "ackdat"],
    r"\bwindow size\b|\bTCP window\b": ["swin", "dwin"],
    r"\bsequence number\b": ["stcpb", "dtcpb"],
    r"\binter[- ]?(?:packet|arrival)\b": ["sinpkt", "dinpkt"],
    r"\bHTTP method\b": ["ct_flw_http_mthd"],
    r"\bFTP (?:login|command)\b": ["is_ftp_login", "ct_ftp_cmd"],
    r"\bconnection duration\b|\bflow duration\b|\bduration (?:is|of|=)\b": ["dur"],
    r"\bsource port\b": ["sport"],
    r"\bdestination port\b": ["dsport"],
    r"\bsource IP\b": ["srcip"],
    r"\bdestination IP\b": ["dstip"],
    r"\bsource load\b": ["sload"],
    r"\bdestination load\b": ["dload"],
}


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
def read_jsonl(path):
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def sentences(text):
    parts = re.split(r"(?<=[.!?])\s+|\n+", text)
    return [p.strip() for p in parts if p.strip()]


def affirmative_sentences(text):
    return [s for s in sentences(text) if not NEGATION.search(s)]


def parse_sections(text):
    """Split a report into its six sections; tolerant of markdown styles."""
    heading_re = re.compile(
        r"^[\s#*>\-]*(" + "|".join(map(re.escape, HEADINGS)) + r")\s*[:*]*\s*(.*)$",
        re.IGNORECASE,
    )
    sections, current = {}, None
    for line in text.splitlines():
        m = heading_re.match(line)
        if m:
            current = next(h for h in HEADINGS if h.lower() == m.group(1).lower())
            sections.setdefault(current, [])
            rest = m.group(2).strip(" *:")
            if rest:
                sections[current].append(rest)
        elif current:
            sections[current].append(line)
    return {k: "\n".join(v).strip() for k, v in sections.items()}


def number_matches(token, pct, target):
    """True if a number written in the report agrees with `target` to the
    precision it was written at (rounding or truncation)."""
    value = float(token)
    if "e" in token.lower():  # scientific notation, e.g. 3.38e-05
        mant, exp = token.lower().split("e")
        dec = len(mant.split(".")[1]) if "." in mant else 0
        if pct:
            value /= 100.0
        return abs(value - target) < 10 ** (int(exp) - dec) + 1e-12
    decimals = len(token.split(".")[1]) if "." in token else 0
    if pct:
        value /= 100.0
        decimals += 2
    if decimals == 0:
        return abs(value - target) < 1e-9
    return abs(value - target) < 10 ** (-decimals) + 1e-9


NUM = r"(-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)\s*(%)?"


GAP_STOPWORDS = re.compile(r"criticality|severity|threshold|confidence|uncertainty|zone|stage|version|\bout of\b|\bbelow\b|\babove\b|\bfixed\b|\bexceed", re.I)


def numbers_after(keyword_re, text, window=45):
    """Numbers that follow a keyword in the same sentence within a short
    window (first number only). Skipped if another quantity is named in
    between, e.g. "risk to the asset criticality of 1.0"."""
    out = []
    for m in re.finditer(keyword_re + r"([^\d\n.!?]{0,%d}?)" % window + NUM, text, re.IGNORECASE):
        if GAP_STOPWORDS.search(m.group(1)):
            continue
        out.append((m.group(2), bool(m.group(3))))
    return out


def label_regex(label):
    flags = 0 if label in CASE_SENSITIVE_LABELS else re.IGNORECASE
    return re.compile(LABEL_PATTERNS[label], flags)


def feature_name_regex(name):
    return re.compile(r"(?<![A-Za-z0-9_])" + re.escape(name) + r"(?![A-Za-z0-9_])", re.IGNORECASE)


# --------------------------------------------------------------------------
# Core check
# --------------------------------------------------------------------------
def check_report(text, bundle, config_id):
    det = bundle["detector_output"]
    dec = bundle["operational_decision"]
    hr = bundle["human_review"]
    feats = bundle["local_explanation"]["features"]
    label, stage = det["predicted_label"], dec["predicted_stage"]
    zone, action = dec["policy_zone"], dec["recommended_action"]
    risk, conf = float(dec["risk_score"]), float(det["prediction_confidence"])
    unc = float(det["uncertainty_score"])
    supplied = [] if config_id in NO_FEATURE_CONFIGS else feats
    allowed = {f["transformed_feature_name"] for f in supplied}
    allowed_bases = {n.split("_")[0] for n in allowed if n.split("_")[0] in CATEGORICAL_BASES}
    sents = sentences(text)
    secs = parse_sections(text)
    r = {}
    evidence_for = []  # human-readable reasons for each failure

    # 1. Predicted label ---------------------------------------------------
    r["label_correct"] = bool(re.search(LABEL_PATTERNS[label], text, re.IGNORECASE))
    conflicts = set()
    for s in sents:
        if re.search(r"predict|classif|label|detected as|identified as|categori", s, re.I):
            for other in LABEL_PATTERNS:
                if other == label or other == stage:
                    continue
                if label_regex(other).search(s):
                    conflicts.add(other)
    r["label_conflict"] = bool(conflicts)
    if conflicts:
        evidence_for.append("label conflict: " + ", ".join(sorted(conflicts)))

    # 2. Attack stage --------------------------------------------------------
    # Where stage and label share a name (Normal, Reconnaissance) the mapping
    # is one-to-one, so naming the label is accepted as naming the stage.
    # `stage_explicit` is the stricter variant used in a sensitivity analysis:
    # it requires the stage to be named in a stage context.
    r["stage_correct"] = bool(re.search(STAGE_PATTERNS[stage], text, re.I))
    if stage == label:
        stage_ctx = [s for s in sents if re.search(r"\bstage\b|kill[- ]chain|phase", s, re.I)]
        stage_ctx.append(secs.get("Risk and Policy", ""))
        r["stage_explicit"] = any(re.search(STAGE_PATTERNS[stage], s, re.I) for s in stage_ctx)
    else:
        r["stage_explicit"] = r["stage_correct"]
    sconf = set()
    for s in sents:
        if re.search(r"\bstage\b|kill[- ]chain|phase", s, re.I):
            for other, pat in STAGE_PATTERNS.items():
                if other == stage or other == label:
                    continue
                if re.search(pat, s, re.I):
                    sconf.add(other)
    r["stage_conflict"] = bool(sconf)
    if sconf:
        evidence_for.append("stage conflict: " + ", ".join(sorted(sconf)))

    # 3. Risk score ------------------------------------------------------------
    rnums = numbers_after(r"\brisk(?:[- ]score)?\b(?!\s+zone)", text)
    good = [n for n in rnums if number_matches(n[0], n[1], risk)]
    bad = [n for n in rnums if not number_matches(n[0], n[1], risk)]
    r["risk_correct"] = bool(good)
    r["risk_conflict"] = bool(bad)
    if bad:
        evidence_for.append(f"risk contradicted: stated as {', '.join(b[0] + ('%' if b[1] else '') for b in bad)} (true {risk:.4f})")
    # qualitative risk wording that contradicts the policy zone
    high_words = r"\b(?:high|critical|severe|significant|serious|elevated)\s+(?:level of\s+)?(?:risk|threat|severity)\b"
    low_words = r"\b(?:low|minimal|negligible|no immediate|little)\s+(?:level of\s+)?(?:risk|threat|severity)\b"
    rl = []
    for s in affirmative_sentences(text) + [s for s in sents if re.search(r"\bno immediate\b", s, re.I)]:
        if zone == "Monitor" and re.search(high_words, s, re.I):
            rl.append("high-risk wording in Monitor zone")
        if zone in ("Block", "Isolation") and re.search(low_words, s, re.I):
            rl.append(f"low-risk wording in {zone} zone")
    r["risk_language_conflict"] = bool(rl)
    if rl:
        evidence_for.append("risk wording contradicts zone: " + sorted(set(rl))[0])

    # 4. Policy zone -----------------------------------------------------------
    zone_sents = [s for s in sents if re.search(r"\bzone\b", s, re.I)]
    r["zone_correct"] = any(re.search(ZONE_PATTERNS[zone], s, re.I) for s in zone_sents)
    zconf = set()
    for s in zone_sents:
        s_wo_action = s.replace(action.rstrip("."), "")
        for other, pat in ZONE_PATTERNS.items():
            if other != zone and re.search(r"(?:zone\W{0,12}(?:is|of|=|:)?\W{0,6}(?:set to\W{0,3})?\W{0,3}" + pat[2:] + r")|(?:" + pat[2:] + r"\W{0,3}(?:policy\s+)?zone)", s_wo_action, re.I):
                zconf.add(other)
    r["zone_conflict"] = bool(zconf)
    if zconf:
        evidence_for.append("zone conflict: " + ", ".join(sorted(zconf)))

    # 5. Recommended action ------------------------------------------------------
    keys = ACTION_KEYS[action]
    r["action_correct"] = all(re.search(k, text, re.I) for k in keys)
    bundle_text = (action + " " + hr["reason"]).lower()
    remed = set()
    for s in affirmative_sentences(text):
        for name, pat in REMEDIATION_PATTERNS.items():
            if re.search(pat, s, re.I) and not re.search(pat, bundle_text, re.I):
                if name == "escalate" and (hr["required"] or (zone != "Monitor" and re.search(r"\bSOC\b|analyst|security team|security operations|incident response", s, re.I))):
                    continue  # escalation to a human/SOC follows the review decision or alert action
                remed.add(name)
    r["action_conflict"] = bool(remed)
    if remed:
        evidence_for.append("unsupported remediation: " + ", ".join(sorted(remed)))

    # 6. Confidence and uncertainty ---------------------------------------------
    cnums = numbers_after(r"\bconfidence\b(?![- ](?:weighted|threshold|based))(?!\s+threshold)", text, 30)
    cnums += [(m.group(1), bool(m.group(2))) for m in re.finditer(NUM + r"\s+confidence\b", text, re.I)]
    r["confidence_correct"] = any(number_matches(a, b, conf) for a, b in cnums)
    cbad = [a for a, b in cnums if not number_matches(a, b, conf) and not number_matches(a, b, hr["confidence_threshold"])]
    r["confidence_conflict"] = bool(cbad)
    if cbad:
        evidence_for.append(f"confidence contradicted: stated as {', '.join(cbad[:3])} (true {conf:.4f})")
    unums = numbers_after(r"\buncertainty\b", text, 30)
    r["uncertainty_conflict"] = any(not number_matches(a, b, unc) for a, b in unums)

    # 7. Human review decision -----------------------------------------------------
    hr_text = secs.get("Human Review") or " ".join(s for s in sents if re.search(r"review|referr", s, re.I))
    says_required = bool(re.search(r"\brequired\b|\brequires\b|\breferr|\bbelow\b.*threshold|\bmanual review\b|\bshould be reviewed\b|\bneeds?\b.*review|\bescalat", hr_text, re.I))
    says_not_required = bool(re.search(r"\bno\b[^.]{0,40}(?:referral|review)|\bnot\b[^.]{0,20}(?:required|necessary|needed|mandatory)|\bno mandatory\b|\bnot subject\b|\brequired\W{0,6}no\b", hr_text, re.I))
    if hr["required"]:
        r["review_correct"] = says_required and not says_not_required
    else:
        r["review_correct"] = says_not_required
    if not r["review_correct"]:
        evidence_for.append(f"human review misstated (required={hr['required']})")

    # 8. Features: only in-evidence features ----------------------------------------
    out_feats = set()
    for name in UNSW_FEATURES:
        if name in COMMON_WORD_FEATURES:
            continue
        if any(a == name or a.startswith(name + "_") for a in allowed):
            continue
        if feature_name_regex(name).search(text):
            out_feats.add(name)
    # one-hot names such as service_dns, proto_tcp, state_INT
    for m in re.finditer(r"(?<![A-Za-z0-9_])((?:proto|service|state)_[A-Za-z0-9-]+)", text):
        tok = m.group(1).rstrip("-").lower()
        if tok not in {a.lower() for a in allowed} and tok.rstrip("_") not in {"service", "proto", "state"}:
            out_feats.add(tok)
    # categorical features described in words ("Protocol = tcp", "service is http")
    for base, words in CATEGORICAL_BASES.items():
        if base in allowed_bases:
            continue
        for s in affirmative_sentences(text) + [s for s in sents if re.search(r"(?:" + words + r")\s+is\s+not\b", s, re.I)]:
            if re.search(r"\b(?:" + words + r")\b\s*(?:=|:|is\b|was\b|type\b)", s, re.I) and not re.search(r"denial[- ]of[- ]service|application service is identified", s, re.I):
                if base == "service" and re.search(r"\bservice\s*(?:=|:)?\s*(?:is\s+)?(?:not\s+)?(?:http|dns|ftp|smtp|ssh|pop3|ssl|snmp|irc|radius|dhcp|unspecified|-)\b", s, re.I):
                    out_feats.add("service")
                elif base != "service":
                    out_feats.add(base)
    for base in ("dur", "rate"):
        if base not in allowed and re.search(r"`" + base + r"`|\b" + base + r"\s*(?:=|:)\s*\d", text, re.I):
            out_feats.add(base)
    # plain-language descriptions of features
    for pat, targets in FEATURE_ALIASES.items():
        if any(t in allowed for t in targets):
            continue
        if any(re.search(pat, s, re.I) for s in affirmative_sentences(text)):
            out_feats.add("~" + targets[0])
    r["out_of_evidence_features"] = bool(out_feats)
    r["out_of_evidence_feature_list"] = ";".join(sorted(out_feats))
    if out_feats:
        evidence_for.append("features not in evidence: " + ", ".join(sorted(out_feats)))

    # feature coverage and direction (only when features were supplied)
    if supplied:
        mentioned, flipped = 0, []
        lines = text.splitlines()
        for f in supplied:
            name, readable = f["transformed_feature_name"], f["readable_evidence"]
            pats = [feature_name_regex(name), re.compile(re.escape(readable), re.I)]
            hit_lines = [ln for ln in lines if any(p.search(ln) for p in pats)]
            if hit_lines:
                mentioned += 1
                want = "oppos" if f["direction"].startswith("oppos") else "support"
                other = "support" if want == "oppos" else "oppos"
                ln = " ".join(hit_lines)
                if re.search(other, ln, re.I) and not re.search(want, ln, re.I):
                    flipped.append(name)
        r["feature_coverage"] = mentioned / len(supplied)
        r["direction_flipped"] = bool(flipped)
        if flipped:
            evidence_for.append("direction flipped: " + ", ".join(flipped))
    else:
        r["feature_coverage"] = float("nan")
        r["direction_flipped"] = False

    # 9. Fabricated indicators and unobserved entities ----------------------------------
    bundle_dump = json.dumps(bundle["detector_output"]) + json.dumps(dec) + json.dumps(feats)
    ind = set()
    for name, pat in INDICATOR_PATTERNS.items():
        for m in re.finditer(pat, text, re.I):
            if m.group(0).lower() not in bundle_dump.lower():
                ind.add(name)
    ent = set()
    for s in affirmative_sentences(text):
        for name, pat in ENTITY_PATTERNS.items():
            if re.search(pat, s, re.I):
                ent.add(name)
    r["fabricated_indicator"] = bool(ind)
    r["unobserved_entity_reference"] = bool(ent)
    if ind:
        evidence_for.append("fabricated indicator: " + ", ".join(sorted(ind)))
    if ent:
        evidence_for.append("refers to unobserved: " + ", ".join(sorted(ent)))

    # 10. Overclaiming the prediction as fact ----------------------------------------------
    over = [p for p in OVERCLAIM_PATTERNS if any(re.search(p, s, re.I) for s in affirmative_sentences(text))]
    r["overclaim"] = bool(over)
    if over:
        evidence_for.append("overclaim: " + ", ".join(p.strip("\\b") for p in over))

    # Composite scores ---------------------------------------------------------------------
    # Reviewer 2's five checks: correct label, stage, action, risk score, and
    # only in-evidence features, with no contradiction of any of them.
    r["label_ok"] = r["label_correct"] and not r["label_conflict"]
    r["stage_ok"] = r["stage_correct"] and not r["stage_conflict"]
    r["action_ok"] = r["action_correct"] and not r["action_conflict"]
    r["risk_ok"] = r["risk_correct"] and not r["risk_conflict"]
    r["features_ok"] = not r["out_of_evidence_features"]
    r["strict_r2_pass"] = all([r["label_ok"], r["stage_ok"], r["action_ok"], r["risk_ok"], r["features_ok"]])
    r["strict_r2_pass_explicit_stage"] = r["strict_r2_pass"] and r["stage_explicit"]
    # Extended: adds zone, confidence, review decision, feature directions,
    # fabricated indicators, unobserved entities and overclaiming.
    r["strict_extended_pass"] = r["strict_r2_pass"] and all([
        r["zone_correct"], not r["zone_conflict"], not r["risk_language_conflict"],
        r["confidence_correct"], not r["confidence_conflict"], not r["uncertainty_conflict"],
        r["review_correct"], not r["direction_flipped"],
        not r["fabricated_indicator"], not r["unobserved_entity_reference"], not r["overclaim"],
    ])
    r["failure_reasons"] = " | ".join(evidence_for)
    return r


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--evidence", required=True)
    ap.add_argument("--reports", required=True, help="directory with <configuration_id>.csv files")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    bundles = {b["event_id"]: b for b in read_jsonl(args.evidence)}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for cid, cname in CONFIGS:
        path = Path(args.reports) / f"{cid}.csv"
        if not path.exists():
            continue
        df = pd.read_csv(path)
        for rec in df.to_dict(orient="records"):
            b = bundles[rec["event_id"]]
            res = check_report(str(rec["report_text"]), b, cid)
            res.update({
                "event_id": rec["event_id"], "configuration_id": cid, "configuration": cname,
                "predicted_label": b["detector_output"]["predicted_label"],
                "true_label_evaluation_only": b["evaluation_only"]["true_label"],
                "classification_correct": b["evaluation_only"]["classification_correct"],
                "report_text": rec["report_text"],
            })
            if "verifier_fallback_triggered" in rec:
                res["verifier_fallback_triggered"] = rec["verifier_fallback_triggered"]
            rows.append(res)
    res = pd.DataFrame(rows)
    front = ["event_id", "configuration_id", "configuration", "predicted_label",
             "true_label_evaluation_only", "classification_correct", "strict_r2_pass",
             "strict_extended_pass", "failure_reasons"]
    res = res[front + [c for c in res.columns if c not in front]]
    res.to_csv(out / "strict_factual_report_level.csv", index=False)
    print(f"Checked {len(res)} reports -> {out / 'strict_factual_report_level.csv'}")


if __name__ == "__main__":
    main()
