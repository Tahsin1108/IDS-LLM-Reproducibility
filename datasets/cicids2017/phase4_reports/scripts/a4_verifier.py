"""
A4 verifier/post-processor, ported unchanged from the UNSW-NB15 master
notebook (Part 47, `evidence_contract_renderer`) so that CIC-IDS2017 A4 is
produced exactly as UNSW-NB15 A4 was.

Behaviour (as in the submission): the raw A3 report is audited for
structure (six headings once, in order), five Evidence bullets, five SHAP
mentions, five direction mentions, and no token-limit truncation. The A4
text is then rendered deterministically from the evidence bundle for every
event; `verifier_fallback_triggered` records whether the raw A3 report
failed the gate.

Usage: python a4_verifier.py <llm_facing_bundles.jsonl> <A3_raw_reports.csv> <out.csv>
"""
import json
import re
import sys

import pandas as pd

REQUIRED_HEADINGS = ["Prediction Summary", "Evidence", "Risk and Policy",
                     "Recommended Action", "Human Review", "Limitations"]


def normalize_heading(line):
    n = str(line).strip()
    n = re.sub(r"^[#>*\-\s]+", "", n)
    n = re.sub(r"^\d+[\.\)]\s*", "", n)
    n = re.sub(r"^[*_`]+|[*_`:]+$", "", n)
    return n.strip()


def parse_sections(report_text):
    lines = str(report_text).splitlines()
    positions = [(i, normalize_heading(l)) for i, l in enumerate(lines) if normalize_heading(l) in REQUIRED_HEADINGS]
    sections, order = {}, []
    for k, (i, h) in enumerate(positions):
        order.append(h)
        end = positions[k + 1][0] if k + 1 < len(positions) else len(lines)
        content = "\n".join(lines[i + 1:end]).strip()
        sections[h] = (sections[h] + "\n" + content).strip() if h in sections else content
    return sections, order


def count_evidence_bullets(evidence_text):
    pat = re.compile(r"^\s*(?:[-*•]|\d+[\.\)])\s+")
    return sum(bool(pat.match(l)) for l in str(evidence_text).splitlines())


def audit_raw_a3(report_text, reached_limit):
    sections, order = parse_sections(report_text)
    counts = {h: order.count(h) for h in REQUIRED_HEADINGS}
    once = all(counts[h] == 1 for h in REQUIRED_HEADINGS)
    in_order = order == REQUIRED_HEADINGS
    ev = sections.get("Evidence", "")
    bullets = count_evidence_bullets(ev)
    shap = len(re.findall(r"\bSHAP\b", ev, flags=re.IGNORECASE))
    dirs = len(re.findall(r"\b(?:supports?|opposes?)\b", ev, flags=re.IGNORECASE))
    first = next((l.strip() for l in str(report_text).splitlines() if l.strip()), "")
    return {"raw_headings_exactly_once": bool(once), "raw_heading_order_correct": bool(in_order),
            "raw_structural_pass": bool(once and in_order), "raw_evidence_bullet_count": int(bullets),
            "raw_five_evidence_bullets": bool(bullets == 5), "raw_shap_mentions": int(shap),
            "raw_all_five_shap_mentions": bool(shap >= 5), "raw_direction_mentions": int(dirs),
            "raw_all_five_directions": bool(dirs >= 5),
            "raw_additional_title_present": bool(normalize_heading(first) not in REQUIRED_HEADINGS),
            "raw_reached_token_limit": bool(reached_limit),
            "raw_missing_headings": "|".join(h for h in REQUIRED_HEADINGS if counts[h] == 0)}


def format_number(value, decimals):
    try:
        return f"{float(value):.{decimals}f}"
    except (TypeError, ValueError):
        return str(value)


def format_observed_value(value):
    if value is None:
        return "null"
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, float):
        return format(value, ".10g")
    return str(value)


def get_human_review_text(bundle):
    hr = bundle.get("human_review", {})
    reason = hr.get("reason")
    if reason is not None and str(reason).strip():
        return str(reason).strip()
    if bool(hr.get("required", hr.get("review_required", False))):
        return "Human review is required according to the supplied review policy."
    return "No mandatory confidence-based referral is required."


def build_a4_report(bundle):
    d, o = bundle["detector_output"], bundle["operational_decision"]
    feats = bundle["local_explanation"]["features"]
    assert len(feats) == 5
    sections = {
        "Prediction Summary": (f"The detector predicted {d['predicted_label']} with confidence "
                               f"{format_number(d['prediction_confidence'], 4)} and uncertainty "
                               f"{format_number(d['uncertainty_score'], 4)}."),
        "Evidence": "\n".join(
            f"{r}. {f['transformed_feature_name']}: observed value={format_observed_value(f['observed_value'])}; "
            f"SHAP value={format_number(f['shap_value'], 6)}; direction={f['direction']}."
            for r, f in enumerate(feats, start=1)),
        "Risk and Policy": (f"The predicted operational stage is {o['predicted_stage']}. The confidence-weighted "
                            f"risk score is {format_number(o['risk_score'], 4)}, corresponding to the "
                            f"{o['policy_zone']} policy zone."),
        "Recommended Action": str(o["recommended_action"]).strip(),
        "Human Review": get_human_review_text(bundle),
        "Limitations": ("This report is limited to the detector prediction, policy mapping, and five supplied local "
                        "SHAP contributions. It does not establish ground truth or independently confirm an incident."),
    }
    return "\n\n".join(f"{h}\n{sections[h]}" for h in REQUIRED_HEADINGS)


def run(bundles_path, a3_path, out_path):
    bundles = {json.loads(l)["event_id"]: json.loads(l) for l in open(bundles_path, encoding="utf-8") if l.strip()}
    a3 = pd.read_csv(a3_path, low_memory=False)
    rows = []
    for r in a3.itertuples():
        audit = audit_raw_a3(r.report_text if isinstance(r.report_text, str) else "", r.reached_token_limit)
        fallback = not (audit["raw_structural_pass"] and audit["raw_five_evidence_bullets"]
                        and audit["raw_all_five_shap_mentions"] and audit["raw_all_five_directions"]
                        and not audit["raw_reached_token_limit"])
        text = build_a4_report(bundles[r.event_id])
        rows.append({"event_id": r.event_id, "configuration_id": "A4_verified_full",
                     "source_configuration_id": "A3_constrained_full", "raw_a3_report_text": r.report_text,
                     "report_text": text, "verifier_mode": "evidence_contract_renderer",
                     "verifier_fallback_triggered": bool(fallback), "report_words": len(text.split()), **audit})
    out = pd.DataFrame(rows)
    out.to_csv(out_path, index=False)
    return out


if __name__ == "__main__":
    o = run(*sys.argv[1:4])
    print(len(o), "A4 reports; fallback triggered:", int(o.verifier_fallback_triggered.sum()))
