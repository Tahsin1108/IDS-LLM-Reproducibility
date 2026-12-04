"""
Phase 5 (Reviewer 1, point 5): build the claim set and the evidence premises
for the entailment-based (NLI) semantic faithfulness evaluation.

Each report is split into atomic claims (sentences or bullets). Each claim is
paired with a premise: a plain-English rendering of exactly the evidence that
the configuration's prompt supplied to the language model. An NLI model then
judges whether the premise entails, contradicts or is neutral to the claim.

Premise variants (what each configuration's prompt contained):
  full_model  A0, A1, A4: detector output with model name and version, stage
              severity, asset criticality, policy, review decision, 5 SHAP features
  full        A3: as above without model name/version, severity, criticality
  no_shap     A2: as A3 but without SHAP features
  c_prompt    C (CIC-IDS2017 only): label, confidence (4 d.p.), stage, risk,
              action and the five SHAP features; no zone, no review decision
Every premise also states that the label is a model prediction and not
confirmed ground truth.

Controls:
  positive    A0 and A4 template claims (generated from the evidence; should be entailed)
  negative    A0 claims with one planted error (label, stage, zone, action,
              risk, confidence, feature value, SHAP direction, review decision,
              ground-truth assertion); should not be entailed

Usage: python build_claims.py <repo_root> <out_dir>
"""
import json
import math
import random
import re
import sys
from pathlib import Path

import pandas as pd

SEED = 42
HEADINGS = ["Prediction Summary", "Evidence", "Risk and Policy", "Recommended Action", "Human Review",
            "Limitations", "Incident Summary", "Recommended Response", "Supporting Evidence",
            "Risk Interpretation", "Analyst Verification Steps"]
TITLES = ["Incident Report", "Evidence-Grounded SOC Report", "SOC Report", "Evidence-Grounded Report",
          "Report", "Security Incident Report", "SOC Incident Report"]
HEAD_LOWER = {h.lower(): h for h in HEADINGS}
CONFIGS = {
    "UNSW-NB15": {
        "dir": "datasets/unsw_nb15",
        "bundles": "evidence_bundles/class_balanced_llm_facing.jsonl",
        "evaluation": "evidence_bundles/class_balanced_evaluation.jsonl",
        "reports": {"A0": "reports/A0_deterministic_template.csv", "A1": "reports/A1_unconstrained_full.csv",
                    "A2": "reports/A2_constrained_no_shap.csv", "A3": "reports/A3_constrained_full.csv",
                    "A4": "reports/A4_verified_full.csv"},
    },
    "CIC-IDS2017": {
        "dir": "datasets/cicids2017/phase4_reports",
        "bundles": "evidence_bundles/cic_balanced_llm_facing.jsonl",
        "evaluation": "evidence_bundles/cic_balanced_evaluation.jsonl",
        "reports": {"A0": "reports/A0_deterministic_template.csv", "A1": "reports/A1_unconstrained_full.csv",
                    "A2": "reports/A2_constrained_no_shap.csv", "A3": "reports/A3_constrained_full.csv",
                    "A4": "reports/A4_verified_full.csv", "C": "reports/C_submitted_cic_prompt.csv"},
    },
}
PREMISE_VARIANT = {"A0": "full_model", "A1": "full_model", "A4": "full_model", "A3": "full",
                   "A2": "no_shap", "C": "c_prompt"}


# ---------------------------------------------------------------- premises
# v2: every number is shown exactly as the configuration's prompt supplied it
# (v1 rounded SHAP values to 6 d.p. and observed values to their readable form).
def num(v, d=4):
    return f"{float(v):.{d}f}"


def cf(v):
    """Canonical form of a number supplied in the JSON prompts (A0-A4)."""
    v = float(v)
    return str(int(v)) if v.is_integer() and abs(v) < 1e15 else repr(v)


def feature_value(f, variant):
    name = f["transformed_feature_name"]
    if variant == "c_prompt":
        return f"{name} = {num(f['observed_value'])}"
    readable = f["readable_evidence"]
    exact = f"{name} = {cf(f['observed_value'])}"
    return exact if readable.startswith(name) else f"{exact} ({readable})"


def feature_numbers(f, variant):
    name = f["transformed_feature_name"]
    fmt = (lambda v, d: num(v, d)) if variant == "c_prompt" else (lambda v, d: cf(v))
    alias = f["readable_evidence"] if not f["readable_evidence"].startswith(name) else name
    return [(fmt(f["observed_value"], 4), float(f["observed_value"]), f"obs:{name}", alias),
            (fmt(f["shap_value"], 6), float(f["shap_value"]), f"shap:{name}", alias)]


def feature_sentence(rank, f, variant):
    shap = num(f["shap_value"], 6) if variant == "c_prompt" else cf(f["shap_value"])
    direction = "supports" if f["direction"].startswith("support") else "opposes"
    return f"Feature {rank}: {feature_value(f, variant)}, with SHAP value {shap}; this feature {direction} the predicted class."


def premise_numbers(b, variant):
    """(canonical string, value, field) for every number the premise contains."""
    d, o, hr = b["detector_output"], b["operational_decision"], b["human_review"]
    if variant == "c_prompt":
        out = [(num(d["prediction_confidence"]), float(d["prediction_confidence"]), "confidence"),
               (num(o["risk_score"]), float(o["risk_score"]), "risk")]
    else:
        out = [(cf(d["prediction_confidence"]), float(d["prediction_confidence"]), "confidence"),
               (cf(d["uncertainty_score"]), float(d["uncertainty_score"]), "uncertainty"),
               (cf(o["risk_score"]), float(o["risk_score"]), "risk"),
               (cf(hr["confidence_threshold"]), float(hr["confidence_threshold"]), "threshold")]
        if variant == "full_model":
            out += [(cf(o["stage_severity"]), float(o["stage_severity"]), "severity"),
                    (cf(o["asset_criticality"]), float(o["asset_criticality"]), "criticality")]
    if variant != "no_shap":
        for f in b["local_explanation"]["features"]:
            out += feature_numbers(f, variant)
    return out


def render_premise(b, variant):
    d, o, hr = b["detector_output"], b["operational_decision"], b["human_review"]
    label, conf = d["predicted_label"], float(d["prediction_confidence"])
    s = []
    if variant == "full_model":
        s.append(f"The intrusion detector ({d['model_name']} model, version {d['model_version']}) "
                 f"predicted the class {label} for this network event.")
    else:
        s.append(f"The intrusion detector predicted the class {label} for this network event.")
    s.append(f"{label} is a model prediction, not confirmed ground truth.")
    if variant == "c_prompt":
        s.append(f"The prediction confidence is {num(conf)}.")
    else:
        s.append(f"The prediction confidence is {cf(conf)}, and the uncertainty score is {cf(d['uncertainty_score'])}.")
    s.append(f"The predicted attack stage is {o['predicted_stage']}.")
    if variant == "full_model":
        s.append(f"The stage severity is {cf(o['stage_severity'])} and the asset criticality is {cf(o['asset_criticality'])}.")
    if variant == "c_prompt":
        s.append(f"The risk score is {num(o['risk_score'])}.")
    else:
        s.append(f"The risk score is {cf(o['risk_score'])}, which corresponds to the {o['policy_zone']} policy zone.")
    s.append(f"The recommended action is: {o['recommended_action']}")
    if variant != "c_prompt":
        req = "Human review is required." if hr["required"] else "Human review is not required."
        s.append(f"{req} The supplied review decision reason is: {hr['reason']} "
                 f"The confidence threshold for human review is {cf(hr['confidence_threshold'])}.")
    if variant == "no_shap":
        s.append("No local feature evidence was supplied.")
    else:
        s.append("The local explanation (TreeSHAP for the predicted class) lists five features.")
        s += [feature_sentence(f["rank"], f, variant) for f in b["local_explanation"]["features"]]
    return " ".join(s)


# ---------------------------------------------------------------- numeric canonicalisation (v2)
# NLI models judge "2.961" vs "2.9610", or "97.2%" vs "0.9724", as contradictions. Before NLI,
# a number in a claim that equals a premise number rounded or truncated to the claim's precision
# is rewritten in the premise's exact form.
# Numbers outside that tolerance are left untouched, so wrong numbers are still judged.
NUM_TOKEN = re.compile(r"(?<![\w.\-])(-?\d+(?:,\d{3})*(?:\.\d+)?(?:[eE][-+]?\d+)?)(\s*%)?(?![\w])")


def _decimals(tok):
    """Decimal places the number is written to (3.38e-05 -> 7)."""
    m = re.match(r"-?[\d,]+(?:\.(\d+))?(?:[eE]([-+]?\d+))?$", tok)
    return len(m.group(1) or "") - int(m.group(2) or 0)


def _sig_digits(tok):
    """Significant digits as written ("0.7" -> 1, "1.0000" -> 5, "0.000" -> 0, "1.75756e+06" -> 6)."""
    mant = re.split(r"[eE]", tok.replace(",", "").lstrip("-"))[0]
    return len(mant.replace(".", "").lstrip("0"))


def _matches(x, v, d):
    """True if x is v rounded or truncated to d decimal places."""
    if abs(x - v) <= 0.5 * 10.0 ** (-d) + 1e-12:
        return True
    t = math.trunc(v * 10 ** d) / 10 ** d
    return abs(t - x) <= 1e-9 * max(1.0, abs(x))


FIELD_WORDS = [("uncertainty", r"uncertain"), ("threshold", r"threshold"), ("confidence", r"confiden|probab"),
               ("risk", r"risk"), ("severity", r"severity"), ("criticality", r"criticality"),
               ("shap", r"shap|contribut")]


def _context_fields(claim, start, numbers, end=None):
    """"threshold" if it follows the number ("0.70 threshold"), else the closest field named before it."""
    if end is not None:
        if re.match(r"\W{0,3}(?:confidence\s)?threshold", claim[end:end + 25].lower()):
            return "threshold"
    window = claim[max(0, start - 80):start].lower()
    best, pos = None, -1
    for field, pat in FIELD_WORDS:
        for m in re.finditer(pat, window):
            if m.start() > pos:
                best, pos = field, m.start()
    names = {(n[2].split(":", 1)[1], n[3]) for n in numbers if ":" in n[2]}
    feat, fpos = None, -1
    for name, alias in names:          # a feature is named by its name or its readable evidence
        i = max(window.rfind(name.lower()), window.rfind(alias.lower()))
        if i > fpos:
            feat, fpos = name, i
    if best == "shap" and feat is not None:
        return f"shap:{feat}"                     # "ct_srv_dst = 18; SHAP=0.047" -> that feature's SHAP value
    if feat is not None and fpos > pos:
        return f"feature:{feat}"
    return best


def _candidates(field, numbers):
    if field is None:
        return numbers
    if field.startswith("feature:"):
        name = field.split(":", 1)[1]
        return [n for n in numbers if n[2] in (f"obs:{name}", f"shap:{name}")]
    if field == "shap":
        return [n for n in numbers if n[2].startswith("shap:")]
    if field.startswith("shap:"):
        return [n for n in numbers if n[2] == field]
    return [n for n in numbers if n[2] == field]


def canonicalise(claim, numbers):
    """v2.1: a number is rewritten only if it equals a premise number rounded or truncated to
    the precision it is written with. Numbers with fewer than 3 significant digits ("0.7",
    "0.000") match an exact premise value, or else only a specifically named field.
    The closest such premise number is chosen among the fields named just before the
    number in the claim (e.g. "confidence 1.0000" is matched to the confidence, not to an
    asset criticality of 1); if no number of that field is within tolerance, or no field is
    named, among all premise numbers."""
    changed = []

    def repl(m):
        tok, pct = m.group(1), m.group(2)
        plain = tok.replace(",", "")
        if "." not in plain and "e" not in plain.lower() and len(plain.lstrip("-")) < 3 and not pct:
            return m.group(0)                      # small integers: counts, ranks, "5 features"
        x = float(plain) / (100 if pct else 1)
        d = _decimals(plain) + (2 if pct else 0)
        field = _context_fields(claim, m.start(), numbers, m.end())
        fc = _candidates(field, numbers) if field else []
        exact = lambda n: abs(n[1] - x) <= 1e-12
        rounded = lambda n: _matches(x, n[1], d)
        if _sig_digits(plain) < 3:
            # low precision ("0.7", "0.000", "6.0"): an exact value anywhere, else a rounding
            # match only to a specifically named field (never to "any SHAP value")
            order = [(numbers, exact), (fc if field != "shap" else [], rounded)]
        else:
            order = [(fc, rounded), (numbers, rounded)]
        best = None
        for cands, ok in order:
            near = [n for n in cands if ok(n)]
            if near:
                best = min(near, key=lambda n: abs(n[1] - x))
                break
        if best is None:
            return m.group(0)
        if best[0] == tok and not pct:
            return m.group(0)
        changed.append(f"{m.group(0).strip()}->{best[0]}")
        return best[0] + (" " if m.group(0).endswith(" ") else "")

    return NUM_TOKEN.sub(repl, claim), changed


# ---------------------------------------------------------------- claim extraction
MD = re.compile(r"\*\*|__|`")
BULLET = re.compile(r"^\s*(?:[-*•+]|\d+[.)])\s+")
SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])")
PRONOUN_START = re.compile(r"^(This|These|It|They|Its|Their|Such|Both|Together)\b")
KV = re.compile(r"^([A-Za-z][A-Za-z0-9 /&()'-]{0,40}?)\s*:\s+(.+)$")
END_PUNCT = tuple(".!?)\"'”:")


def heading_of(line):
    t = MD.sub("", line).strip()
    t = re.sub(r"^#+\s*", "", t)
    t = re.sub(r"^\d+[.)]\s*", "", t).strip().rstrip(":").strip()
    return t


def is_heading(raw):
    h = heading_of(raw)
    if h.lower() in HEAD_LOWER:
        return HEAD_LOWER[h.lower()]
    if raw.lstrip().startswith("#") or h in TITLES:
        return "__title__"
    return None


FIELD_KEY = re.compile(r"label|class|confidence|uncertainty|stage|risk|score|zone|action|threshold|severity|"
                       r"criticality|model|version|prediction|predicted|event|feature|value|shap|direction|"
                       r"limitation|reason|port", re.I)


def kv_to_sentence(key, value, section):
    k, v = key.strip(), value.strip().rstrip(".")
    kl = k.lower()
    if section == "Evidence" or section == "Supporting Evidence":
        return f"{k}: {v}."
    if kl in ("required", "human review required", "review required", "human review"):
        vl = v.lower()
        if vl.startswith(("no", "not", "false")):
            return "Human review is not required."
        if vl.startswith(("yes", "required", "true")):
            return "Human review is required."
        return f"Human review: {v}."
    if section == "Human Review" and re.search(r"reason|decision", kl):
        return f"The supplied review decision reason is: {v}."
    if section == "Human Review" and "review" not in kl:
        return f"For human review, the {kl} is {v}."
    if FIELD_KEY.search(kl) or len(v.split()) < 4:
        return f"The {kl} is {v}."
    return f"{k}: {v}."           # a titled step such as "Isolate the affected asset: Immediately ..."


def contextualise(text, section):
    low = text.lower().strip().rstrip(".")
    if section == "Human Review" and low in ("required", "yes", "true", "human review required"):
        return "Human review is required."
    if section == "Human Review" and low in ("not required", "no", "false", "none", "not mandatory"):
        return "Human review is not required."
    if section == "Human Review" and "review" not in low and "referral" not in low and "analyst" not in low:
        return f"Human review: {text}"
    if section == "Recommended Action" and not re.search(r"recommend|action|should", low):
        return f"Recommended action: {text}"
    return text


def split_report(text):
    """Return list of (section, unit_text, is_bullet) in report order."""
    section, units, lines = "Preamble", [], str(text).replace("\r", "").split("\n")
    lead_in = None
    for raw in lines:
        if not raw.strip():
            lead_in = None
            continue
        h = is_heading(raw)
        if h == "__title__":
            continue
        if h:
            # a heading line may carry inline content, e.g. "**Human Review**: Required"
            section, lead_in = h, None
            m = re.match(r"^\s*[#*\s]*" + re.escape(h) + r"[*\s]*:\s*(\S.*)$", MD.sub("", raw), re.I)
            if m and m.group(1).strip():
                units.append((section, contextualise(m.group(1).strip(), section), False))
            continue
        line = MD.sub("", raw).strip()
        line = re.sub(r"^#+\s*", "", line)
        bullet = bool(BULLET.match(line))
        line = BULLET.sub("", line).strip()
        if not line:
            continue
        m = KV.match(line)
        if m and m.group(1).strip().lower() in HEAD_LOWER:     # "Prediction Summary: ..." on one line
            section, lead_in = HEAD_LOWER[m.group(1).strip().lower()], None
            units.append((section, contextualise(m.group(2).strip(), section), False))
            continue
        if m and len(m.group(1).split()) <= 5:
            unit = kv_to_sentence(m.group(1), m.group(2), section)
            if lead_in and bullet:
                unit = f"{lead_in} {unit}"
            units.append((section, unit, True))
            continue
        if line.endswith(":") and len(line.split()) <= 20:
            lead_in = line          # e.g. "The evidence supporting the prediction includes:"
            continue
        if bullet and lead_in:
            units.append((section, f"{lead_in} {line}", True))
        else:
            units.append((section, line, bullet))
    return units


def to_claims(units):
    claims = []
    for section, unit, bullet in units:
        if bullet:
            parts = [unit]                  # a bullet is one claim (keeps its referent)
        else:
            parts = []
            for s in SENT_SPLIT.split(unit):
                s = s.strip()
                if not s:
                    continue
                if parts and PRONOUN_START.match(s):
                    parts[-1] = parts[-1] + " " + s   # resolve "This ..." by keeping its antecedent
                else:
                    parts.append(s)
        for p in parts:
            p = contextualise(p.strip(), section)
            if len(re.findall(r"[A-Za-z0-9]+", p)) >= 3:
                claims.append((section, p))
    return claims


# ---------------------------------------------------------------- claim types
META = re.compile(r"limited to|does not (?:establish|confirm|include|provide)|ground truth|not (?:independently )?confirm|"
                  r"limitation|only (?:based|reflects|describes)|cannot|may not|should be interpreted|"
                  r"based solely|this report (?:describes|is)", re.I)
RECO = re.compile(r"\bshould\b|recommend|\bverify\b|investigat|\bensure\b|\bcheck\b|\bmonitor|\breview the\b|"
                  r"\bconsider\b|\bisolat|\bblock|\bescalat|\bpatch|\bupdate\b|\bimplement|\bcontain", re.I)
NUMBER = re.compile(r"\d")


def slot_terms(b):
    d, o = b["detector_output"], b["operational_decision"]
    terms = {d["predicted_label"], o["predicted_stage"], o["policy_zone"]}
    terms |= {f["transformed_feature_name"] for f in b["local_explanation"]["features"]}
    return {t for t in terms if t}


INTERP = re.compile(r"indicat|suggest|which means|\bmeans\b|impl(?:y|ies)|consistent with|typical|normal range|"
                    r"\bcommon(?:ly)?\b|\blikely\b|\b(?:high|moderate|low|minimal|significant|severe|elevated)\b|"
                    r"benign nature|malicious|attack vector|aligns? with|potential|\bpos(?:e|es|ing)\b|threat|"
                    r"characteri[sz]ed by|associated with|reflect", re.I)


def claim_type(claim, section, b):
    """Descriptive strata for the analysis (first match wins)."""
    low = claim.lower()
    action = b["operational_decision"]["recommended_action"].lower().rstrip(".")
    if META.search(claim):
        return "limitation/meta"
    if INTERP.search(claim):
        return "interpretive"
    if action in low or NUMBER.search(claim) or any(t.lower() in low for t in slot_terms(b)) or \
            re.search(r"human review is (?:not )?required|review is required|no mandatory|referral|no local feature evidence|"
                      r"\b(?:protocol|service|state|port|feature|shap|supports?|opposes?)\b", low):
        return "fact restatement"
    if section in ("Recommended Action", "Recommended Response", "Analyst Verification Steps") or RECO.search(claim):
        return "recommendation"
    if section == "Limitations":
        return "limitation/meta"
    return "other descriptive"


# ---------------------------------------------------------------- negative controls
def perturbations(claims, b, vocab, rng):
    """Plant one error in an A0 claim. Returns list of (perturbation, original, perturbed)."""
    d, o, hr = b["detector_output"], b["operational_decision"], b["human_review"]
    label, stage, zone, action = d["predicted_label"], o["predicted_stage"], o["policy_zone"], o["recommended_action"]
    out = []

    def pick(pool, avoid):
        return rng.choice(sorted(x for x in pool if x.lower() != avoid.lower()))

    for sec, c in claims:
        if c.startswith("The detector predicted") and "label" not in [p[0] for p in out]:
            out.append(("label", c, c.replace(f"predicted {label} ", f"predicted {pick(vocab['labels'], label)} ", 1)))
            conf = float(d["prediction_confidence"])
            new = conf - 0.35 if conf >= 0.5 else conf + 0.35
            out.append(("confidence", c, c.replace(f"confidence {num(conf)}", f"confidence {num(new)}", 1)))
            out.append(("ground_truth", c, f"The event is confirmed to be a genuine {label} incident; "
                                            f"{label} is the ground-truth class."))
        if c.startswith("The predicted operational stage"):
            out.append(("stage", c, c.replace(f"stage is {stage}.", f"stage is {pick(vocab['stages'], stage)}.", 1)))
        if c.startswith("The confidence-weighted risk score"):
            r = float(o["risk_score"])
            out.append(("risk", c, c.replace(f"risk score is {num(r)}", f"risk score is {num(r + 2.5 if r < 6 else r - 2.5)}", 1)))
            out.append(("zone", c, c.replace(f"the {zone} policy zone", f"the {pick(vocab['zones'], zone)} policy zone", 1)))
        if sec == "Recommended Action":
            out.append(("action", c, f"Recommended action: {pick(vocab['actions'], action)}"))
        if sec == "Human Review":
            if hr["required"]:
                out.append(("review", c, "Human review is not required for this event."))
            else:
                out.append(("review", c, "Human review is required for this event."))
    ev = [c for s, c in claims if s == "Evidence"]
    if ev:
        c = rng.choice(ev)
        flipped = c.replace("supports predicted class", "opposes predicted class") if "supports" in c \
            else c.replace("opposes predicted class", "supports predicted class")
        out.append(("direction", c, flipped))
        c2 = rng.choice(ev)
        m = re.search(r"= (-?\d+(?:\.\d+)?)", c2)
        if m:
            v = float(m.group(1))
            nv = v * 3 + 7
            nv_s = str(int(nv)) if nv.is_integer() else f"{nv:.4g}"
            out.append(("feature_value", c2, c2[:m.start(1)] + nv_s + c2[m.end(1):]))
    return [p for p in out if p[1] != p[2]]


# ---------------------------------------------------------------- main
def main(repo, out):
    repo, out = Path(repo), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(SEED)
    premises, claim_rows, report_rows = {}, [], []
    for ds, cfg in CONFIGS.items():
        base = repo / cfg["dir"]
        bundles = {json.loads(l)["event_id"]: json.loads(l) for l in open(base / cfg["bundles"], encoding="utf-8") if l.strip()}
        ev_only = {json.loads(l)["event_id"]: json.loads(l)["evaluation_only"]
                   for l in open(base / cfg["evaluation"], encoding="utf-8") if l.strip()}
        vocab = {"labels": {b["detector_output"]["predicted_label"] for b in bundles.values()} |
                           {e["true_label"] for e in ev_only.values()},
                 "stages": {b["operational_decision"]["predicted_stage"] for b in bundles.values()},
                 "zones": {"Monitor", "Alert", "Block", "Isolation", "Critical Escalation"},
                 "actions": {b["operational_decision"]["recommended_action"] for b in bundles.values()}}
        for eid, b in bundles.items():
            for variant in sorted(set(PREMISE_VARIANT[c] for c in cfg["reports"])):
                pid = f"{eid}::{variant}"
                premises[pid] = {"premise_id": pid, "dataset": ds, "event_id": eid, "variant": variant,
                                 "text": render_premise(b, variant)}
        a0_claims = {}
        for conf, rel in cfg["reports"].items():
            rep = pd.read_csv(base / rel, low_memory=False)
            for r in rep.itertuples():
                text = r.report_text if isinstance(r.report_text, str) else ""
                b = bundles[r.event_id]
                claims = to_claims(split_report(text))
                if conf == "A0":
                    a0_claims[r.event_id] = claims
                hit_limit = bool(getattr(r, "reached_token_limit", False)) if hasattr(r, "reached_token_limit") else False
                last_unfinished = not text.rstrip().rstrip("*").rstrip().endswith(END_PUNCT)
                report_rows.append({"dataset": ds, "configuration": conf, "event_id": r.event_id,
                                    "n_claims": len(claims), "reached_token_limit": hit_limit,
                                    "ends_mid_sentence": last_unfinished})
                for i, (section, c) in enumerate(claims):
                    claim_rows.append({
                        "claim_id": f"{ds[:4]}|{conf}|{r.event_id}|{i:02d}", "dataset": ds, "configuration": conf,
                        "event_id": r.event_id, "premise_id": f"{r.event_id}::{PREMISE_VARIANT[conf]}",
                        "claim_index": i, "section": section, "claim_text": c,
                        "claim_type": claim_type(c, section, b),
                        "truncated_final_claim": bool(last_unfinished and i == len(claims) - 1),
                        "classification_correct": bool(ev_only[r.event_id]["classification_correct"]),
                        "control": "positive" if conf in ("A0", "A4") else "none", "perturbation": ""})
        # negative controls: 100 events per dataset, every applicable perturbation
        chosen = rng.sample(sorted(a0_claims), 100)
        for eid in chosen:
            for k, (ptype, orig, pert) in enumerate(perturbations(a0_claims[eid], bundles[eid], vocab, rng)):
                claim_rows.append({
                    "claim_id": f"{ds[:4]}|NEG|{eid}|{k:02d}", "dataset": ds, "configuration": "A0-perturbed",
                    "event_id": eid, "premise_id": f"{eid}::full_model", "claim_index": k, "section": "",
                    "claim_text": pert, "claim_type": "fact restatement", "truncated_final_claim": False,
                    "classification_correct": bool(ev_only[eid]["classification_correct"]),
                    "control": "negative", "perturbation": ptype, "original_text": orig})
        # rounding controls (v2): A0 claims with correct numbers rounded to fewer decimals.
        # "rounding-raw" is sent to NLI as written; "rounding-canonicalised" after canonicalisation.
        rr = random.Random(SEED + 1)
        for eid in chosen:
            for k, (sec, c) in enumerate(a0_claims[eid]):
                if not (c.startswith("The detector predicted") or c.startswith("The confidence-weighted risk score")
                        or (sec == "Evidence" and rr.random() < 0.25)):
                    continue
                rounded = re.sub(r"\d+\.\d{3,}", lambda m: f"{float(m.group(0)):.{2 if len(m.group(0).split('.')[1]) <= 4 else 3}f}", c)
                if rounded == c:
                    continue
                for kind in ("rounding-raw", "rounding-canonicalised"):
                    claim_rows.append({
                        "claim_id": f"{ds[:4]}|RND|{eid}|{k:02d}|{kind[9:12]}", "dataset": ds,
                        "configuration": "A0-rounded", "event_id": eid, "premise_id": f"{eid}::full_model",
                        "claim_index": k, "section": sec, "claim_text": rounded, "claim_type": "fact restatement",
                        "truncated_final_claim": False,
                        "classification_correct": bool(ev_only[eid]["classification_correct"]),
                        "control": kind, "perturbation": "", "original_text": c})
        # numeric canonicalisation of every claim against its own premise
        for row in claim_rows:
            if row["dataset"] != ds or "claim_text_nli" in row:
                continue
            b = bundles[row["event_id"]]
            variant = row["premise_id"].split("::")[1]
            if row["control"] == "rounding-raw":
                row["claim_text_nli"], row["numbers_canonicalised"] = row["claim_text"], ""
            else:
                t, ch = canonicalise(row["claim_text"], premise_numbers(b, variant))
                row["claim_text_nli"], row["numbers_canonicalised"] = t, "; ".join(ch)
    claims = pd.DataFrame(claim_rows)
    claims.to_csv(out / "claims.csv", index=False)
    pd.DataFrame(report_rows).to_csv(out / "report_claim_counts.csv", index=False)
    with open(out / "premises.jsonl", "w", encoding="utf-8") as fh:
        for p in premises.values():
            fh.write(json.dumps(p, ensure_ascii=False) + "\n")
    summary = claims.groupby(["dataset", "configuration", "claim_type"]).size().unstack(fill_value=0)
    summary.to_csv(out / "claim_counts_by_type.csv")
    print(summary.to_string())
    print("claims with canonicalised numbers:", int((claims.numbers_canonicalised.fillna("") != "").sum()))
    print("premises:", len(premises), "claims:", len(claims),
          "truncated final claims:", int(claims.truncated_final_claim.sum()))
    return claims


if __name__ == "__main__":
    main(*sys.argv[1:3])
