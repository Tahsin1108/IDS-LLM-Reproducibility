"""
Phase 6 (Reviewer 1, point 9): formal MITRE ATT&CK rationale for the
attack-label-to-stage mapping.

Each attack class is assigned the ATT&CK technique(s) that its dataset
documentation describes. The tactic of every technique is read from MITRE's
official STIX data (ATT&CK v20.1, enterprise-attack.json), never typed by hand,
and the tactic determines the stage implied by ATT&CK. That stage is compared
with the stage used in the study (configs/risk_policy.yaml for CIC-IDS2017, the
evidence bundles for UNSW-NB15). The study's mapping is not changed.

Usage: python attack_mapping.py <enterprise-attack.json> <out_dir>
"""
import json
import sys
from pathlib import Path

import pandas as pd

# Definition of the study's stages in ATT&CK terms (as shown to the raters).
TACTIC_TO_STAGE = {
    "reconnaissance": "Reconnaissance", "discovery": "Reconnaissance",
    "credential-access": "Credential Access",
    "initial-access": "Exploitation", "execution": "Exploitation",
    "impact": "Impact / Availability",
    "command-and-control": "Command and Control",
    "persistence": "Advanced Intrusion", "lateral-movement": "Advanced Intrusion",
    "exfiltration": "Advanced Intrusion", "collection": "Advanced Intrusion",
}

# Classes whose documented scenario is a chain of several tactics with no single defining one.
MULTI_STAGE = {"Infiltration"}

# (dataset, class, study stage, primary techniques, secondary techniques, rationale)
# Techniques follow the dataset documentation (Moustafa & Slay 2015; Sharafaldin et al. 2018).
CLASSES = [
    ("UNSW-NB15", "Analysis", "Reconnaissance", ["T1595", "T1046"], [],
     "Port scans and probing gather information about targets."),
    ("UNSW-NB15", "Backdoor", "Command and Control", ["T1219"], ["T1133", "T1505.003"],
     "Hidden remote access to a compromised system: remote-access tooling is a command-and-control technique; "
     "installing the access is persistence."),
    ("UNSW-NB15", "DoS", "Impact / Availability", ["T1498", "T1499"], [],
     "Makes a server or network resource unavailable."),
    ("UNSW-NB15", "Exploits", "Exploitation", ["T1190", "T1203"], ["T1210"],
     "Exploits a known vulnerability in an operating system or software."),
    ("UNSW-NB15", "Fuzzers", "Exploitation", [], ["T1595.002", "T1499.004"],
     "No ATT&CK technique describes fuzzing. The closest are vulnerability scanning (reconnaissance) "
     "and crashing an application (impact); neither is an exploitation tactic."),
    ("UNSW-NB15", "Generic", "Exploitation", [], [],
     "A cryptanalytic attack on block ciphers. ATT&CK has no technique for it."),
    ("UNSW-NB15", "Reconnaissance", "Reconnaissance", ["T1595", "T1046"], [],
     "Information gathering by probing and scanning."),
    ("UNSW-NB15", "Shellcode", "Advanced Intrusion", ["T1203", "T1059"], [],
     "Shellcode is the payload executed when a vulnerability is exploited: an execution technique."),
    ("UNSW-NB15", "Worms", "Advanced Intrusion", ["T1210"], ["T1570"],
     "Self-propagation to other hosts by exploiting remote services: lateral movement."),
    ("CIC-IDS2017", "Bot", "Command and Control", ["T1071.001", "T1219"], ["T1056.001", "T1113"],
     "Ares botnet: hosts take commands over HTTP and give a remote shell; key logging and screenshots are collection."),
    ("CIC-IDS2017", "DDoS", "Impact / Availability", ["T1498"], [], "Network flooding from many hosts (LOIC)."),
    ("CIC-IDS2017", "DoS GoldenEye", "Impact / Availability", ["T1499.002"], [], "HTTP flood against a web server."),
    ("CIC-IDS2017", "DoS Hulk", "Impact / Availability", ["T1499.002"], [], "High-volume unique HTTP requests."),
    ("CIC-IDS2017", "DoS Slowhttptest", "Impact / Availability", ["T1499.002"], ["T1499.003"],
     "Slow HTTP requests exhaust the server's connections."),
    ("CIC-IDS2017", "DoS slowloris", "Impact / Availability", ["T1499.002"], ["T1499.003"],
     "Partial HTTP requests exhaust the server's connections."),
    ("CIC-IDS2017", "FTP-Patator", "Credential Access", ["T1110.001"], [], "Password guessing against FTP."),
    ("CIC-IDS2017", "SSH-Patator", "Credential Access", ["T1110.001"], [], "Password guessing against SSH."),
    ("CIC-IDS2017", "Heartbleed", "Impact / Availability", ["T1190"], ["T1212"],
     "Exploits an OpenSSL flaw in a public-facing server to read process memory (information disclosure, "
     "possibly of keys or credentials). It does not affect availability."),
    ("CIC-IDS2017", "Infiltration", "Advanced Intrusion", ["T1204.002", "T1046"], ["T1219"],
     "Multi-stage: a victim runs an infected file (execution), then the attacker's backdoor scans the "
     "internal network (discovery from inside)."),
    ("CIC-IDS2017", "PortScan", "Reconnaissance", ["T1046"], ["T1595"], "Nmap port scans."),
    ("CIC-IDS2017", "Web Attack - Brute Force", "Exploitation", ["T1110.001"], [],
     "Password guessing against a web login page."),
    ("CIC-IDS2017", "Web Attack - XSS", "Exploitation", ["T1190"], ["T1189"],
     "Injection into a vulnerable public-facing web application."),
    ("CIC-IDS2017", "Web Attack - SQL Injection", "Exploitation", ["T1190"], [],
     "Injection into a public-facing web application; ATT&CK lists SQL injection under T1190."),
]


def load_attack(path):
    d = json.load(open(path, encoding="utf-8"))
    tech = {}
    for o in d["objects"]:
        if o.get("type") != "attack-pattern" or o.get("revoked") or o.get("x_mitre_deprecated"):
            continue
        ext = [r["external_id"] for r in o.get("external_references", []) if r.get("source_name") == "mitre-attack"]
        if ext:
            tech[ext[0]] = (o["name"], [p["phase_name"] for p in o.get("kill_chain_phases", [])
                                        if p.get("kill_chain_name") == "mitre-attack"])
    matrix = next((o for o in d["objects"] if o.get("type") == "x-mitre-matrix"), {})
    return tech, matrix.get("modified")


def main(attack_json, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    tech, modified = load_attack(attack_json)
    rows = []
    for ds, cls, study, prim, sec, why in CLASSES:
        for t in prim + sec:
            assert t in tech, f"{t} not in ATT&CK"
        p_tactics = sorted({ta for t in prim for ta in tech[t][1]})
        s_tactics = sorted({ta for t in sec for ta in tech[t][1]})
        p_stages = sorted({TACTIC_TO_STAGE[ta] for ta in p_tactics if ta in TACTIC_TO_STAGE})
        s_stages = sorted({TACTIC_TO_STAGE[ta] for ta in s_tactics if ta in TACTIC_TO_STAGE})
        if cls in MULTI_STAGE:
            verdict = ("multi-stage chain; the study stage is " +
                       ("among" if study in p_stages + s_stages else "a summary of") + " its tactics")
        elif not prim and not sec:
            verdict = "no ATT&CK technique"
        elif not prim:
            verdict = "no direct technique; nearest techniques " + (
                "support" if study in s_stages else "do not support") + " the study stage"
        elif study in p_stages:
            verdict = "consistent" if len(p_stages) == 1 else "consistent (multi-stage)"
        elif study in s_stages:
            verdict = "partly consistent (secondary technique)"
        else:
            verdict = "not consistent"
        rows.append({
            "dataset": ds, "class": cls, "study_stage": study,
            "primary_techniques": "; ".join(f"{t} {tech[t][0]}" for t in prim),
            "primary_tactics": ", ".join(p_tactics), "attack_implied_stage": " / ".join(p_stages),
            "secondary_techniques": "; ".join(f"{t} {tech[t][0]}" for t in sec),
            "secondary_tactics": ", ".join(s_tactics), "secondary_stage": " / ".join(s_stages),
            "verdict": verdict, "rationale": why})
    t = pd.DataFrame(rows)
    t.to_csv(out / "table_attack_mapping.csv", index=False)
    summary = t.verdict.str.replace(r" \(.*", "", regex=True).str.replace(r";.*", "", regex=True).value_counts()
    summary.to_csv(out / "table_attack_mapping_summary.csv")
    json.dump({"attack_release": "ATT&CK v20.1 (mitre/cti tag ATT&CK-v20.1)", "matrix_modified": modified,
               "tactic_to_stage": TACTIC_TO_STAGE}, open(out / "attack_mapping_meta.json", "w"), indent=1)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 60)
    print(t[["dataset", "class", "study_stage", "attack_implied_stage", "secondary_stage", "verdict"]].to_string(index=False))
    print(t.verdict.value_counts().to_string())
    return t


if __name__ == "__main__":
    main(*sys.argv[1:3])
