# Phase 6: justification of the risk policy and the stage mapping

This folder responds to **Reviewer 1, points 6 and 9**:
- **R1.6:** empirical justification of the stage severities, the 0–10 risk scale and the response thresholds.
- **R1.9:** a formal taxonomy rationale for the attack-label-to-stage mapping, with security-domain validation.

It does **not change the study's policy**. The severities, thresholds and mapping in `configs/risk_policy.yaml` and in the evidence bundles stay as published, together with every result built on them. The policy is the reference, and the analyses below test it against outside sources and against alternatives.

| Study policy | |
|---|---|
| Stage severity | Normal 0, Reconnaissance 3, Credential Access 6, Exploitation 6.5, Impact / Availability 7, Command and Control 8, Advanced Intrusion 8.5 |
| Risk | stage severity × confidence × asset criticality (1.0), clipped to 0–10 |
| Zones (lower bound inclusive) | Monitor < 2 ≤ Alert < 5 ≤ Block < 7 ≤ Isolation < 8.5 ≤ Critical Escalation |

## What was done

| Step | Method | Script |
|---|---|---|
| ATT&CK rationale | Each of the 23 attack classes (9 UNSW-NB15, 14 CIC-IDS2017) gets the MITRE ATT&CK technique(s) its dataset documentation describes. The technique's tactic is read from MITRE's official data (ATT&CK v20.1), not typed by hand, and gives the stage ATT&CK implies. | `scripts/attack_mapping.py` |
| Practitioner severities | 1,838 Elastic prebuilt detection rules (risk score 0–100) and 2,351 Sigma community rules (level), grouped by their ATT&CK tactic tags and then by stage. Sigma levels use Elastic's default scores (low 21, medium 47, high 73, critical 99). | `scripts/external_benchmarks.py` |
| Industry bands | The zone boundaries are compared with the CVSS v3.x qualitative rating bands (FIRST/NVD) and Elastic's default risk-score bands, both put on a 0–10 scale. | `scripts/external_benchmarks.py` |
| Independent raters | Two people with security background, who are not authors, answered a blind survey (`rater_form/attack_stage_survey.html`). For each class they chose a stage and a certainty; they also rated each stage's severity 0–10 and chose a first response at about 95% confidence. They are anonymised as Rater A and B. | `scripts/raters_and_edge_cases.py` |
| Sensitivity analysis | Zones are recomputed for every test event (UNSW-NB15 official 82,332; conservative 53,915; CIC-IDS2017 Protocol B 74,266) under alternative severities, mappings, thresholds and asset criticality, plus 1,000 random perturbations. Calibrated out-of-fold confidence from Phase 3 is the main variant; raw confidence is also reported. | `scripts/sensitivity.py` |
| Edge cases | Events with calibrated confidence 0; label spelling and Heartbleed in the policy file. | `scripts/raters_and_edge_cases.py` |

Two things do not depend on the policy, so these scenarios cannot change them:
- **Human-review routing**, which uses confidence only.
- **Report grounding** (Phases 1, 4 and 5), which is judged against each event's own evidence.

## Results

### 1. Stage mapping vs MITRE ATT&CK (R1.9)

| Verdict | Classes |
|---|---|
| Consistent with ATT&CK | **17 of 23**: Analysis, Backdoor, DoS, Exploits, Reconnaissance, Worms; Bot, DDoS, the four DoS tools, FTP- and SSH-Patator, PortScan, XSS, SQL Injection |
| Not consistent | 3: **Shellcode** (study: Advanced Intrusion; ATT&CK: Execution, i.e. Exploitation), **Heartbleed** (study: Impact; ATT&CK: Exploit Public-Facing Application, i.e. Exploitation), **Web Brute Force** (study: Exploitation; ATT&CK: Brute Force, i.e. Credential Access) |
| No ATT&CK technique | 2: **Fuzzers** (nearest techniques are vulnerability scanning or crashing a service: Reconnaissance or Impact) and **Generic** (a cryptanalytic attack on block ciphers) |
| Multi-stage | 1: **Infiltration** (an infected file is run, then a backdoor scans the internal network) |

Reviewer 1 singled out UNSW-NB15's Exploitation group. Within it, Exploits is clearly an exploitation technique. Fuzzers and Generic have no direct ATT&CK technique: they are placed in Exploitation by judgement, not by taxonomy.

The full table, with technique IDs and rationale, is `results/table_attack_mapping.csv`.

### 2. Independent raters (R1.6, R1.9)

| Comparison | Agreement | Cohen's κ |
|---|---|---|
| Rater A vs Rater B | 16 of 23 (69.6%) | 0.62 |
| Rater A vs study mapping | 16 of 23 (69.6%) | 0.62 |
| Rater B vs study mapping | 17 of 23 (73.9%) | 0.68 |
| Study mapping vs ATT&CK (14 classes with one implied stage) | 11 of 14 (78.6%) | 0.73 |

- Both raters chose the study stage for 14 of 23 classes.
- Both chose the same different stage for **Fuzzers** (Impact) and **Shellcode** (Exploitation). For Shellcode, ATT&CK agrees with them.
- **Severity:** the raters order the stages like the study (Spearman ρ = 0.83 for their mean, p = 0.04). Both put Reconnaissance lowest and Advanced Intrusion highest. They rate most stages about one point higher than the study.
- **First response at about 95% confidence:** for all 6 stages, both raters' answers are the study's zone or one step from it (each matches exactly on 2). Both would only monitor Reconnaissance, where the policy alerts.

The raters are two, with less than one and 1–2 years of security experience. Their results are supporting evidence, not a validation panel.

### 3. Stage severities vs practitioner rule severities (R1.6)

| Stage | Study | Elastic rules, mean (0–10) | Sigma rules, mean | Raters, mean |
|---|---|---|---|---|
| Reconnaissance | 3.0 | 4.04 | 4.79 | 2.5 |
| Credential Access | 6.0 | 5.55 | 6.12 | 7.25 |
| Exploitation | 6.5 | 5.05 | 5.95 | 9.0 |
| Impact / Availability | 7.0 | 4.79 | 5.17 | 6.75 |
| Command and Control | 8.0 | 4.78 | 5.86 | 9.25 |
| Advanced Intrusion | 8.5 | 4.67 | 5.76 | 10.0 |

- Practitioners rate reconnaissance and discovery lowest, as the study does.
- Apart from that, practitioner rule severity hardly depends on the stage: the stage explains **3.9%** of the variance in Elastic rule scores and **3.8%** in Sigma. Within every stage, rules range from low to high or critical, because a rule's severity reflects the particular detection, not the stage.
- So there is no industry-wide severity per stage for the study's scale to match or contradict (Spearman ρ = 0.03 with the rule means). This supports treating stage severities as an organisation-specific policy setting, which is how the study presents them.

### 4. Zone thresholds vs industry bands (R1.6)

| Scale (0–10) | Inner boundaries |
|---|---|
| Study zones | 2, 5, 7, 8.5 |
| Elastic default risk-score bands | 2.2, 4.8, 7.4 |
| CVSS v3.x qualitative rating | 0.1, 4, 7, 9 |

- The study's first three boundaries lie within 0.4 of Elastic's.
- The boundary at 7 coincides with CVSS "High".
- The study adds an extra band at the top (8.5), where Elastic has a single "critical" band.

### 5. Sensitivity of the zones

Share of attack predictions whose zone changes (calibrated confidence):

| Scenario | UNSW-NB15 official | UNSW-NB15 conservative | CIC-IDS2017 B |
|---|---|---|---|
| Alternative mapping (ATT&CK / raters: Shellcode, Fuzzers, Heartbleed, Web Brute Force) | **0.2%** | **0.8%** | **0.0%** |
| Thresholds at Elastic's bands | 1.1% | 3.8% | 39.7% |
| Thresholds all +0.5 | 2.8% | 4.4% | 39.8% |
| Thresholds all −0.5 | 53.1% | 26.3% | 24.3% |
| Thresholds at CVSS bands | 46.5% | 62.8% | 1.6% |
| Severities: practitioner-rule means | 4.5% | 9.2% | 63.8% |
| Severities: raters' means | 71.1% | 37.5% | 42.0% |
| Asset criticality 0.8 / 1.2 | 6.4% / 43.4% | 11.5% / 26.6% | 41.8% / 26.3% |

With 1,000 random perturbations (each severity ±1 and each threshold ±0.5), the median share of changed zones is:

| | Median | 95% range |
|---|---|---|
| UNSW-NB15 official | 3.5% | 0.7–65% |
| UNSW-NB15 conservative | 6.4% | 1.3–33% |
| CIC-IDS2017 | 39% | 23–71% |

Almost every change is by one zone. There are two exceptions: the raters' higher severities move 25.6% of all UNSW-NB15 official events by two zones, and the practitioner-rule severities move 7.1% of CIC-IDS2017 events by two zones.

What this shows:
1. **The mapping disagreements found by ATT&CK and the raters barely matter operationally:** at most 0.8% of zones change. They concern small classes or classes whose risk falls in the same zone either way.
2. **Zones depend on the policy values, as any rule-based policy does.** Moderate changes to severities or thresholds move many events by one zone. The zone distribution is therefore a property of the chosen policy and not an empirical finding, as Reviewer 1 notes. No other result of the study depends on it.
3. **On CIC-IDS2017, about 40% of attack predictions sit exactly on a zone boundary.** The Impact severity (7.0) equals the Block/Isolation boundary (7.0). Calibrated confidence is exactly 1.0 for 57% of attack predictions, so an Impact event goes to Isolation only when its confidence is exactly 1.0, and to Block otherwise. DDoS predictions split 2,907 Block and 2,784 Isolation in this way. Any perturbation of that boundary or severity flips these events.
4. **On UNSW-NB15, many low-confidence predictions sit just under the Monitor/Alert boundary (2.0)**, so lowering that boundary moves many events.

### 6. Edge cases

- **Calibrated confidence 0.** On the full CIC-IDS2017 Protocol B test set, 86 events have calibrated confidence 0 (73 of them Bot predictions), and only 6 of the 86 predictions are correct. The calibrator assigns 0 where predictions are almost always wrong. These events get risk 0 (Monitor) and, with confidence below 0.70, are always routed to human review. This is the 15 events of the Phase 4 report set seen across the full test set.
- **"SQL" vs "Sql".** `configs/risk_policy.yaml` spells the label "Web Attack - SQL Injection", but the dataset label is "Web Attack - Sql Injection", so a lookup by exact label would fail. No SQL-injection prediction occurs in Protocol B or in any report set, so no result is affected.
- **Heartbleed.** The policy file maps Heartbleed to Impact, while the submitted notebook used "Exploitation / Credential Risk". ATT&CK and both raters point to Exploitation or Credential Access. There is no Heartbleed prediction in Protocol B or in any report set.

## Limitations

- Severities and thresholds cannot be calibrated against organisational loss or incident outcomes: benchmark datasets have neither. The policy is presented as a configurable, organisation-specific setting.
- Two raters, both early in their careers. A larger panel of experienced analysts would give stronger validation.
- Practitioner rule severity is a proxy: it rates individual detections, not attack stages.
- The ATT&CK assignment of techniques to classes follows the dataset documentation and is itself a judgement for classes with mixed content (Analysis, Backdoor, Infiltration).

## Files

| Folder | Content |
|---|---|
| `scripts/` | The four analysis scripts and `fetch_external_sources.sh` (pinned versions of ATT&CK, Elastic and Sigma) |
| `inputs/raters/` | The two anonymised survey responses (no names) |
| `inputs/external_sources.json` | Versions, commits and checksums of the external sources |
| `rater_form/` | The survey exactly as the raters received it |
| `results/` | All tables; `rule_severity_by_tactic_long.csv.gz` is the rule extract (rule name, tactic, score) used for the severity benchmark |

## How to reproduce (from this folder)

```
bash scripts/fetch_external_sources.sh external            # ATT&CK v20.1, Elastic and Sigma at the pinned commits
python scripts/attack_mapping.py external/enterprise-attack.json results
python scripts/external_benchmarks.py external/detection-rules external/sigma inputs/raters results
#   or, without cloning the rule repositories:
#   python scripts/external_benchmarks.py results/rule_severity_by_tactic_long.csv.gz - inputs/raters results
python scripts/sensitivity.py .. results results                # about 5 minutes
python scripts/raters_and_edge_cases.py inputs/raters results ..
```

Every step was re-run from the repository layout and reproduces the committed tables exactly.
