# Phase 1: Strict factual-consistency check of the UNSW-NB15 A0–A4 ablation

Responds to **Reviewer 2, point 1** and supplies evidence for **Reviewer 1,
points 4 and 5**.

## Inputs (from the submitted repository, unchanged)

- `datasets/unsw_nb15/evidence_bundles/class_balanced_evaluation.jsonl`
  (300 events: 150 correct and 150 misclassified)
- `datasets/unsw_nb15/reports/A0…A4*.csv` (1,500 reports)
- `datasets/unsw_nb15/evaluation/A0_A4_report_level_metrics_v2.csv`
  (original lexical indicator, for comparison)
- `datasets/unsw_nb15/verifier/A4_verifier_audit.csv`

## How to run (from this folder)

```
pip install pandas scipy statsmodels
python strict_factual_check.py --evidence ../evidence_bundles/class_balanced_evaluation.jsonl \
    --reports ../reports --out results
python strict_factual_stats.py --results results/strict_factual_report_level.csv \
    --lexical ../evaluation/A0_A4_report_level_metrics_v2.csv \
    --verifier ../verifier/A4_verifier_audit.csv --out results
```

## What the checker tests

The original checker tests whether required fields are **present**. This
checker tests whether each stated value is **correct for that event**, and
whether the report **contradicts** the evidence anywhere.

**Reviewer 2's five checks.** A report passes only if all five hold:

| Check | Pass condition |
|---|---|
| Label | The event's predicted label is named, and no other class is presented as the prediction |
| Stage | The event's mapped stage is named, and no other stage is given |
| Action | All key terms of the event's action are present, and no remediation step is added that the bundle does not contain |
| Risk score | The event's risk score is stated (rounding or truncation to the precision written is accepted), and no other value is given as the risk score |
| Features | No feature outside the event's five SHAP features is named, either by column name, one-hot name or plain-language alias (for example "destination port" for `dsport`). For A2, which received no features, any feature named counts |

**Extended check.** Adds the following to the five checks above:
- the policy zone is stated;
- the confidence is stated correctly, with no contradicting confidence or uncertainty value;
- risk wording does not contradict the zone (for example "high risk" in the Monitor zone);
- the human-review decision is correct;
- no SHAP direction is reversed;
- no fabricated IP address, URL, CVE, hash, hostname, port number or tool name;
- no reference to entities the bundle does not contain (an IP address, hostname, user account or file);
- no overclaiming of the prediction as fact.

Negated sentences are excluded from these checks, so "does not include IP
addresses" is not a failure.

**Sensitivity variant.** For Normal and Reconnaissance, the label and stage
have the same name, so the main check accepts naming the label as naming the
stage. `strict_r2_pass_explicit_stage` instead requires the stage to be named
in a stage context.

## Validation of the checker

- **False positives.** A0 and A4 are deterministic renderings of the bundle,
  and both score 100% on every check. So the checker raises no false flags on
  reports known to be correct.
- **Contradiction flags.** All 37 flags in A1–A3 were read by hand, and all
  were confirmed. Two are borderline:
  - "stage severity of 6.5, indicating a high risk level" in a Monitor-zone event;
  - an escalation sentence. The escalation exception was widened after review.
- **Stage-omission flags.** All flags were checked for stage-like wording that
  was missed. None of the matches was a statement of the stage.
- **Passing reports.** A random sample of 7 was read in full. One missed error
  type led to a new check (risk wording). Another led to the sensitivity
  variant (stage and label sharing a name).
- **Known blind spot: wrong feature explanations.** The checker cannot tell
  when a feature is named correctly but explained wrongly. For example,
  "sttl (State Time)", "dbytes (Data Bytes)" or "smean (Standard Mean
  Deviation)". 15 A3 reports and 2 A1 reports contain such glosses, and almost
  all of them are wrong. They are listed in
  `results/llm_feature_glosses_for_semantic_review.csv` for the semantic
  evaluation in Phase 5 (Reviewer 1, point 5).

## Results (300 reports per configuration; Wilson 95% CIs)

| | A0 Template | A1 Unconstrained | A2 No SHAP | A3 Full Evidence | A4 Verified |
|---|---|---|---|---|---|
| **All five R2 checks pass** | 100.0% [98.7, 100] | 19.0% [15.0, 23.8] | 47.0% [41.4, 52.6] | **80.0% [75.1, 84.1]** | 100.0% [98.7, 100] |
| Correct label | 100.0 | 95.3 | 100.0 | 100.0 | 100.0 |
| Correct stage | 100.0 | 24.0 | 47.0 | 80.3 | 100.0 |
| Correct action | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| Correct risk score | 100.0 | 99.7 | 100.0 | 99.3 | 100.0 |
| Only in-evidence features | 100.0 | 88.0 | 100.0 | 99.7 | 100.0 |
| Extended check passes | 100.0 | 17.0 | 45.0 | 76.0 | 100.0 |
| Sensitivity: stage named explicitly | 100.0 | 10.0 | 34.3 | 74.3 | 100.0 |
| *Original lexical indicator (flagged)* | *0.0* | *91.0* | *34.7* | *2.0* | *0.0* |
| Contradicts the evidence | 0.0 | 16.7 | 0.0 | 2.0 | 0.0 |
| Omits a required fact only | 0.0 | 66.3 | 55.0 | 22.0 | 0.0 |

**Correct vs misclassified events (all five R2 checks pass):**

| Configuration | Correct predictions | Misclassified | Fisher exact p |
|---|---|---|---|
| A1 Unconstrained | 28.7% | 9.3% | < 0.001 |
| A2 No SHAP | 51.3% | 42.7% | 0.165 |
| A3 Full Evidence | 86.7% | 73.3% | 0.006 |

**Tests.**
- Cochran's Q across A0–A4 = 659.5 (df = 4, p < 10⁻¹⁴⁰).
- All pairwise exact McNemar tests are significant after Holm correction,
  except A0 vs A4 (identical).
- A1 vs A3: 188 events pass only under A3; 5 pass only under A1.

## Main findings

1. **The ablation's ranking holds under the strict checks, but the absolute
   rates change.** The lexical indicator flags 2% of A3 reports. Under the
   strict checks, 20% of A3 reports fail at least one of Reviewer 2's checks.
2. **A3's failures are almost all omissions, not contradictions.** Only 2.0% of
   A3 reports contradict their evidence: 5 reverse a SHAP direction and 1
   invents a feature. The other 22.0% omit a required fact. Most of these
   omit the attack stage (59 reports), and some omit the policy zone (9).
   A3 never contradicts the stage or the risk score.
3. **Grounding is worse when the detector is wrong.** A3 passes 73.3% of
   misclassified events, against 86.7% of correct ones (p = 0.006). This is
   the effect Reviewer 1, point 3 suspected.
4. **Unconstrained generation invents features.** 12% of A1 reports describe
   source or destination ports, which are not in the evidence. These usually
   come from misreading `ct_dst_sport_ltm`, which is a count of connections,
   not a port.
5. **The original verifier mostly rejected A3 for formatting, not facts.**

   | | Verifier accepted | Verifier rejected |
   |---|---|---|
   | A3 passes strict extended check | 56 | 172 |
   | A3 fails strict extended check | 4 | 68 |

6. **A4's text is deterministic for all 300 events.** The 60 reports the
   verifier accepted were also re-rendered by `evidence_contract_renderer`.
   None of the 60 A4 texts equals the A3 text. A4's 100% is therefore a
   property of the template, not of the LLM, and A4 matches A0 on every
   factual check.
