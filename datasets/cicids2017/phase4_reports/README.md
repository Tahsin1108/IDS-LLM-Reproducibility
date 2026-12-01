# Phase 4: CIC-IDS2017 reports for correct and misclassified detections

This folder responds to **Reviewer 1, point 3**. In the submitted CIC-IDS2017 explanation evaluation, all 300 events were correctly classified. Here the UNSW-NB15 A0–A4 ablation is repeated on CIC-IDS2017 with **150 correctly classified and 150 misclassified events**. The same checks are then applied that Reviewer 2 requested (point 1) for UNSW-NB15.

## Design

| Step | What was done | Script or notebook |
|---|---|---|
| Event selection | 300 events from the leakage-controlled test predictions (Protocol B, `../phase2_leakage`). 150 correct events, spread evenly over 12 true classes. 150 misclassified events, spread evenly over all 24 error types, so that BENIGN→Bot (234 of 401 errors) does not dominate. Seed 42. | `scripts/select_events.py` |
| Confidence | Out-of-fold calibrated confidence from Phase 3 (top-label isotonic calibration per predicted class; `../phase3_calibration`). With it, 84 events require human review; raw confidence would have given 99. | `scripts/select_events.py` |
| Local evidence | Path-dependent TreeSHAP for the predicted class from the saved Protocol B model, the same method as the UNSW-NB15 pipeline. The model reproduced every Phase 2 prediction exactly, and the additivity error was 3e-14. | `notebooks/Phase4A_TreeSHAP_CICIDS2017.ipynb` |
| Evidence bundles and policy | Same schema and shared policy as UNSW-NB15. The severities and zone thresholds equal `configs/risk_policy.yaml`. Risk = stage severity × calibrated confidence × asset criticality (1.0). Human review is required below 0.70. | `scripts/build_bundles.py` |
| A0 | Deterministic template. It reproduces all 300 UNSW-NB15 A0 reports exactly. | `scripts/build_bundles.py` |
| A1, A2, A3 | UNSW prompt bank v2. The builders reproduce all 900 UNSW-NB15 prompts byte for byte. Qwen2.5-1.5B-Instruct (revision `989aa79`), float16, greedy decoding, 420 new tokens, repetition penalty 1.0, T4 GPU. | `notebooks/Phase4B_Qwen_Reports_CICIDS2017.ipynb` |
| A4 | The UNSW-NB15 verifier, ported unchanged. It reproduces all 300 UNSW-NB15 A4 texts and fallback flags. | `scripts/a4_verifier.py` |
| C | The prompt and decoding of the **submitted** CIC-IDS2017 evaluation (repetition penalty 1.05), applied to the same 300 events. | notebook 4B |
| Checks | The Phase 1 strict checker (`../../unsw_nb15/strict_factual/strict_factual_check.py`, v1.1) with CIC-IDS2017 vocabulary. Prompt C supplied no policy zone or review decision, so only the five R2 checks apply to it. | `scripts/strict_factual_check_cic.py`, `scripts/cic_stats.py` |

**Checker v1.1.** Two things were found while hand-checking the CIC-IDS2017 reports, and the shared checker now also handles them:
- "Required: No" phrasing for the review decision;
- numbers in scientific notation, such as `3.38e-05`.

Re-running v1.1 on the UNSW-NB15 reports gives results identical to v1.0.

The CIC-IDS2017 profile adds three things:
- feature names contained in longer names, such as "Packet Length Mean" inside "Bwd Packet Length Mean", are not counted as separate mentions;
- stage conflicts are counted only for capitalised stage names, so "prevent further exploitation" is not a stage claim;
- a port number counts as evidence when it equals the supplied Destination Port value.

**How the checker was checked.**
- The template reports (A0 and A4) score 100% on every check.
- Template reports with planted label, risk, feature and stage errors had every error caught.
- All contradiction flags in A1–A3 and C were read by hand.

## Results (300 reports per configuration; Wilson 95% CIs)

| | A0 | A1 Unconstrained | A2 No SHAP | A3 Full evidence | A4 Verified | C Submitted prompt |
|---|---|---|---|---|---|---|
| **All five R2 checks pass** | 100% | 26.7% [22.0, 31.9] | 18.7% [14.7, 23.5] | **78.7% [73.7, 82.9]** | 100% | 65.3% [59.8, 70.5] |
| Extended check passes | 100% | 25.0% | 13.0% | 69.0% | 100% | n/a |
| Contradicts the evidence | 0% | 6.3% | 2.3% | 3.0% | 0% | 13.7% |
| Fails only by omission | 0% | 67.3% | 79.7% | 20.0% | 0% | 21.0% |
| Stage stated | 100% | 26.7% | 18.7% | 79.0% | 100% | 79.0% |
| Adds unsupported remediation | 0% | 0.3% | 0% | 0% | 0% | 10.3% |
| Mentions IPs, hostnames or users absent from the evidence | 0% | 0% | 0% | 0% | 0% | 37.0% |

**Correct vs misclassified events (all five R2 checks pass):**

| Configuration | Correct (n = 150) | Misclassified (n = 150) | Fisher p |
|---|---|---|---|
| A1 | 28.0% | 25.3% | 0.70 |
| A2 | 16.7% | 20.7% | 0.46 |
| **A3** | **80.0%** | **77.3%** | **0.67** |
| C | 58.7% | 72.0% | 0.021 |

**Tests.**
- Across A0–A4, Cochran's Q = 706.1 (df = 4, p < 10⁻¹⁵⁰).
- Across the language-model runs A1, A2, A3 and C, Cochran's Q = 280.4 (df = 3, p < 10⁻⁵⁹).
- Every pairwise comparison is significant after Holm correction, except A0 vs A4 and A1 vs A2 within A0–A4.
- A3 vs C: 76 events pass only under A3 and 36 only under C (p < 0.001).

**Report completeness:**

| | Reached 420-token limit | Ends mid-sentence | Contains final section |
|---|---|---|---|
| A3 | 4.0% | 3.0% | 97.3% |
| C (submitted prompt, new events) | 96.3% | 88.7% | 13.7% |
| Submitted CIC evaluation (300 correct events) | n/a | 82.3% | 26.7% |

**Cross-dataset comparison (A3, all five R2 checks):**

| | Overall | Correct predictions | Misclassified |
|---|---|---|---|
| UNSW-NB15 | 80.0% [75.1, 84.1] | 86.7% | 73.3% (p = 0.006) |
| CIC-IDS2017 | 78.7% [73.7, 82.9] | 80.0% | 77.3% (p = 0.67) |

**A3 vs the A4 verifier gate:**

| | Verifier accepted | Verifier rejected |
|---|---|---|
| A3 passes strict extended check | 5 | 202 |
| A3 fails strict extended check | 4 | 89 |

The verifier rejected 291 of 300 A3 reports. Most rejections were for formatting: 168 reports did not have the six headings exactly once and in order, and 12 reached the token limit. As on UNSW-NB15, all A4 text is rendered deterministically.

## Main findings

1. **A3 grounding generalises across datasets.** It passes all five R2 checks on 78.7% of CIC-IDS2017 reports and 80.0% of UNSW-NB15 reports. On both datasets its failures are mainly omissions (20.0%, mostly the attack stage) rather than contradictions (3.0%: 8 reversed SHAP directions and 1 missing review decision).
2. **On CIC-IDS2017, misclassified events did not reduce A3 grounding** (80.0% vs 77.3%, p = 0.67), whereas on UNSW-NB15 they did (86.7% vs 73.3%). Grounding means reporting the detector's output faithfully, whether or not that output is correct. A3 reports state the predicted label as a prediction in both cases. Flagging wrong predictions is the job of the calibrated review routing (Phase 3), not of the report text.
3. **The submitted CIC-IDS2017 prompt (C) has substantial weaknesses.**
   - 96% of its reports reach the 420-token limit and 89% end mid-sentence. In the submitted evaluation, 82% also ended mid-sentence.
   - 10.3% add remediation that is not in the policy, such as patching, firewall rules or disconnection.
   - 37% mention IP addresses, hostnames or users that are absent from the evidence.
   - 13.7% contradict the evidence.

   The revised A3 prompt removes all four problems.
4. **Calibrated confidence can be 0.0000.** For 15 events (8 of them Bot predictions), the isotonic map assigns zero confidence, because every calibration event at that raw confidence was misclassified. Reports then state "confidence 0.0000" for a predicted class. This is a correct calibration estimate but reads awkwardly, and is discussed under Phase 6.

## Files

| Folder | Content |
|---|---|
| `selection/` | The 300 selected events, with raw and calibrated confidence and their selection stratum |
| `shap/` | Phase 4A output: top-5 TreeSHAP, all-feature SHAP, model inputs, reproduction checks |
| `evidence_bundles/` | LLM-facing and evaluation bundles, and a bundle manifest |
| `prompts/` | Prompt bank (A1, A2, A3, C; 1,200 prompts) |
| `reports/` | A0–A4 and C reports, generation summaries, Qwen environment |
| `strict_factual/` | Per-report results and all tables |

## How to reproduce (from this folder)

```
python scripts/select_events.py ../phase2_leakage/results/predictions/test_predictions_B.csv.gz selection
# Phase 4A (Colab, CPU): notebooks/Phase4A_TreeSHAP_CICIDS2017.ipynb -> shap/
python scripts/build_bundles.py selection/selected_events.csv shap bundles_out
# Phase 4B (Colab, T4 GPU): notebooks/Phase4B_Qwen_Reports_CICIDS2017.ipynb -> reports/
python scripts/a4_verifier.py evidence_bundles/cic_balanced_llm_facing.jsonl reports/A3_constrained_full.csv reports/A4_verified_full.csv
python scripts/strict_factual_check_cic.py --checker ../../unsw_nb15/strict_factual/strict_factual_check.py \
    --evidence evidence_bundles/cic_balanced_evaluation.jsonl --reports reports --out strict_factual
python scripts/cic_stats.py strict_factual/strict_factual_report_level.csv reports reports/A4_verified_full.csv \
    ../../unsw_nb15/strict_factual/results/strict_factual_report_level.csv \
    ../../../artifacts/reports/instance_level_llm_reports_300.csv strict_factual
```

All the local steps were re-run from the repository layout and reproduce the committed files exactly.
