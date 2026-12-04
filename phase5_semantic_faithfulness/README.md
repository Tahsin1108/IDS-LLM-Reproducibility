# Phase 5: semantic faithfulness of the generated reports

This folder responds to **Reviewer 1, point 5**: evaluate faithfulness semantically, beyond the lexical and slot checks of Phases 1 and 4.

Every report from UNSW-NB15 (A0–A4) and CIC-IDS2017 (A0–A4 and the submitted prompt C) is split into claims. Each claim is checked against the evidence its prompt gave the language model. Two independent natural-language-inference (NLI) models judge whether the claim is:
- **entailed** (supported by the evidence);
- **neutral** (not supported, i.e. it adds something the evidence does not give);
- **contradicted** by the evidence.

The first author then labelled 100 claims blind to the model judgements, to measure how far the NLI judgements can be trusted.

## Design

| Step | What was done | Script or notebook |
|---|---|---|
| Claims | 40,944 claims. Each report is split into sentences, or one claim per bullet, with markdown and headings removed. A sentence that starts with a pronoun ("This feature …") is joined to the sentence before, so that it keeps its referent. Short fragments are completed from their section ("Required: No" under Human Review becomes "Human review is not required."). The final claim of a report cut off mid-sentence is marked (294 claims) and excluded. | `scripts/build_claims.py` |
| Premises | For each event, the evidence its prompt contained, written out in plain English with every number exactly as the prompt gave it. The fields are detector label, confidence, uncertainty, stage, risk score, policy zone, action, review decision and reason, and the five SHAP features. A2 premises state that no local feature evidence was supplied. C premises hold only what the submitted CIC prompt held. Every premise says the label is a model prediction, not confirmed ground truth. | `scripts/build_claims.py` |
| Number matching | A number in a claim that equals a premise number rounded or truncated to the claim's precision is rewritten in the premise's exact form before scoring; other numbers are left as written. It is matched to the field named next to it (the confidence, the risk score, or a specific feature's SHAP value). Numbers with fewer than 3 significant digits ("0.7", "0.000") match only an exact value or a specifically named field. | `scripts/build_claims.py` |
| Claim types | Each claim is tagged as a fact restatement, an interpretive claim ("indicating a moderate risk"), a recommendation, a limitation or meta statement, or other descriptive text. | `scripts/build_claims.py` |
| Controls | **Positive:** all 12,000 A0 and A4 template claims, plus 640 template claims with correct numbers rounded. **Negative:** 1,986 template claims with one planted error each (label, confidence, stage, risk score, policy zone, action, review decision, SHAP direction, feature value, or calling the label ground truth), for 100 events per dataset. | `scripts/build_claims.py` |
| NLI | `MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli` and `roberta-large-mnli`, on a Colab T4 GPU with half-precision inference. Inputs are capped at 512 tokens; no premise needed truncating. | `notebooks/` |
| Analysis | Fixed before any results were seen: the judgement is the ensemble, the mean of the two models' probabilities, with each model alone reported as a sensitivity analysis. Limitation or meta claims and truncated final claims are excluded from the main metrics. Report-level metrics are the share of claims supported and whether any claim is contradicted. | `scripts/analyse_nli.py` |
| Human validation | 100 claims from the language-model runs (A1, A2, A3, C), sampled by ensemble label (34 entailed, 33 neutral, 33 contradicted), at most one claim per report. The first author labelled them on a page that showed only the evidence and the claim, without the dataset, configuration or model judgement. | `scripts/human_validation.py`, `scripts/calibrate_with_human.py`, `human_validation/labelling_page/` |

### Versions of the inputs

The NLI inputs went through three versions. All three runs are committed, and each notebook is verified against the inputs it scored (`scripts/verify_payloads.py`).

| Version | Change | Why |
|---|---|---|
| v1 | First run. | n/a |
| v2 | Premises show every number exactly as the prompt gave it; claim numbers are rewritten to that form when correctly rounded; rounding controls added. | v1 rounded SHAP values and some observed values in the premise, so claims that copied the prompt's full values were judged contradicted. The models also judged correct rounding as contradiction, e.g. "2.961" vs "2.9610", or 0.972 vs 0.9724. |
| v2.1 | Each number is matched to the field named next to it. 154 claims changed, and only those were re-scored. | v2 sometimes matched a number to another field with a close value, e.g. "confidence 1.0000" to an asset criticality of 1. |

The v1 results are in `results/v1/`. The changes did not affect the controls with planted errors: no planted wrong number is ever rewritten. They did correct the false contradictions:
- CIC-IDS2017 A3 reports with no contradicted claim rose from 25.0% (v1) to 86.3% (v2.1).
- Template claims with correct numbers rounded are now judged supported in 99.4–99.7% of cases, against 79.4–92.2% if left as written.

## Results (v2.1, ensemble)

**Controls.** Supported vs not supported, the ensemble has a balanced accuracy of 99.4% on 13,986 control claims; DeBERTa alone scores 99.3% and RoBERTa alone 83.2%.
- Template claims are entailed 99.1–99.9% of the time.
- Every planted label, stage, zone, risk, confidence, review, direction and ground-truth error is rejected (92–100% judged contradicted).
- Planted feature-value errors are rejected 91–94% of the time.
- A planted wrong action is almost never accepted (0–1%), but is called a contradiction only 51–53% of the time, otherwise "not supported".

**Claims supported by the evidence:**

| | UNSW-NB15 | CIC-IDS2017 |
|---|---|---|
| A0 Template | 99.9% | 99.9% |
| A1 Unconstrained | 87.0% (12.1% not supported, 0.9% contradicted) | 86.4% (12.8%, 0.8%) |
| A2 No SHAP | 92.3% (6.2%, 1.5%) | 84.8% (10.1%, 5.1%) |
| **A3 Full Evidence** | **96.3%** (3.3%, 0.4%) | **97.1%** (1.7%, 1.2%) |
| A4 Verified | 99.8% | 99.1% |
| C Submitted CIC prompt | n/a | 53.7% (44.9%, 1.4%) |

95% Wilson intervals are in `results/table_nli_claim_level.csv`.

- **Faithfulness failures are mostly unsupported additions, not contradictions.** Interpretive claims ("indicating a moderate risk", feature explanations, attacker intent) are supported only 35–64% of the time in A1 and C, against 85% in CIC-IDS2017 A3. In C, 82% of recommendations go beyond the supplied action.
- **Misclassified events are reported no less faithfully.** The share of supported claims did not drop for misclassified events in any configuration. A3 on CIC-IDS2017 is 96.4% for correct predictions and 97.5% for misclassified ones (p = 0.34). In several configurations the misclassified events scored higher.
- **Report level:**
  - Mean share of supported claims per A3 report: 96.1% on UNSW-NB15 and 96.9% on CIC-IDS2017. For C it is 53.7%.
  - Across A1, A2, A3 and C on CIC-IDS2017, the configurations differ in how many reports have no contradicted claim (Cochran's Q = 64.0, p < 10⁻¹³). Across A1–A3 on UNSW-NB15 they do not (Q = 3.65, p = 0.16).
- **The NLI check complements the strict checker.** The strict checker measures whether required facts are present; NLI measures whether what is said is supported. C passes the strict checks on 65% of reports, but only 54% of its claims are supported.

## Human validation

The first author labelled 100 claims. Agreement with the ensemble is moderate: Cohen's κ = 0.55 [0.42, 0.67], with 70% exact agreement. Leaving out item 2 gives κ = 0.54; that claim had been shown to the labeller as an example before labelling.

**What each NLI judgement means, by human label (row %):**

| NLI judgement | Human: supported | Human: not supported | Human: contradicted |
|---|---|---|---|
| Supported (n = 34) | **94.1%** | 2.9% | 2.9% |
| Not supported (n = 33) | 27.3% | **72.7%** | 0.0% |
| Contradicted (n = 33) | 42.4% | 15.2% | **42.4%** |

- **An NLI "supported" judgement is reliable** (94%).
- **An NLI "contradicted" judgement is a screening flag, not a verdict.** It caught 14 of the 15 claims the human called contradicted, but only 42% of flagged claims were contradicted. Most false flags were feature bullets that rephrase the evidence ("Bwd Packet Length Min: The minimum backward packet length is 6. This feature supports the predicted class."), which RoBERTa in particular calls contradictions.
- **An NLI "not supported" judgement is mostly right** (73%). The rest are again mainly rephrased feature bullets.

**Human-calibrated rates.** Each configuration's NLI label counts are re-weighted by the human labels within each NLI label. This assumes the human mix within an NLI label is the same across configurations. Rates are shown as supported / not supported / contradicted; 95% bootstrap CIs are in `human_validation/table_human_calibrated_rates.csv`.

| | UNSW-NB15 | CIC-IDS2017 |
|---|---|---|
| A1 | 85.6% / 11.5% / 2.9% | 85.1% / 12.0% / 2.9% |
| A2 | 89.2% / 7.4% / 3.3% | 84.7% / 10.6% / 4.7% |
| **A3** | **91.7%** / 5.3% / 3.0% | **92.4%** / 4.2% / 3.4% |
| C | n/a | 63.4% / 34.5% / 2.2% |

The ordering of the configurations is unchanged by calibration: A3 is the most faithful and C the least on both datasets. Contradictions are rare everywhere (about 2–5%), and their estimates have wide intervals.

## Limitations

- **One human labeller, 100 claims.** κ has a wide interval, and no second labeller measured agreement between humans.
- **Rephrasings are under-credited.** NLI models judge feature-bullet rephrasings and some review-reason statements as contradictions. NLI contradiction counts should be read with the human-validation table above, not on their own.
- **Model revisions not recorded.** The Hugging Face revision of the two NLI models was not recorded: `transformers` 5.23 does not expose a commit hash. The runs were on 1–3 December 2026, with `torch` 2.14.1 and a T4 GPU.
- **Number matching was revised after results were seen (v2, v2.1).** Both revisions fixed rendering errors found by reading flagged claims, and the planted-error controls were unaffected. All three runs are committed.
- **Claim splitting is rule-based.** A claim can carry more than one statement; the human labeller judged the whole claim.

## Files

| Folder | Content |
|---|---|
| `inputs/v1`, `inputs/v2`, `inputs/v2.1` | Claims (with type, section, control and correctness flags) and premises for each run. `inputs/v2.1/delta_claims.csv.gz` holds the 154 re-scored claims. |
| `notebooks/` | The three Colab notebooks as run; the inputs are embedded. |
| `nli_outputs/` | Per-claim probabilities from each model and run, plus the run environment. `v2.1` merges `v2` with `v2.1_delta`. |
| `results/` | Claim-level and report-level results and all tables (v2.1); `results/v1/` holds the first run. |
| `human_validation/` | The labelling page, the blind sheet, the key (kept apart from the sheet), the human labels and the agreement and calibration tables. |
| `scripts/previous_versions/` | The v1 and v2 scripts. |

## How to reproduce (from this folder)

```
python scripts/build_claims.py .. inputs_rebuilt                # = inputs/v2.1
python scripts/build_notebook.py inputs/v2.1/claims.csv.gz inputs/v2.1/premises.jsonl.gz Phase5_NLI.ipynb v2
# run the notebook on a Colab T4 GPU -> nli_outputs/
python scripts/verify_payloads.py                               # each committed notebook scored the committed inputs
python scripts/merge_delta.py nli_outputs/v2 nli_outputs/v2.1_delta nli_outputs/v2.1
python scripts/analyse_nli.py inputs/v2.1/claims.csv.gz nli_outputs/v2.1 \
    ../datasets/unsw_nb15/strict_factual/results/strict_factual_report_level.csv \
    ../datasets/cicids2017/phase4_reports/strict_factual/strict_factual_report_level.csv results
python scripts/human_validation.py sample results/nli_claim_level.csv.gz inputs/v2.1/premises.jsonl.gz human_validation
python scripts/human_validation.py score human_validation/human_labels.csv human_validation/human_validation_key.csv human_validation
python scripts/calibrate_with_human.py results/nli_claim_level.csv.gz human_validation/human_validation_merged.csv human_validation
```

Every local step was re-run from the repository layout and reproduces the committed files exactly. `scripts/mock_nli.py` lets the notebook run offline with a tiny random model, to test the pipeline.
