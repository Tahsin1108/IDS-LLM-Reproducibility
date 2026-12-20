# Revised manuscript: figures, tables and supporting scripts

This folder accompanies the revised manuscript (tag `v4.0-revision`):

**An Explainable AI and LLM Framework for Evidence-Grounded Intrusion Detection and Risk-Aware Incident Reporting**

It holds every figure and table of the revised paper, a map from each to the result files it comes from, and the scripts behind the numbers that were computed while writing the revision. The figures and tables of the submitted version stay unchanged in `figures/` and `artifacts/results/` at the repository root (tag `v1.0-paper-submission`).

All commands are run from the repository root. Python packages: `requirements.txt` plus `statsmodels` (used by `verify_tables.py`).

## Figures

| Revised paper | File | Status | Source |
|---|---|---|---|
| Fig. 1 | `figures/fig1_architecture.png` | **New** | System architecture, redrawn for the revision in draw.io (calibration, ATT&CK-aligned stage mapping, review flag, evidence-contract verification); editable source `figures/fig1_architecture.drawio` |
| Fig. 2(a) | `figures/fig2_cic_confusion.png` | Unchanged | Same as `figures/fig_2_raw_confusion_matrix.png` (submitted Fig. 2) |
| Fig. 2(b) | `figures/fig2_unsw_confusion.png` | Unchanged | Same as `datasets/unsw_nb15/diagnostic_figures/unsw_nb15_official_rf_normalized_confusion_matrix.png` |
| Fig. 3 | `figures/fig3_feature_importance.png` | Unchanged | Same as `figures/fig_4_global_feature_importance.png` |
| Fig. 4 | `figures/fig4_zone_distribution.png` | **New** | `python revision_manuscript/figures/make_fig4_zone_distribution.py`, drawn from `phase6_risk_policy/results/table_sensitivity_zone_distribution.csv` (baseline policy, raw vs calibrated confidence, all test events) |
| Fig. 5 | `figures/fig5_risk_coverage.png` | Unchanged | Same as `datasets/unsw_nb15/diagnostic_figures/unsw_nb15_rf_risk_coverage_comparison.png` |
| Fig. 6 | `figures/fig6_compliance.png` | Unchanged image, corrected caption | Same as `datasets/unsw_nb15/manuscript/figures/Figure_A0_A4_compliance_1200dpi.png` |

Submitted Fig. 4 (risk scores of the 300 correctly classified CIC-IDS2017 events) is replaced by the new Fig. 4, and submitted Fig. 7 (per-class compliance of A3 and A4) is removed. The numbering of the other figures is unchanged.

## Tables

`tables/table1.tex` … `tables/table13.tex` are the LaTeX tables of the revised paper; the file number equals the table number.

| Table | Content | Source in this repository |
|---|---|---|
| 1 | Comparison with related systems | Literature (no data) |
| 2 | Seven-model comparison (CIC-IDS2017, submitted split) | `artifacts/results/table_i_model_comparison.csv` |
| 3 | Leakage-control protocols A–D | `datasets/cicids2017/phase2_leakage/results/protocol_comparison.csv` |
| 4 | Stage severities and response zones | `configs/risk_policy.yaml` |
| 5 | Rare-class audit (submitted split and Protocol D) | `datasets/cicids2017/phase2_leakage/results/per_class_all_protocols.csv`; submitted-split counts from `datasets/cicids2017/phase2_leakage/results/predictions/test_predictions_A.csv.gz` |
| 6 | Decision Tree vs Random Forest probability quality | `artifacts/results/table_viii_dt_rf_uncertainty_utility.csv` |
| 7 | UNSW-NB15 stage mapping | `configs/risk_policy.yaml` |
| 8 | Detection, calibration and review routing, both datasets | `datasets/cicids2017/phase3_calibration/results/table_calibration_main.csv`, `datasets/unsw_nb15/phase3_calibration/results/table_calibration_main.csv` |
| 9 | Structural and contract metrics of the A0–A4 ablation | `datasets/unsw_nb15/evaluation/A0_A4_configuration_summary_v2.csv` |
| 10 | Strict factual consistency, both datasets | `datasets/cicids2017/phase4_reports/strict_factual/table_cross_dataset_summary.csv`, `table_cic_by_correctness.csv`; `datasets/unsw_nb15/strict_factual/results/table_strict_factual_by_correctness.csv` |
| 11 | Claim-level NLI faithfulness and human-calibrated rates | `phase5_semantic_faithfulness/results/table_nli_claim_level.csv`, `phase5_semantic_faithfulness/human_validation/table_human_calibrated_rates.csv` |
| 12 | Stage severities vs detection rules and raters | `phase6_risk_policy/results/table_stage_severity_benchmarks.csv` |
| 13 | Policy sensitivity | `phase6_risk_policy/results/table_sensitivity_scenarios.csv` |

**Check:** `python revision_manuscript/scripts/verify_tables.py` reads the table files and compares their numbers with the source files above; it reports 0 mismatches.

## Scripts

| Script | Used for | Output |
|---|---|---|
| `scripts/verify_tables.py` | Checks the numbers in Tables 2–13 against the result files | Printed report |
| `scripts/zone_review_crosstab.py` | Section 5.3: share of Monitor-zone attack predictions flagged for review, raw vs calibrated | `results/table_zone_by_review_flag.csv` |
| `scripts/critical_zone_events.py` | Section 5.3 and Fig. 4 caption: which events reach Isolation and Critical Escalation | Printed report |
| `scripts/rare_class_calibration.py` | Section 5.4: raw vs calibrated confidence of the rare CIC-IDS2017 classes | Printed report |
| `figures/make_fig4_zone_distribution.py` | Fig. 4 | `figures/fig4_zone_distribution.png` and `.pdf` |

The scripts reuse `phase6_risk_policy/scripts/sensitivity.py` (policy, zones, out-of-fold calibration) and `datasets/cicids2017/phase3_calibration/calibration_analysis.py`, so they compute zones and calibrated confidence exactly as the phase analyses do.

## Where each revision analysis lives

| Analysis | Folder |
|---|---|
| Strict factual-consistency check | `datasets/unsw_nb15/strict_factual/` |
| Leakage-controlled CIC-IDS2017 protocols | `datasets/cicids2017/phase2_leakage/` |
| Confidence calibration | `datasets/cicids2017/phase3_calibration/`, `datasets/unsw_nb15/phase3_calibration/` |
| CIC-IDS2017 report ablation on correct and misclassified events | `datasets/cicids2017/phase4_reports/` |
| Claim-level semantic faithfulness (NLI and human labels) | `phase5_semantic_faithfulness/` |
| Risk-policy and stage-mapping justification and sensitivity | `phase6_risk_policy/` |
