# IDS-LLM-Reproducibility

This repository contains the reproducibility package for the paper:

**An Explainable AI and LLM Framework for Evidence-Grounded Intrusion Detection and Risk-Aware Incident Reporting**

The primary experiment uses CIC-IDS2017, Random Forest classification, per-instance SHAP evidence, transparent risk scoring, and evidence-constrained LLM reporting. Independent cross-dataset validation was subsequently conducted on UNSW-NB15.

## Versions

- `v1.0-paper-submission`: the package as submitted. Its figures are in `figures/` and its tables in `artifacts/results/`.
- `v4.0-revision`: the package for the revised manuscript. It adds the revision analyses listed below and the revised paper's figures, tables and supporting scripts in `revision_manuscript/` (see `revision_manuscript/README.md`).

## Main components

- CIC-IDS2017 preprocessing and split configuration
- Seven-model IDS classifier comparison
- Random Forest IDS model
- Decision Tree baseline reproduction
- Attack-stage mapping
- Risk-score and response-action policy
- Per-instance SHAP evidence extraction
- Evidence-constrained LLM prompt construction
- LLM incident-report generation
- Factual-consistency and hallucination checks
- DT-vs-RF uncertainty utility analysis

## Reproducibility

The key fixed seed is `42`.

The main notebook is located at:

`notebooks/Test.ipynb`

Configuration files are located at:

- `configs/main_config.yaml`
- `configs/risk_policy.yaml`

The raw CIC-IDS2017 dataset is not redistributed in this repository. It should be downloaded from the Canadian Institute for Cybersecurity.

## Independent UNSW-NB15 validation

An independent external validation of the framework was performed
using UNSW-NB15.

The reproducibility artifacts are available under:

`datasets/unsw_nb15/`

The validation includes:

- official and leakage-controlled evaluation protocols;
- a class-balanced 300-event reporting population;
- A0-A4 report-generation ablation;
- Qwen2.5-1.5B-Instruct reports;
- local TreeSHAP evidence;
- paired statistical testing;
- an evidence-contract verifier;
- manuscript tables and 1200-DPI figures;
- SHA-256 integrity checks.

See:

`CROSS_DATASET_VALIDATION.md`

## Revision analyses (`v4.0-revision`)

| Analysis | Folder |
|---|---|
| Strict factual-consistency check of the A0–A4 reports | `datasets/unsw_nb15/strict_factual/` |
| Leakage-controlled CIC-IDS2017 protocols | `datasets/cicids2017/phase2_leakage/` |
| Confidence calibration and review routing | `datasets/cicids2017/phase3_calibration/`, `datasets/unsw_nb15/phase3_calibration/` |
| CIC-IDS2017 report ablation on correct and misclassified events | `datasets/cicids2017/phase4_reports/` |
| Claim-level semantic faithfulness (NLI models and human labels) | `phase5_semantic_faithfulness/` |
| Risk-policy and stage-mapping justification and sensitivity | `phase6_risk_policy/` |
| Figures, tables and supporting scripts of the revised manuscript | `revision_manuscript/` |
