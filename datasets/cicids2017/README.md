# CIC-IDS2017: revision analyses

The **submitted** CIC-IDS2017 pipeline and its artefacts remain at the
repository root, unchanged and frozen at tag `v1.0-paper-submission`:

- `notebooks/Test.ipynb` (pipeline)
- `artifacts/` (model, preprocessing, risk policy, evidence, prompts, reports, result tables)
- `figures/`
- `configs/`

This folder holds the analyses added for the **revision**:

| Folder | Content | Reviewer point |
|---|---|---|
| `phase2_leakage/` | Leakage audit of the original split and leakage-controlled, near-duplicate, order-block, no-port and rare-complete evaluation protocols | Reviewer 1, point 1 (and point 7) |
| `phase3_calibration/` | Cross-fitted calibration of detector confidence (temperature scaling, top-label and per-class isotonic) and its effect on review routing | Reviewer 1, point 8 |
| `phase4_reports/` | A0–A4 report ablation (and the submitted CIC prompt) on 150 correct and 150 misclassified detections, with strict factual-consistency checks | Reviewer 1, point 3; Reviewer 2, point 1 |

The UNSW-NB15 external validation and its revision analyses are in
`datasets/unsw_nb15/`.
