# Phase 2: Leakage-controlled evaluation of CIC-IDS2017

Responds to **Reviewer 1, point 1**, and supplies evidence for **Reviewer 1, point 7**.

`Phase2_Leakage_Controlled_CICIDS2017.ipynb` reuses the submitted pipeline unchanged:
- the same 8 MachineLearningCVE CSVs;
- at most 50,000 rows per file (`random_state=42`);
- the same 78 features;
- the same Random Forest (150 trees, `max_depth=20`, `balanced_subsample`, seed 42).

It then evaluates that detector under the seven protocols below. The run used Python 3.13, scikit-learn 1.6.1 and pandas 2.2.3. The SHA-256 hashes of the input files are in `results/manifest.json`.

The original split reproduces the submitted results: accuracy 0.9952 and macro-F1 0.7423.

## Protocols

| Protocol | Definition |
|---|---|
| A | Submitted split. Imputation and clipping are fitted on all rows, as in the original code |
| A-trainfit | Same split; imputation and clipping are fitted on the training set only |
| B | Same split, with these rules (identical to UNSW-NB15 Protocol B): exact duplicates (features + label) are removed within each partition; test rows whose feature vector occurs in training are removed; preprocessing is fitted on training only |
| B-near | As B, but feature vectors are rounded to 3 significant figures before matching |
| C | Within each day file and class, the earliest 80% of flows (by file order) train and the latest 20% test. The B cleaning is then applied |
| B-noport | As B, without `Destination Port` |
| D | As B, keeping every flow of classes with fewer than 2,000 flows in the full dataset: Bot, Heartbleed, Infiltration and the three Web Attacks |

Macro-F1 uses scikit-learn's default: the labels present in the true or predicted classes, which is the same definition as the submission. The 95% CIs come from a stratified bootstrap with 1,000 resamples.

## Leakage audit of the submitted split

- **Exact matches.** 5,428 of 80,000 test flows (6.8%) have a feature vector identical to a training flow.
- **Near matches.** 8,887 test flows (11.1%) match at 3 significant figures.
- **Classes with the most overlap.** SSH-Patator 42%, DoS Hulk 24%, PortScan 21% (40% near) and FTP-Patator 17%. None of the rare classes overlaps.
- **Conflicting labels.** 31 feature patterns occur with more than one label.

| Test subset | Events | Accuracy | Macro-F1 |
|---|---|---|---|
| Seen in training (exact match) | 5,428 | 0.9982 | 0.9990 |
| Not seen in training | 74,572 | 0.9950 | 0.7414 |

The unseen subset scores almost exactly the full test set (0.9952 / 0.7423). The overlap therefore had very little effect on the headline results.

## Results

| Protocol | Train | Test | Accuracy [95% CI] | Macro-F1 [95% CI] | Δ accuracy vs A | Δ macro-F1 vs A |
|---|---|---|---|---|---|---|
| A (submitted) | 320,000 | 80,000 | 0.9952 [0.9948, 0.9957] | 0.7423 [0.7296, 0.7552] | | |
| A-trainfit | 320,000 | 80,000 | 0.9951 [0.9946, 0.9956] | 0.7415 [0.7291, 0.7546] | −0.0001 | −0.0008 |
| **B (leakage-controlled)** | 305,135 | 74,266 | **0.9946 [0.9940, 0.9951]** | **0.7374 [0.7248, 0.7500]** | −0.0006 | −0.0048 |
| B-near | 295,266 | 70,657 | 0.9932 [0.9926, 0.9937] | 0.7346 [0.7218, 0.7471] | −0.0021 | −0.0077 |
| C (order-block) | 305,355 | 74,046 | 0.9848 [0.9840, 0.9856] | 0.7358 [0.7224, 0.7482] | −0.0105 | −0.0065 |
| B-noport | 305,135 | 74,266 | 0.9917 [0.9911, 0.9924] | 0.7243 [0.7115, 0.7376] | −0.0035 | −0.0180 |
| D (rare-complete) | 307,501 | 74,895 | 0.9921 [0.9915, 0.9927] | 0.8721 [0.8355, 0.9023] | † | † |

† D has a different class composition (it includes Heartbleed and has more rare-class events), so its macro-F1 is not directly comparable with A.

**Paired comparison on the same events** (`paired_A_vs_B_model_on_B_test.csv`). Both models were scored on the 74,266 leakage-controlled test flows.
- Accuracy: A-model 0.99499, B-model 0.99460. The A-model alone is correct on 37 flows and the B-model alone on 8 (exact McNemar p < 0.001), a difference of 0.04 percentage points.
- Macro-F1: B − A = −0.0039, 95% CI [−0.0096, 0.0005]. The difference is not significant.

## Findings

1. **Performance is stable under leakage control.** Removing duplicates and cross-partition overlaps, and fitting preprocessing on the training set only, changes accuracy by −0.06 percentage points and macro-F1 by −0.005. The confidence intervals overlap. The preprocessing leakage in the original code had a negligible effect (Δ macro-F1 −0.0008).
2. **Separating flows in time costs more.** Under the order-block split, accuracy falls by 1.05 percentage points and the CIs no longer overlap with A. The losses are concentrated in a few classes whose behaviour changes during the attack run:
   - DoS Hulk recall drops from 0.999 to 0.786;
   - DoS slowloris recall drops from 0.988 to 0.692;
   - Bot recall drops from 0.929 to 0.747, and Bot precision from 0.28 to 0.15.

   This is a genuine limitation for the paper. It assumes that file order is approximately chronological, which could not be checked because MachineLearningCVE has no timestamps.
3. **Destination Port is not the only signal.** Without it, macro-F1 drops by 0.018 and accuracy by 0.35 percentage points. The largest per-class loss is SSH-Patator recall (0.974 to 0.922).
4. **The rare-class failures partly reflect the sample size.** With all rare flows kept (D):
   - Infiltration: 6 of 7 detected (recall 0.86, CI 0.49–0.97);
   - SQL Injection: 1 of 4;
   - XSS recall 0.51;
   - Web Brute Force recall 0.65;
   - Bot recall 0.99, but precision only 0.56.

   Web-attack classes and Bot precision remain weak even with complete data.
