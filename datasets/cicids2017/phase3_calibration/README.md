# Phase 3: Calibration of detector confidence

Responds to **Reviewer 1, point 8**. The submission used the raw maximum Random Forest probability as "confidence" for two things: the risk score and a fixed 0.70 human-review threshold. The reviewer asked for this confidence to be calibrated, or for its use to be justified.

The same analysis is applied to both datasets. Results for both are in `results/table_calibration_main.csv`, which is identical in `datasets/cicids2017/phase3_calibration/` and `datasets/unsw_nb15/phase3_calibration/`.

## Method

`calibration_analysis.py` uses the saved test-set probabilities. Nothing is retrained.

- **Cross-fitting.** Calibration maps are fitted and evaluated with 5 repeats of stratified 2-fold cross-fitting. Each event's calibrated confidence therefore comes from a calibrator that never saw that event.
- **Data-selected thresholds.** Review thresholds chosen from data are selected on the calibration half and evaluated on the other half.
- **Metrics.** They follow the submitted notebooks: top-label ECE with 15 equal-width bins, multiclass Brier score, log loss (probabilities clipped at 1e-7), error-detection AUROC and routing at 0.70.

| Method | Description |
|---|---|
| `raw` | Maximum predicted probability, as submitted |
| `temperature` | Temperature scaling of log-probabilities (Guo et al., 2017) |
| `toplabel_iso` | Isotonic map from top-label confidence to the probability of being correct (Kumar et al., 2019) |
| `toplabel_iso_c` | As above, fitted separately for each predicted class; classes with fewer than 50 events use the pooled map (Gupta and Ramdas, 2022) |
| `ovr_isotonic` | One-vs-rest isotonic for each class, renormalised (Zadrozny and Elkan, 2002). It can change the predicted class, so it is reported but not adopted |

The top-label methods do not change the predicted class, so accuracy and the evidence bundles are unaffected.

`deployment_calibrators.json` holds each calibrator fitted on the whole held-out set, for use in later phases.

## Main results (means over 5 repeats)

| Dataset / protocol | Method | ECE | Brier | Error AUROC | Review at 0.70 | Errors caught at 0.70 | Accuracy of auto-handled events at 0.70 | Review needed for 95% auto-handled accuracy |
|---|---|---|---|---|---|---|---|---|
| UNSW-NB15 official (A) | raw | 0.113 | 0.364 | 0.923 | 32.8% | 76.6% | 0.889 | 40.1% |
| | temperature (T = 1.26) | 0.092 | 0.347 | 0.921 | 39.8% | 89.6% | 0.945 | 40.5% |
| | top-label isotonic | 0.003 | 0.307 | 0.924 | 43.8% | 95.6% | 0.975 | 40.7% |
| | **per-class top-label isotonic** | **0.002** | **0.256** | **0.961** | 39.7% | **96.6%** | **0.982** | **34.8%** |
| UNSW-NB15 conservative (B) | raw | 0.121 | 0.384 | 0.882 | 35.4% | 72.8% | 0.860 | 46.1% |
| | temperature (T = 1.20) | 0.094 | 0.369 | 0.881 | 43.4% | 87.4% | 0.926 | 46.3% |
| | top-label isotonic | 0.002 | 0.317 | 0.884 | 49.3% | 95.2% | 0.968 | 46.6% |
| | **per-class top-label isotonic** | **0.004** | **0.255** | **0.939** | 43.0% | **95.3%** | **0.972** | **39.2%** |
| CIC-IDS2017 leakage-controlled (B) | raw | 0.0058 | 0.0087 | 0.980 | 0.90% | 61.4% | 0.9979 | n/a † |
| | temperature (T = 0.73) | 0.0017 | 0.0080 | 0.980 | 0.66% | 51.3% | 0.9974 | |
| | top-label isotonic | 0.0006 | 0.0080 | 0.980 | 0.74% | 52.5% | 0.9974 | |
| | **per-class top-label isotonic** | **0.0007** | **0.0043** | **0.984** | **0.56%** | **75.4%** | **0.9987** | |

† CIC-IDS2017 accuracy already exceeds 95%, so no review is needed to reach that target. For catching 80% of errors, raw confidence needs 1.82% of events reviewed and per-class calibration needs 0.64%.

The raw UNSW-NB15 numbers reproduce the submission exactly: ECE 0.113 and 0.121; review 32.8% and 35.4%; errors caught 76.6% and 72.8%; accuracy of auto-handled events 0.889 and 0.860.

## Findings

1. **The reviewer was right about UNSW-NB15.** Raw confidence is miscalibrated there (ECE 0.113–0.121). Temperature scaling helps only a little (0.092–0.094). Isotonic calibration of the top-label confidence brings ECE down to about 0.002–0.004.
2. **The miscalibration is concentrated in one predicted class per dataset.**
   - UNSW-NB15: **Fuzzers** predictions have mean confidence 0.645 but precision 0.25.
   - CIC-IDS2017: **Bot** predictions have mean confidence 0.716 but precision 0.28.

   Global methods (temperature scaling, pooled isotonic) cannot correct a single class: on CIC-IDS2017 they raise Bot confidence further. Per-class top-label calibration brings both classes to their precision (0.25 and 0.29).
3. **Per-class calibration makes routing more efficient, but it cannot fix a weak detector.**
   - On UNSW-NB15, reaching 95% accuracy on auto-handled events needs 34.8% review instead of 40.1% (official), and 39.2% instead of 46.1% (conservative). That is 13–15% fewer reviews at the same safety level.
   - Error-detection AUROC rises from 0.923 to 0.961 (official) and from 0.882 to 0.939 (conservative).
   - The review load stays high, because detector accuracy on UNSW-NB15 is only 0.67–0.68. **This cost must be reported.**
4. **On CIC-IDS2017, calibration mainly improves the Bot predictions,** which are the ones that trigger "Block Source IP". Per-class calibration routes 221 of the 234 benign→Bot errors to review (raw confidence: 159). Overall it reviews fewer events (0.56% vs 0.90%) while catching more errors (75% vs 61%).
5. **One-vs-rest isotonic changes predictions and raises accuracy** (UNSW-NB15 0.68 → 0.82; CIC-IDS2017 0.9946 → 0.9972). It does this by re-weighting the decision using labelled held-out data, so it amounts to adapting the detector to the test distribution. It is not used for confidence.

## Limitation

The calibrators are fitted on held-out events drawn from the same distribution as the evaluation events. The UNSW-NB15 official partition has a known train/test distribution shift. A calibrator fitted on data from the training distribution and deployed under shift would be less well calibrated than reported here. Calibration therefore has to be refitted on recent, labelled, deployment-domain data, and this is stated in the paper.

## How to run

```
pip install numpy pandas scipy scikit-learn
# CIC-IDS2017 (from datasets/cicids2017/phase3_calibration/)
python calibration_analysis.py --dataset cic --pred ../phase2_leakage/results/predictions/test_predictions_B.csv.gz --name CIC_B_leakage_controlled --out results --focus Bot
python calibration_analysis.py --dataset cic --pred ../phase2_leakage/results/predictions/test_predictions_A.csv.gz --name CIC_A_submitted_split --out results --focus Bot
# UNSW-NB15 (from datasets/unsw_nb15/phase3_calibration/)
python calibration_analysis.py --dataset unsw --unsw-dir inputs --unsw-protocol official --name UNSW_A_official --out results --focus Fuzzers
python calibration_analysis.py --dataset unsw --unsw-dir inputs --unsw-protocol conservative --name UNSW_B_conservative --out results --focus Fuzzers
```

The UNSW-NB15 `inputs/` folder holds the saved test labels, predictions and probabilities from the master notebook (Protocol A and Protocol B). The raw dataset is not redistributed.

## Output files (for each dataset and protocol)

| File | Content |
|---|---|
| `calibration_summary.csv` | All metrics for each method (mean, minimum and maximum over the 5 repeats) |
| `calibration_summary_by_repeat.csv` | The same, per repeat |
| `selected_thresholds_out_of_fold.csv` | Thresholds selected for target auto-handled accuracy (0.95 / 0.99 / 0.999) or error capture (0.80 / 0.90), evaluated out of fold |
| `routing_sweep.csv` | Review fraction, errors caught and accuracy of auto-handled events at thresholds 0.50–0.99 |
| `reliability_bins.csv` | Reliability-diagram data |
| `per_predicted_class.csv` | Precision vs mean confidence for each predicted class, and errors routed at 0.70 |
| `deployment_calibrators.json` | Fitted calibrator parameters |
