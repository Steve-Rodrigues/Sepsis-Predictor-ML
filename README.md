# Sepsis Early-Warning Model

A machine learning model that predicts whether an ICU patient is about to develop sepsis, using the vitals and lab results recorded each hour of their stay. The aim is to raise an alarm **before** onset, when treatment helps most, without burying clinicians in false alarms.

The final model is a random forest that warns of sepsis up to 12 hours before onset. On held-out patients it beats SIRS, the bedside screening rule clinicians use today, on every metric that was measured.

## Results (held-out test set: 8,068 patients)

| Method | ROC AUC | Avg. precision | Septic patients warned 1–12 h early | False alarm rate (non-septic patients) |
|---|---|---|---|---|
| **Random forest (temporal features)** | **0.849** | **0.133** | **78%** | **30%** |
| Random forest (current hour only) | 0.812 | 0.109 | 87% | 49% |
| SIRS ≥ 2 (clinical rule) | 0.634 | 0.029 | 75% | 73% |
| Dummy (always predicts the base rate) | 0.500 | 0.018 | 100% | 100% |

- The model warns about the same share of septic patients as SIRS (78% vs. 75%), with **less than half the false alarms** (30% vs. 73%). The median warning comes 12 hours before onset.
- Average precision is **4.6× higher than SIRS**. That matters because only 1.8% of hourly rows are septic.
- Adding each patient's recent history (the temporal features) raised ROC AUC from 0.81 to 0.85 and cut false alarms from 49% to 30%.

![Random forest vs SIRS on the test set](test_rf_vs_sirs.png)

## Data

The data comes from the [PhysioNet / Computing in Cardiology Challenge 2019](https://physionet.org/content/challenge-2019/) (training sets A and B):

- 40,336 ICU patients and 1.55M hourly rows, with one `.psv` file per patient
- Each row holds vital signs (heart rate, blood pressure, temperature, respiratory rate and more), lab results, demographics, and `SepsisLabel`
- PhysioNet sets `SepsisLabel` 6 hours **before** clinical onset, so the evaluation shifts it back to recover the true onset hour
- Very sparse: most labs are missing in more than 90% of hours

The raw data isn't in this repo (see [How to run](#how-to-run)).

## Approach

**Leak-free splitting.** Train and test sets are split **by patient**, stratified on whether the patient ever became septic, so no patient's hours appear on both sides. Model selection uses 5-fold `StratifiedGroupKFold`, grouped by patient. The alert threshold is chosen on training data only, before the test set is touched.

**Cleaning.** Physiologically impossible values (such as a 400 bpm heart rate) are set to missing, and columns that are missing almost all the time are dropped.

**Temporal features (88 in total).** Every feature uses only data available up to that hour, so the model never sees the future:
- Hours since each key lab was drawn, which turns missing values into useful information
- Changes in vital signs over the last 5, 10 and 15 hours, plus 6-hour rolling minimums and maximums
- How far each vital is from the patient's own running median so far
- A partial SOFA (organ failure) score, covering 4 of the 6 organ systems in the data, plus its 24-hour change and its change since admission

**Models.** Dummy, SIRS and logistic regression serve as baselines. Histogram gradient boosting and a random forest were both tuned with grid search, scored on average precision. The random forest won in cross-validation and became the final model.

**Evaluation built for early warning.** ROC AUC alone doesn't show whether alarms come in time to help, so `evaluation.py` scores each model **per patient**:
- `early_alarm_percentage`: septic patients with an alarm 1–12 hours before onset
- `timely_alarm_percentage`: septic patients alarmed between 12 hours before and 3 hours after onset (the PhysioNet challenge window)
- `fpr`: non-septic patients who received any false alarm
- `median_hours_early`: how far ahead of onset the first alarm usually comes

These are reported across thresholds for 50–90% recall, so the trade-off between catching patients and false alarms is visible.

![Current-only vs temporal random forest](tradeoff_current_vs_temporal.png)

## Repository layout

| File | What it is |
|---|---|
| `eda_cleaning.ipynb` | Loads the raw data, splits by patient, explores the data and builds the features |
| `modeling.ipynb` | Baselines, model training, tuning, threshold selection and final test results |
| `sepsis_notebook.ipynb` | The original all-in-one working notebook, kept for history |
| `cleaning.py` | Loading, patient split, cleaning and temporal feature functions |
| `evaluation.py` | Early-alarm metrics, threshold sweep and plotting helpers |
| `*_grid_results.pkl` | Saved grid search results, so tuning doesn't have to rerun |
| `probas_rf_temporal.npy`, `probs_rf_current.npy` | Saved cross-validated probabilities for the comparison plots |
| `final_patient_level_table.csv` | Final patient-level comparison table |
| `*.png` | Result plots (test comparison, trade-off curve, confusion matrices, feature importance) |

## How to run

1. Install Python 3.11+ and the libraries:
   ```
   pip install pandas numpy scikit-learn matplotlib jupyter
   ```
2. Download training sets A and B from the [PhysioNet 2019 challenge](https://physionet.org/content/challenge-2019/) and place them so the folders are `training/training_setA/` and `training/training_setB/`.
3. Run `eda_cleaning.ipynb`. The first run reads all ~40k patient files once and caches them as `sepsis_df`.
4. Run `modeling.ipynb`. The quick-run guide at the top lists only the cells needed for the final tables. Grid searches load from the saved `.pkl` files; delete those files to retune.

## Limitations

- The data comes from only two hospital systems and hasn't been validated anywhere else.
- Time in the ICU (`ICULOS`) is by far the strongest feature. This is a known quirk of this dataset (septic patients tend to stay longer), so some of the signal reflects length of stay rather than physiology.
- The SOFA score is partial, because the data doesn't include the neurological (GCS) and full respiratory components.
- A 30% false alarm rate per patient is still high for a real deployment. The threshold sweep shows how to trade recall for fewer alarms.
