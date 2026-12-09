# Use case

A telecom company wants to predict which customers will leave. Train and compare ensemble models on a business-style churn dataset. Generate the data in code (at least 5,000 rows, mixed numeric and categorical features such as tenure, monthly charge, contract type, support calls).

# Your solution must have

A fair setup: one train/test split (or cross-validation), the same features for all models and a fixed random seed.

At least 4 models: Random Forest, XGBoost, LightGBM and CatBoost (CatBoost may be replaced by Gradient Boosting if it cannot be installed, with a note).

A comparison table with accuracy, F1 and ROC-AUC plus training time for each model.
Feature importance for the best model, shown as a chart with a business interpretation of the top 3 drivers.

Light hyperparameter tuning for at least one model (a small grid or random search) with before and after scores.

A README with how to run, your final model choice and a sample output.

# Customer Churn Model Showdown: Random Forest vs XGBoost vs LightGBM vs CatBoost

A telecom wants to know which customers will leave. This project generates a business-style churn dataset (8,000 customers,
7 numeric + 6 categorical features), trains four ensemble models under identical conditions, tunes them lightly, picks a final
model without peeking at the test set, and explains the top churn drivers in plain language.

## How to run

```bash
pip install -r requirements.txt
python main.py                          # 8,000 customers, seed 42
python main.py --rows 12000 --n-iter 20 # optional: bigger data / more tuning candidates (minimum 5,000 rows)
```

Python 3.10+. Runs in a minute or two on a single CPU core. Writes `outputs/results.csv`, `model_comparison.png`,
`roc_curves.png` and `feature_importance.png`. If `catboost` cannot be installed the code substitutes scikit-learn's
`GradientBoostingClassifier` and prints a note (allowed by the brief). In this run the real CatBoost was used.

## Project structure

| File                | Purpose                                                                                                            |
| ------------------- | ------------------------------------------------------------------------------------------------------------------ |
| `data.py`           | Churn data generator (tenure, monthly charge, contract type, support calls, ...), validation, the one shared split |
| `models.py`         | The four models as pipelines, a scikit-learn wrapper for CatBoost, small tuning search spaces                      |
| `evaluation.py`     | Timed training, metrics, cross-validation, random search, permutation importance, driver descriptions              |
| `main.py`           | Runs the whole experiment and writes the report and charts                                                         |
| `sample_output.txt` | Output of one full run                                                                                             |

## Fair setup

- One stratified 75/25 split (seed 42), the same 13 raw features and the same rows for all models, with the seed fixed everywhere.
- Random Forest, XGBoost and LightGBM share the same preprocessing (median imputation, one-hot encoding). CatBoost gets the same columns but keeps
  the categories as text, because handling them natively is its main feature. This is the only difference and it is deliberate.
- Each model is a `Pipeline` that accepts the raw table, so permutation importance works on business columns, not on one-hot fragments.
- The test set is used once per model to report scores. Tuning and the final model choice use cross-validation on the training split only.
- `CatBoostSK` is a thin wrapper because recent scikit-learn versions cannot `clone` the raw CatBoost estimator, which breaks cross-validation and random search.

## Results (default settings, test set; majority-class accuracy would be about 65%)

| Model         | Accuracy | F1    | ROC-AUC | Train time (s) | 5-fold CV AUC   |
| ------------- | -------- | ----- | ------- | -------------- | --------------- |
| Random Forest | 0.777    | 0.672 | 0.847   | 1.40           | 0.861 +/- 0.011 |
| XGBoost       | 0.783    | 0.683 | 0.844   | 0.27           | 0.854 +/- 0.010 |
| CatBoost      | 0.773    | 0.668 | 0.844   | 1.65           | 0.859 +/- 0.010 |
| LightGBM      | 0.766    | 0.657 | 0.835   | 0.21           | 0.845 +/- 0.009 |

**Out of the box the four models are very close.** The AUC gap (0.835 to 0.847) is about the same size as the fold-to-fold spread (about 0.01),
so no model is clearly best before tuning. Timing is from a single CPU core and will differ on your machine.

## Light hyperparameter tuning (RandomizedSearchCV, 12 candidates, 3-fold CV, training data only)

| Model         | Test AUC before | Test AUC after | Change | F1 before | F1 after |
| ------------- | --------------- | -------------- | ------ | --------- | -------- |
| Random Forest | 0.8469          | 0.8496         | +0.003 | 0.672     | 0.672    |
| XGBoost       | 0.8438          | 0.8529         | +0.009 | 0.683     | 0.674    |
| LightGBM      | 0.8349          | 0.8526         | +0.018 | 0.657     | 0.679    |
| CatBoost      | 0.8438          | 0.8540         | +0.010 | 0.668     | 0.688    |

Tuning helps the three boosting models and barely moves Random Forest. The winning settings are shallower and more regularised (XGBoost depth 2,
LightGBM 7 leaves), which suggests the default boosters overfit slightly. After tuning, all four reach about 0.85 AUC. Cross-validated AUC rose as well (for example
XGBoost 0.854 -> 0.867), so the gain is not only a lucky test split. F1 at the 0.5 threshold is noisier and did not improve for XGBoost.

## Final model: tuned XGBoost

Chosen by the highest cross-validated ROC-AUC on the training data (0.8667), not by test score. CatBoost (0.8660) and LightGBM (0.8648) are statistically tied with it, so the choice rests on practical points:
XGBoost trains in under 0.1 s (CatBoost about 1.3 s), is simple to deploy, and its test scores are as good as any (accuracy 0.778, F1 0.674, ROC-AUC 0.853). If the business
prefers fewer preprocessing steps, tuned CatBoost is an equally good alternative.

## What drives churn (permutation importance, final model, test set)

See `outputs/feature_importance.png`. The top 3 drivers and what the business should do about them:

1. **Contract type.** Month-to-month customers churn at 56%, one-year at 13%, two-year at 5%. Offer discounts or perks to move month-to-month customers onto annual contracts.
2. **Tenure.** Churn is 66% among customers in their first ~8 months and 6% among those beyond 38 months. The first months are the danger zone, so invest in onboarding and early check-in calls.
3. **Support calls in the last 6 months.** Churn rises from 30% (0-1 calls) to 53% (3+ calls). Treat repeated calls as an early-warning flag and trigger proactive follow-up.

Permutation importance shows what the model relies on, not what causes churn, and this is generated data with built-in relationships, so confirm any action with an A/B test before rollout.

## Validation and error handling

`--rows` below 5,000 raises a clear error. The data validator checks the required columns, a 0/1 target without gaps, no duplicate customer ids, and a plausible churn rate. `main` asserts that
train and test use identical feature columns, and missing optional libraries are reported with a note instead of failing silently. Any failure prints `FAILED: <reason>` and exits with code 1.

## Sample output (`python main.py`)

```
======== 1. Data and fair setup ========
8,000 customers, 7 numeric + 6 categorical features, churn rate 35.2%
ONE stratified split (seed 42): train 6,000 / test 2,000; churn train 35.2% test 35.1%; identical features for every model

======== 2. Model comparison (default settings, test set) ========
               accuracy      f1  roc_auc  precision  recall  train_s  predict_s  cv_auc  cv_auc_std
Random Forest    0.7765  0.6716   0.8469     0.6945  0.6501   1.3576     0.0792  0.8607      0.0111
XGBoost          0.7825  0.6832   0.8438     0.7000  0.6671   0.1917     0.0149  0.8537      0.0099
CatBoost         0.7730  0.6676   0.8438     0.6878  0.6486   1.7347     0.0090  0.8589      0.0095
LightGBM         0.7655  0.6569   0.8349     0.6762  0.6387   0.2161     0.0372  0.8452      0.0089

======== 3. Light hyperparameter tuning (RandomizedSearchCV, 12 candidates, 3-fold CV on TRAIN only) ========
Random Forest: best params {min_samples_leaf=10, max_features=sqrt, max_depth=16}
XGBoost: best params {subsample=0.7, n_estimators=150, min_child_weight=10, max_depth=2, learning_rate=0.05}
LightGBM: best params {reg_lambda=0.0, num_leaves=7, n_estimators=300, min_child_samples=20, learning_rate=0.03}
CatBoost: best params {learning_rate=0.03, l2_leaf_reg=1, depth=4}

Before vs after tuning (test set):
               AUC_before(test)  AUC_after(test)  F1_before  F1_after  CV_AUC_after  train_s_after  AUC_change
Random Forest            0.8469           0.8496     0.6716    0.6716        0.8623         1.1026      0.0027
XGBoost                  0.8438           0.8529     0.6832    0.6740        0.8667         0.1382      0.0091
LightGBM                 0.8349           0.8526     0.6569    0.6793        0.8648         0.1218      0.0177
CatBoost                 0.8438           0.8540     0.6676    0.6876        0.8660         1.2591      0.0102

======== 4. Final model choice (picked by cross-validated AUC on TRAIN, not by test score) ========
CV ROC-AUC of every candidate:
  XGBoost          tuned    0.8667
  CatBoost         tuned    0.8660
  LightGBM         tuned    0.8648
  Random Forest    tuned    0.8623
  Random Forest    default  0.8607
  CatBoost         default  0.8589
  XGBoost          default  0.8537
  LightGBM         default  0.8452

FINAL MODEL: XGBoost (tuned); test accuracy 0.778, F1 0.674, ROC-AUC 0.853

======== 5. Feature importance for the final model (permutation, test set) ========
          feature  importance    std
    contract_type      0.1150 0.0054
    tenure_months      0.0973 0.0071
 support_calls_6m      0.0204 0.0027
 internet_service      0.0104 0.0023
   monthly_charge      0.0089 0.0031
late_payments_12m      0.0031 0.0014
     tech_support      0.0010 0.0003
     num_services      0.0004 0.0003

Top 3 drivers in plain language (from the data):
 1. contract_type: churn by contract_type -> Month-to-month: 56%, One year: 13%, Two year: 5% (overall 35%)
 2. tenure_months: churn goes from 66% in the lowest quartile of tenure_months (0.999, 8.0] to 6% in the highest quartile (38.0, 72.0] (overall 35%)
 3. support_calls_6m: churn goes from 30% in the lowest quartile of support_calls_6m (-0.001, 1.0] to 53% in the highest quartile (2.0, 8.0] (overall 35%)

Saved outputs/results.csv, model_comparison.png, roc_curves.png, feature_importance.png
```
