# Use case

A payments company wants to flag fraudulent transactions, but only about 2% of transactions are fraud. Build baseline models and show how class imbalance changes the results. Generate the dataset in code with make_classification (weights about 98/2, at least 5,000 rows).

# Your solution must have

A baseline logistic regression and a decision tree trained on the imbalanced data, with accuracy shown to prove why accuracy is misleading.

Feature selection with at least 2 techniques (for example a filter such as mutual information or SelectKBest, and a model-based one such as L1 or tree importance), with the selected features listed.

SMOTE (imbalanced-learn) applied to the training split only, and models retrained on the resampled data.

A comparison table of before and after SMOTE with precision, recall and F1 for the fraud class, plus a confusion matrix for each.

A regression part: a linear regression on a generated numeric target with coefficients interpreted in comments.

A README with how to run, your conclusion on which model you would choose and why.

# Fraud Detection Baselines on Imbalanced Data

Fraud is only ~2% of transactions. This project builds Logistic Regression and Decision Tree baselines, shows why accuracy is
misleading, selects features with three techniques, applies SMOTE to the training split only, compares before/after with
fraud-class precision, recall, F1 and confusion matrices, adds a linear-regression part, and ends with a recommendation.

## How to run

```bash
pip install -r requirements.txt
python main.py                                   # 20,000 rows, seed 42, about 1 minute
python main.py --rows 10000 --seed 7             # optional (minimum 5,000 rows)
python main.py --fn-cost 200 --fp-cost 5         # optional: change the illustrative cost assumptions
```

Python 3.10+, scikit-learn 1.3+ (tested on 1.9), imbalanced-learn 0.11+. It writes `outputs/results.csv`,
`outputs/confusion_matrices.png` (all 12 matrices) and `outputs/pr_curves.png`.

## Project structure

| File                 | Purpose                                                                                                  |
| -------------------- | -------------------------------------------------------------------------------------------------------- |
| `data.py`            | `make_classification` with weights 98/2, validation (rows >= 5,000, fraud rate 1-3%), stratified split   |
| `selection.py`       | `VoteSelector`: mutual information + L1 logistic + random-forest importance, majority vote               |
| `modeling.py`        | Pipelines (scaler, selector, SMOTE, model), metrics, threshold tuning, experiment grid                   |
| `regression_part.py` | Linear regression on a generated numeric target, coefficient table, confidence intervals, interpretation |
| `main.py`            | Runs everything and prints the report                                                                    |
| `sample_output.txt`  | Output of one full run                                                                                   |

## What was done

1. **Accuracy is misleading.** A "model" that never flags fraud scores 97.72% accuracy with 0% recall. The real baselines look just as
   good (about 98.1% accuracy) while catching only about a quarter of the frauds, which is why every comparison uses fraud-class
   precision, recall and F1 plus the confusion matrix.
2. **Feature selection (3 techniques, fitted on training data only).** Mutual information (filter, `SelectKBest`), L1 logistic regression
   (embedded, linear) and random-forest importance (embedded, non-linear). A feature is kept if at least 2 of 3 choose it. Selected 9 of 20:
   `v01, v02, v03, v05, v07, v08, v09, v10, v14`. Because `shuffle=False`, the truth is known: it kept 4 of 6 informative features, all 4 redundant
   mixes and 1 of 10 noise features. It missed `v04` and `v06`, which are weak on their own. The selector is a pipeline step, so it is refit inside every
   cross-validation fold.
3. **SMOTE on the training split only.** Training frauds go from 342 to 14,658 (14,316 synthetic) while the test set keeps its original
   4,886 legit / 114 fraud. SMOTE sits inside an `imblearn` pipeline, which only runs it during `fit`, so validation folds and the test set are never resampled.
4. **Before/after comparison** (fraud class, test set, default 0.5 threshold; setup B = selected features, imbalanced; C = same plus SMOTE):

| Model               | Setup          | Accuracy | Precision | Recall | F1    | TN   | FP  | FN  | TP  |
| ------------------- | -------------- | -------- | --------- | ------ | ----- | ---- | --- | --- | --- |
| Logistic Regression | B before SMOTE | 0.982    | 0.867     | 0.228  | 0.361 | 4882 | 4   | 88  | 26  |
| Logistic Regression | C after SMOTE  | 0.812    | 0.085     | 0.746  | 0.153 | 3973 | 913 | 29  | 85  |
| Decision Tree       | B before SMOTE | 0.981    | 0.781     | 0.219  | 0.342 | 4879 | 7   | 89  | 25  |
| Decision Tree       | C after SMOTE  | 0.821    | 0.094     | 0.789  | 0.167 | 4014 | 872 | 24  | 90  |

The full table (all setups, PR-AUC, cross-validated F1) is in the sample output. 5. **Extras beyond the minimum:** `class_weight="balanced"` as an alternative to SMOTE, threshold tuning chosen on out-of-fold _training_ predictions
(F1-tuned and cost-tuned), PR curves, 5-fold cross-validated F1 for every setup, and an expected-cost comparison. 6. **Regression part.** `LinearRegression` on a `make_regression` target (R2 0.963 on test). Coefficients are explained in the code comments and printed
with 95% confidence intervals: the three main drivers recover their true values almost exactly, and the two noise features have estimates near 0 with
intervals that include 0.

## Conclusion: which model would I choose?

**Logistic Regression on the selected features, with the decision threshold tuned on training data to the business cost, not SMOTE.**

- **SMOTE changes the trade-off rather than improving the model.** At the default threshold it triples recall (23% to 75%) but flags 913 legitimate transactions
  (precision 8.5%) and F1 falls from 0.36 to 0.15. `class_weight="balanced"` gives almost the same result, and ROC/PR-AUC do not improve, which says SMOTE just moves the
  operating point. The same effect is available by moving the threshold on the original data, without synthetic rows.
- **Threshold-tuned logistic regression is the best trade-off.** Tuning for F1 gives precision 0.66, recall 0.40, F1 0.50 (best F1 of all 12 setups). Tuning for
  cost (assumed: missed fraud = 100, false alarm = 5) gives recall 0.57 with 184 false alarms and the lowest expected cost, 5,820 versus 7,465 for LR + SMOTE.
  Which of the two to deploy depends on how many alerts analysts can review.
- **Logistic regression beats the decision tree here:** PR-AUC 0.45 vs 0.29 and a steadier cross-validated F1 (std 0.012 vs 0.032). Its coefficients are also easy to explain to a risk team.
- **Caveats.** The test set has only 114 frauds, so differences of a few frauds are noise (the cost gap between the top few setups is small). The costs and 20:1 ratio are
  assumptions, so rerun with your own `--fn-cost/--fp-cost`. The data are synthetic, so real transactions need more careful features and time-based validation.

## Validation and error handling

`--rows` below 5,000 raises a clear error. The generator checks the fraud rate is 1-3% and that there are no NaNs. `main` asserts the split is stratified and that SMOTE balances the
training classes only. Any failure prints `FAILED: <reason>` and exits with code 1.

## Sample output (`python main.py`)

```
======== 1. Data and class imbalance ========
20,000 rows, 20 features, fraud rate 2.28% (456 frauds)
train: 15,000 rows, 342 frauds (2.28%) | test: 5,000 rows, 114 frauds (2.28%)

======== 2. Why accuracy is misleading ========
Model that NEVER flags fraud: accuracy = 97.72%, fraud recall = 0%  -> 'great' accuracy, zero use

======== 3. Feature selection (fitted on TRAIN only; 3 techniques, keep features with >= 2 votes) ========
     mutual_info  l1_logistic  tree_importance  n_votes  mi_score
v03         True         True             True        3    0.0122
v07         True         True             True        3    0.0112
v05         True         True             True        3    0.0070
v01         True         True             True        3    0.0046
v08         True        False             True        2    0.0080
v09         True        False             True        2    0.0076
v10         True        False             True        2    0.0042
v14         True         True            False        2    0.0023
v02        False         True             True        2    0.0004
v11        False         True            False        1    0.0023
v04        False         True            False        1    0.0019
v12        False         True            False        1    0.0017
v18        False         True            False        1    0.0007
v13        False         True            False        1    0.0000
v15        False         True            False        1    0.0000
v16        False         True            False        1    0.0000
v17        False         True            False        1    0.0000
v19        False         True            False        1    0.0000
v20        False         True            False        1    0.0000
v06        False        False            False        0    0.0000

Selected 9 of 20: ['v01', 'v02', 'v03', 'v05', 'v07', 'v08', 'v09', 'v10', 'v14']
By construction v01-v06 are informative, v07-v10 are linear mixes of them, v11-v20 are pure noise.
Selected: 4/6 informative, 4/4 redundant mixes, 1/10 noise

======== 4. SMOTE (training split only) ========
train before SMOTE: legit=14658, fraud=342
train after  SMOTE: legit=14658, fraud=14658 (+14316 synthetic frauds)
test set (never resampled): legit=4886, fraud=114

======== 5. Results on the test set (fraud = positive class) ========
              model                             setup  accuracy  precision  recall    f1  pr_auc  threshold  cv_f1_mean  cv_f1_std
      Decision Tree       A. All features, imbalanced     0.980      0.676   0.219 0.331   0.287      0.500       0.331      0.032
      Decision Tree  B. Selected features, imbalanced     0.981      0.781   0.219 0.342   0.288      0.500       0.331      0.032
      Decision Tree               C. Selected + SMOTE     0.821      0.094   0.789 0.167   0.215      0.500       0.189      0.025
      Decision Tree        D. Selected + class_weight     0.883      0.123   0.675 0.209   0.307      0.500       0.195      0.021
      Decision Tree   E. Selected, F1-tuned threshold     0.981      0.714   0.263 0.385   0.288      0.167           -          -
      Decision Tree F. Selected, cost-tuned threshold     0.940      0.195   0.526 0.285   0.288      0.091           -          -
Logistic Regression       A. All features, imbalanced     0.981      0.818   0.237 0.367   0.453      0.500       0.348      0.019
Logistic Regression  B. Selected features, imbalanced     0.982      0.867   0.228 0.361   0.451      0.500       0.352      0.012
Logistic Regression               C. Selected + SMOTE     0.812      0.085   0.746 0.153   0.392      0.500       0.149      0.004
Logistic Regression        D. Selected + class_weight     0.811      0.085   0.746 0.152   0.381      0.500       0.149      0.006
Logistic Regression   E. Selected, F1-tuned threshold     0.982      0.662   0.395 0.495   0.451      0.259           -          -
Logistic Regression F. Selected, cost-tuned threshold     0.953      0.261   0.570 0.358   0.451      0.079           -          -

Confusion matrix counts (test set):
              model                             setup   TN  FP  FN  TP
      Decision Tree       A. All features, imbalanced 4874  12  89  25
      Decision Tree  B. Selected features, imbalanced 4879   7  89  25
      Decision Tree               C. Selected + SMOTE 4014 872  24  90
      Decision Tree        D. Selected + class_weight 4339 547  37  77
      Decision Tree   E. Selected, F1-tuned threshold 4874  12  84  30
      Decision Tree F. Selected, cost-tuned threshold 4639 247  54  60
Logistic Regression       A. All features, imbalanced 4880   6  87  27
Logistic Regression  B. Selected features, imbalanced 4882   4  88  26
Logistic Regression               C. Selected + SMOTE 3973 913  29  85
Logistic Regression        D. Selected + class_weight 3969 917  29  85
Logistic Regression   E. Selected, F1-tuned threshold 4863  23  69  45
Logistic Regression F. Selected, cost-tuned threshold 4702 184  49  65

Expected cost on the test set (missed fraud = 100, false alarm = 5; illustrative, change with --fn-cost/--fp-cost):
              model                             setup  FN  FP   cost
Logistic Regression F. Selected, cost-tuned threshold  49 184 5820.0
      Decision Tree        D. Selected + class_weight  37 547 6435.0
      Decision Tree F. Selected, cost-tuned threshold  54 247 6635.0
      Decision Tree               C. Selected + SMOTE  24 872 6760.0
Logistic Regression   E. Selected, F1-tuned threshold  69  23 7015.0
Logistic Regression               C. Selected + SMOTE  29 913 7465.0
Logistic Regression        D. Selected + class_weight  29 917 7485.0
      Decision Tree   E. Selected, F1-tuned threshold  84  12 8460.0
Logistic Regression       A. All features, imbalanced  87   6 8730.0
Logistic Regression  B. Selected features, imbalanced  88   4 8820.0
      Decision Tree  B. Selected features, imbalanced  89   7 8935.0
      Decision Tree       A. All features, imbalanced  89  12 8960.0
-> lowest cost: Logistic Regression / F. Selected, cost-tuned threshold

Saved outputs/results.csv, outputs/confusion_matrices.png, outputs/pr_curves.png

======== 6. Regression part: LinearRegression on a generated numeric target ========
           feature  estimated_coef  true_coef  abs_error  share_of_total_|coef|_%  ci_low  ci_high
            amount          38.517     37.579      0.937                   27.156  37.748   39.286
   txn_velocity_1h          57.562     57.766      0.204                   40.584  56.808   58.315
  account_age_days          43.785     43.866      0.080                   30.871  43.011   44.560
distance_from_home           1.279      1.735      0.455                    0.902   0.531    2.027
    device_changes          -0.524      0.000      0.524                    0.369  -1.264    0.216
   night_txn_ratio           0.167      0.000      0.167                    0.118  -0.592    0.926

intercept=50.52  R2 train=0.968  R2 test=0.963  RMSE=15.30  MAE=12.19  residual mean=0.07 (std 15.30)

Interpretation:
 - +1 SD in amount raises risk_exposure by 38.5 points (95% CI 37.7 to 39.3; CI excludes 0 -> real effect)
 - +1 SD in txn_velocity_1h raises risk_exposure by 57.6 points (95% CI 56.8 to 58.3; CI excludes 0 -> real effect)
 - +1 SD in account_age_days raises risk_exposure by 43.8 points (95% CI 43.0 to 44.6; CI excludes 0 -> real effect)
 - +1 SD in distance_from_home raises risk_exposure by 1.3 points (95% CI 0.5 to 2.0; CI excludes 0 -> real effect)
 - +1 SD in device_changes lowers risk_exposure by 0.5 points (95% CI -1.3 to 0.2; CI includes 0 -> indistinguishable from no effect)
 - +1 SD in night_txn_ratio raises risk_exposure by 0.2 points (95% CI -0.6 to 0.9; CI includes 0 -> indistinguishable from no effect)
```
