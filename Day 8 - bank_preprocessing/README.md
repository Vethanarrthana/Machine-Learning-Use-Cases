# Use case

A bank gives you a raw customer dataset with missing values, outliers, mixed numeric and categorical columns and inconsistent text. Build one reusable scikit-learn preprocessing pipeline that turns it into model-ready features. Generate the messy dataset in code (at least 2,000 rows, with a fixed seed).

# Your solution must have

A generated raw dataset that really contains missing values, outliers, inconsistent category spelling and numeric columns on very different scales.

A short data-quality report before cleaning (missing percentage, outlier counts, data types).

Missing-value handling with at least 2 strategies (for example median for numeric, most frequent for categorical) and one justified alternative such as KNN imputation.

Outlier handling (IQR or z-score rule, or capping) and scaling (StandardScaler or RobustScaler) with a note on why that scaler was chosen.

Encoding of categorical variables (one-hot and ordinal where it makes sense).

Everything inside a ColumnTransformer + Pipeline that is fitted on training data only (no data leakage), saved with joblib, and reloaded to transform a new row.

A README with how to run and a sample output.

# Reusable Preprocessing Pipeline for a Messy Bank Customer Dataset

One scikit-learn `ColumnTransformer` + `Pipeline` turns a messy raw customer table (missing values, outliers, inconsistent
text, columns on very different scales) into model-ready features. It is fitted on the training split only, saved with
`joblib`, reloaded, and used to transform brand-new raw rows.

## How to run

```bash
pip install -r requirements.txt
python main.py                        # 3,000 rows, seed 42
python main.py --rows 5000 --seed 7   # optional (minimum 2,000 rows)
```

Python 3.10+, scikit-learn 1.3+ (tested on 1.9). Runs in a few seconds. It writes `data/raw_customers.csv` and
`artifacts/preprocessor.joblib`. To reuse the saved file elsewhere, `preprocessing.py` must be importable (it holds the two
custom transformers) and the scikit-learn version should match (the version is stored inside the file).

## Project structure

| File                 | Purpose                                                                                       |
| -------------------- | --------------------------------------------------------------------------------------------- |
| `data_generation.py` | Seeded generator of the messy raw dataset (and a churn target made from the _clean_ values)   |
| `preprocessing.py`   | `CategoryNormalizer`, `OutlierCapper`, `build_preprocessor()`, schema check `prepare_frame()` |
| `quality_report.py`  | Data-quality report before cleaning (missing %, outliers, dtypes, spelling variants)          |
| `main.py`            | Split, imputer comparison, fit, validation, leakage check, joblib save/reload, new-row demo   |
| `sample_output.txt`  | Output of one full run                                                                        |

## What is wrong with the raw data (on purpose)

- **Missing values:** 3-12% per numeric column, 2-6% per categorical column, and some "missing" values hidden as text (`N/A`, `?`, `unknown`, empty, `-`).
- **Outliers:** impossible ages (150-250), incomes and balances 8-20x too large, transaction counts 6-12x too large.
- **Inconsistent text:** e.g. region has 23 raw spellings for 5 real values; `Male`, `male`, `M`, ` male` are the same person type.
- **Different scales:** age ~40, credit score ~600, balance ~16,000, income ~50,000 (std 129,000 including outliers).

## Pipeline design

| Branch  | Columns                                                                                          | Steps                                                                                                       | Why                                                                     |
| ------- | ------------------------------------------------------------------------------------------------ | ----------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------- |
| numeric | age, annual_income, account_balance, credit_score, tenure_years, monthly_txn_count, num_products | `OutlierCapper` (IQR) -> `SimpleImputer(median)` -> `RobustScaler`                                          | see below                                                               |
| ordinal | education                                                                                        | `CategoryNormalizer` -> most-frequent imputer -> `OrdinalEncoder` (High School < Bachelor < Master < PhD)   | education has a real order, so one number keeps it with a single column |
| nominal | gender, employment_status, region, has_credit_card                                               | `CategoryNormalizer` -> most-frequent imputer -> `OneHotEncoder(handle_unknown="ignore", drop="if_binary")` | no order; unseen categories at prediction time cannot crash it          |

**Missing values.** Median for numeric (robust to the outliers and the skewed income), most frequent for categorical.
`add_indicator=True` adds a 0/1 column per numeric column that had missing values in training, because _why_ a value is
missing can itself be informative. **Justified alternative:** `KNNImputer` (neighbours found on scaled, capped data) is
tested against the median imputer with 5-fold cross-validation, and credit score, which correlates with income and age, is the
column most likely to benefit. In the sample run KNN scored 0.8035 vs 0.8021 for median (difference 0.0014, far below the
fold-to-fold spread of about 0.014), so the pipeline keeps the simpler and faster median imputer. KNN is only chosen if it gains more than 0.005 AUC.

**Outliers.** IQR winsorising: values beyond Q1 - 1.5 IQR or Q3 + 1.5 IQR are clipped to the fence rather than dropped.
Capping keeps every row (a new customer must always receive a score) and removes the impossible values (age 240) without
discarding the customer. The trade-off is that some genuine high earners are capped too; `k` is a parameter.

**Scaler: `RobustScaler`.** It centres on the median and scales by the IQR, so the few extreme values that remain cannot
distort the scale the way they distort mean/std in `StandardScaler`. After the pipeline every numeric feature has a comparable range
(see the summary table in the sample output).

**Unknown text.** The normaliser maps all known spellings to one canonical value; placeholders and unknown strings
(e.g. employment `"astronaut"`) become NaN and are then imputed, instead of silently creating a new category.

## No data leakage

- The split is done first (stratified 80/20); the pipeline is fitted with `fit_transform(X_train)` and only `transform` is called on test data and new rows.
- Every learned quantity (IQR fences, medians, scaler centres/IQRs, KNN neighbours, category levels) is learned inside `fit`.
- The imputer comparison puts the whole preprocessor inside `cross_val_score`, so it is refitted on each fold's training part.
- `leakage_check` asserts the fitted fences equal fences computed from the training rows only and differ from fences computed on all rows.

## Validation and error handling

- `--rows` below 2,000 raises a clear error; `main` prints `FAILED: ...` and exits with code 1 on any failed check.
- `prepare_frame` rejects input that lacks required columns and coerces numeric strings such as `"61,500"` (unparseable text becomes NaN).
- `validate_output` asserts no NaN, no infinity, and identical columns in the same order for train and test.
- The reloaded pipeline is asserted to give identical output to the original on the test set.

## Sample output (`python main.py`)

```
======== 1. Generate raw messy data ========
3,000 rows x 14 columns saved to data/raw_customers.csv
 customer_id  age  annual_income  account_balance  credit_score  tenure_years  num_products  monthly_txn_count     gender employment_status  education  region has_credit_card  churned
      100000 46.0            NaN              NaN         603.0          11.6           2.0              157.0       male              emp.  Doctorate CENTRAL               N        0
      100001 30.0      250287.78         46726.13         738.0           2.0           2.0               21.0       male     self employed    Masters central           FALSE        0
      100002 51.0            NaN         25032.56         653.0           6.9           3.0               21.0       male      Selfemployed bachelor's Central               Y        0
      100003 53.0            NaN         28955.16           NaN          11.9           2.0               19.0          f      Selfemployed    Masters  North               no        0
      100004 19.0       22780.12          8189.88         584.0           0.4           2.0               18.0 Non-binary          EMPLOYED    Masters Central            true        1

======== 2. Data-quality report (BEFORE cleaning) ========
Rows: 3,000   Columns: 14   Duplicate customer_ids: 0

Numeric columns (note the very different scales: min/median/max/std)
           column   dtype  missing_%  outliers_IQR      min  median       max      std
              age float64        3.9            32     18.0    42.0     249.1     19.0
    annual_income float64        8.3           146   4559.4 48820.7 2660491.1 128915.4
  account_balance float64        5.5           120 -20205.1 16544.6 1774486.0  52468.5
     credit_score float64       12.5            34    425.0   600.0     850.0     59.5
     tenure_years float64        3.0            34      0.0     4.8      27.4      4.8
monthly_txn_count float64        5.1            42      8.0    25.0     389.0     24.1
     num_products float64        0.0             0      1.0     2.0       4.0      1.1

Categorical columns (inconsistent spelling + hidden missing values)
           column  dtype  missing_%_incl_placeholders  distinct_raw_spellings  distinct_after_cleaning
        education object                          6.1                      18                        4
           gender object                          4.2                      18                        3
employment_status object                          5.5                      19                        4
           region object                          2.4                      23                        5
  has_credit_card object                          3.1                      14                        2

======== 3. Train/test split (stratified) - the test set is not touched until the end ========
train=2,400  test=600  churn rate train=0.264 test=0.265

======== 4. Median vs KNN imputation (5-fold CV on TRAIN only, preprocessing refit inside every fold) ========
median imputation: ROC-AUC 0.8021 +/- 0.0134
   knn imputation: ROC-AUC 0.8035 +/- 0.0155
KNN gain over median = +0.0014 (switch only if > 0.005) -> chosen numeric imputer: median

======== 5. Fit the final preprocessor on TRAIN only ========
Leakage check OK: outlier fences come from the training split only (income upper fence train=137,732 vs all-data=136,952)
Output: train (2400, 27), test (600, 27); no NaN, no inf, identical columns
Features: ['age', 'annual_income', 'account_balance', 'credit_score', 'tenure_years', 'monthly_txn_count', 'num_products', 'missingindicator_age', 'missingindicator_annual_income', 'missingindicator_account_balance', 'missingindicator_credit_score', 'missingindicator_tenure_years', 'missingindicator_monthly_txn_count', 'education', 'gender_Female', 'gender_Male', 'gender_Other', 'employment_status_Employed', 'employment_status_Retired', 'employment_status_Self-employed', 'employment_status_Unemployed', 'region_Central', 'region_East', 'region_North', 'region_South', 'region_West', 'has_credit_card_Yes']

Numeric features after cap + impute + RobustScaler (train): all on a comparable scale now
       age  annual_income  account_balance  credit_score  tenure_years  monthly_txn_count  num_products
mean -0.00           0.19             0.21          0.03          0.15               0.05         -0.17
std   0.79           0.84             0.80          0.81          0.68               0.85          0.37
min  -1.60          -1.14            -1.66         -2.34         -0.71              -2.25         -0.67
max   2.13           2.35             2.30          2.38          2.15               2.42          0.33

======== 6. Save with joblib, reload, transform new rows ========
Saved artifacts/preprocessor.joblib (10 KB, sklearn 1.9.1); reloaded output identical to original on the test set

New raw rows (messy):
 age annual_income  account_balance  credit_score  tenure_years  monthly_txn_count  num_products   gender employment_status education region has_credit_card
  34        61,500           8200.0           NaN           6.5                 31             2  FEMALE      self employed   masters      N               Y
 240       9000000           -500.0         580.0           1.0                400             1  unknown         astronaut        HS   West              no

Transformed by the reloaded pipeline:
                                   row 1 row 2
age                                -0.53  2.13
annual_income                       0.35  2.35
account_balance                    -0.38 -0.77
credit_score                        0.00 -0.30
tenure_years                        0.25 -0.56
monthly_txn_count                   1.00  2.42
num_products                       -0.33 -0.67
missingindicator_age                0.00  0.00
missingindicator_annual_income      0.00  0.00
missingindicator_account_balance    0.00  0.00
missingindicator_credit_score       1.00  0.00
missingindicator_tenure_years       0.00  0.00
missingindicator_monthly_txn_count  0.00  0.00
education                           2.00  0.00
gender_Female                       1.00  1.00
gender_Male                         0.00  0.00
gender_Other                        0.00  0.00
employment_status_Employed          0.00  1.00
employment_status_Retired           0.00  0.00
employment_status_Self-employed     1.00  0.00
employment_status_Unemployed        0.00  0.00
region_Central                      0.00  0.00
region_East                         0.00  0.00
region_North                        1.00  0.00
region_South                        0.00  0.00
region_West                         0.00  1.00
has_credit_card_Yes                 1.00  0.00

Bad input is rejected clearly: input is missing required columns: ['age']

======== 7. Sanity: model on the preprocessed features (test set used once) ========
Held-out ROC-AUC: 0.8322
```
