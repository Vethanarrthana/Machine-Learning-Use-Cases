from __future__ import annotations

import argparse
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline

from data_generation import generate_raw_customers
from preprocessing import (NUMERIC_COLS, OutlierCapper, build_preprocessor, prepare_frame)
from quality_report import print_quality_report

HERE = Path(__file__).parent
ARTIFACT = HERE / "artifacts" / "preprocessor.joblib"
MIN_KNN_GAIN = 0.005   # ROC-AUC improvement needed to justify the slower, more complex KNN imputer
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 30)


def section(title: str) -> None:
    print(f"\n{'=' * 8} {title} {'=' * 8}")


def validate_output(X: pd.DataFrame, name: str, expected_cols: list[str]) -> None:
    """Model-ready means: no NaN, no inf, all numeric, same columns in the same order."""
    assert not X.isna().any().any(), f"{name}: NaN left after preprocessing"
    assert np.isfinite(X.to_numpy(dtype=float)).all(), f"{name}: infinite values after preprocessing"
    assert list(X.columns) == expected_cols, f"{name}: columns differ from training"


def leakage_check(pre, X_train: pd.DataFrame, X_all: pd.DataFrame) -> None:
    """Fences learned inside the pipeline must equal fences from TRAIN rows only, not from all rows."""
    capper: OutlierCapper = pre.named_transformers_["num"].named_steps["cap"]
    train_fit = OutlierCapper().fit(X_train[NUMERIC_COLS])
    all_fit = OutlierCapper().fit(X_all[NUMERIC_COLS])
    assert np.allclose(capper.upper_, train_fit.upper_, equal_nan=True), "pipeline fences are not train-only"
    assert not np.allclose(capper.upper_, all_fit.upper_), "train and full-data fences should differ"
    print("Leakage check OK: outlier fences come from the training split only "
          f"(income upper fence train={capper.upper_[1]:,.0f} vs all-data={all_fit.upper_[1]:,.0f})")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Reusable preprocessing pipeline for a messy bank dataset")
    ap.add_argument("--rows", type=int, default=3000, help="rows to generate (min 2000)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)

    try:
        section("1. Generate raw messy data")
        raw = generate_raw_customers(args.rows, args.seed)
        (HERE / "data").mkdir(exist_ok=True)
        raw.to_csv(HERE / "data" / "raw_customers.csv", index=False)
        print(f"{raw.shape[0]:,} rows x {raw.shape[1]} columns saved to data/raw_customers.csv")
        print(raw.head(5).to_string(index=False))

        section("2. Data-quality report (BEFORE cleaning)")
        print_quality_report(raw)

        section("3. Train/test split (stratified) - the test set is not touched until the end")
        X, y = prepare_frame(raw), raw["churned"]
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=args.seed)
        print(f"train={len(X_train):,}  test={len(X_test):,}  churn rate train={y_train.mean():.3f} test={y_test.mean():.3f}")

        section("4. Median vs KNN imputation (5-fold CV on TRAIN only, preprocessing refit inside every fold)")
        cv = StratifiedKFold(5, shuffle=True, random_state=args.seed)
        scores = {}
        for name in ("median", "knn"):
            model = Pipeline([("prep", build_preprocessor(name)), ("clf", LogisticRegression(max_iter=1000))])
            s = cross_val_score(model, X_train, y_train, cv=cv, scoring="roc_auc")
            scores[name] = s.mean()
            print(f"{name:>6} imputation: ROC-AUC {s.mean():.4f} +/- {s.std():.4f}")
        # Prefer the simpler/faster median imputer unless KNN is clearly better (gain above fold-to-fold noise).
        gain = scores["knn"] - scores["median"]
        best = "knn" if gain > MIN_KNN_GAIN else "median"
        print(f"KNN gain over median = {gain:+.4f} (switch only if > {MIN_KNN_GAIN}) -> chosen numeric imputer: {best}")

        section("5. Fit the final preprocessor on TRAIN only")
        pre = build_preprocessor(best)
        Xt_train = pre.fit_transform(X_train)
        Xt_test = pre.transform(X_test)
        cols = list(Xt_train.columns)
        validate_output(Xt_train, "train", cols)
        validate_output(Xt_test, "test", cols)
        leakage_check(pre, X_train, X)
        print(f"Output: train {Xt_train.shape}, test {Xt_test.shape}; no NaN, no inf, identical columns")
        print("Features:", cols)
        num_out = [c for c in cols if c in NUMERIC_COLS]
        print("\nNumeric features after cap + impute + RobustScaler (train): all on a comparable scale now")
        print(Xt_train[num_out].describe().loc[["mean", "std", "min", "max"]].round(2).to_string())

        section("6. Save with joblib, reload, transform new rows")
        ARTIFACT.parent.mkdir(exist_ok=True)
        joblib.dump({"preprocessor": pre, "sklearn_version": sklearn.__version__, "feature_names": cols}, ARTIFACT)
        bundle = joblib.load(ARTIFACT)
        reloaded = bundle["preprocessor"]
        assert np.allclose(reloaded.transform(X_test).to_numpy(), Xt_test.to_numpy()), "reloaded pipeline differs"
        print(f"Saved {ARTIFACT.relative_to(HERE)} ({ARTIFACT.stat().st_size / 1024:.0f} KB, sklearn {bundle['sklearn_version']}); "
              "reloaded output identical to original on the test set")

        new_rows = pd.DataFrame([{
            "age": 34, "annual_income": "61,500", "account_balance": 8200.0, "credit_score": np.nan,   # string number + missing
            "tenure_years": 6.5, "monthly_txn_count": 31, "num_products": 2,
            "gender": " FEMALE ", "employment_status": "self employed", "education": "masters", "region": "N",
            "has_credit_card": "Y"},
            {"age": 240, "annual_income": 9_000_000, "account_balance": -500, "credit_score": 580,        # outliers + unseen category
             "tenure_years": 1, "monthly_txn_count": 400, "num_products": 1,
             "gender": "unknown", "employment_status": "astronaut", "education": "HS", "region": "West",
             "has_credit_card": "no"}])
        print("\nNew raw rows (messy):")
        print(new_rows.to_string(index=False))
        out_new = reloaded.transform(prepare_frame(new_rows))
        assert not out_new.isna().any().any()
        print("\nTransformed by the reloaded pipeline:")
        print(out_new.round(2).T.to_string(header=["row 1", "row 2"]))
        try:
            reloaded.transform(prepare_frame(new_rows.drop(columns=["age"])))
        except ValueError as exc:
            print(f"\nBad input is rejected clearly: {exc}")

        section("7. Sanity: model on the preprocessed features (test set used once)")
        clf = LogisticRegression(max_iter=1000).fit(Xt_train, y_train)
        print(f"Held-out ROC-AUC: {roc_auc_score(y_test, clf.predict_proba(Xt_test)[:, 1]):.4f}")
    except (ValueError, AssertionError) as exc:
        print(f"FAILED: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
