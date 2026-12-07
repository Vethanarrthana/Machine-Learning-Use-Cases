from __future__ import annotations

import re

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, RobustScaler

NUMERIC_COLS = ["age", "annual_income", "account_balance", "credit_score",
                "tenure_years", "monthly_txn_count", "num_products"]
ORDINAL_COLS = ["education"]
EDUCATION_ORDER = ["High School", "Bachelor", "Master", "PhD"]   # real order -> ordinal encoding
NOMINAL_COLS = ["gender", "employment_status", "region", "has_credit_card"]   # no order -> one-hot
REQUIRED_COLS = NUMERIC_COLS + ORDINAL_COLS + NOMINAL_COLS

# Canonical value for every spelling we know about (keys are already normalised: see `_normalise`).
CANONICAL = {
    "gender": {"male": "Male", "m": "Male", "female": "Female", "f": "Female", "fem": "Female",
               "other": "Other", "non binary": "Other", "nonbinary": "Other"},
    "employment_status": {"employed": "Employed", "full time": "Employed", "fulltime": "Employed", "emp": "Employed",
                          "self employed": "Self-employed", "selfemployed": "Self-employed",
                          "unemployed": "Unemployed", "jobless": "Unemployed",
                          "retired": "Retired", "pensioner": "Retired"},
    "education": {"high school": "High School", "highschool": "High School", "hs": "High School",
                  "bachelor": "Bachelor", "bachelors": "Bachelor", "bachelors degree": "Bachelor", "bsc": "Bachelor",
                  "master": "Master", "masters": "Master", "msc": "Master",
                  "phd": "PhD", "doctorate": "PhD"},
    "region": {"north": "North", "n": "North", "south": "South", "s": "South", "east": "East", "e": "East",
               "west": "West", "w": "West", "central": "Central", "c": "Central"},
    "has_credit_card": {"yes": "Yes", "y": "Yes", "1": "Yes", "true": "Yes",
                        "no": "No", "n": "No", "0": "No", "false": "No"},
}


def _normalise(value) -> str | float:
    """lower-case, drop dots/apostrophes, treat - and _ as spaces, collapse whitespace."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return np.nan
    text = re.sub(r"[.'’]", "", str(value).lower())
    text = re.sub(r"[-_]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


class CategoryNormalizer(BaseEstimator, TransformerMixin):
    """Stateless text cleaner: unify spelling/case/whitespace; placeholders and unknown text -> NaN.

    Unknown text becomes NaN (and is then imputed) instead of silently creating a new category.
    """

    def fit(self, X, y=None):
        self.feature_names_in_ = np.asarray(X.columns if hasattr(X, "columns") else range(X.shape[1]), dtype=object)
        self.n_features_in_ = len(self.feature_names_in_)
        return self

    def transform(self, X):
        X = pd.DataFrame(X, columns=self.feature_names_in_).astype(object)
        out = pd.DataFrame(index=X.index, columns=X.columns, dtype=object)
        for col in X.columns:
            mapping = CANONICAL[col]
            out[col] = X[col].map(lambda v: mapping.get(_normalise(v), np.nan))
        return out.astype(object)

    def get_feature_names_out(self, input_features=None):
        return self.feature_names_in_


class OutlierCapper(BaseEstimator, TransformerMixin):
    """Winsorise with the IQR rule: values beyond Q1-k*IQR / Q3+k*IQR are clipped to the fence.

    Fences are learned in `fit` (ignoring NaN) so test data is clipped with TRAINING fences.
    Capping (not dropping) keeps every row, which matters when a new customer must always be scored.
    """

    def __init__(self, k: float = 1.5):
        self.k = k

    def fit(self, X, y=None):
        if hasattr(X, "columns"):
            self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        arr = np.asarray(X, dtype=float)
        self.n_features_in_ = arr.shape[1]
        q1, q3 = np.nanpercentile(arr, [25, 75], axis=0)
        iqr = q3 - q1
        self.lower_ = np.where(iqr > 0, q1 - self.k * iqr, -np.inf)   # constant column -> no capping
        self.upper_ = np.where(iqr > 0, q3 + self.k * iqr, np.inf)
        return self

    def transform(self, X):
        arr = np.asarray(X, dtype=float)
        return np.clip(arr, self.lower_, self.upper_)                  # NaN stays NaN

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features if input_features is not None else self.feature_names_in_, dtype=object)


def _numeric_pipeline(imputer: str, knn_neighbors: int, iqr_k: float) -> Pipeline:
    if imputer == "median":
        steps = [("cap", OutlierCapper(k=iqr_k)),
                 ("impute", SimpleImputer(strategy="median", add_indicator=True)),
                 ("scale", RobustScaler())]
    elif imputer == "knn":
        # KNN uses distances, so columns must be on one scale first. RobustScaler and the capper both
        # ignore NaN, so the order cap -> scale -> impute is valid.
        steps = [("cap", OutlierCapper(k=iqr_k)),
                 ("scale", RobustScaler()),
                 ("impute", KNNImputer(n_neighbors=knn_neighbors, add_indicator=True))]
    else:
        raise ValueError(f"imputer must be 'median' or 'knn' (got {imputer!r})")
    return Pipeline(steps)


def build_preprocessor(numeric_imputer: str = "median", knn_neighbors: int = 5, iqr_k: float = 1.5) -> ColumnTransformer:
    """One reusable ColumnTransformer: numeric / ordinal / nominal branches."""
    ordinal = Pipeline([
        ("clean", CategoryNormalizer()),
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("encode", OrdinalEncoder(categories=[EDUCATION_ORDER], handle_unknown="use_encoded_value", unknown_value=-1)),
    ])
    nominal = Pipeline([
        ("clean", CategoryNormalizer()),
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("encode", OneHotEncoder(handle_unknown="ignore", drop="if_binary", sparse_output=False)),
    ])
    pre = ColumnTransformer(
        [("num", _numeric_pipeline(numeric_imputer, knn_neighbors, iqr_k), NUMERIC_COLS),
         ("edu", ordinal, ORDINAL_COLS),
         ("cat", nominal, NOMINAL_COLS)],
        remainder="drop", verbose_feature_names_out=False)
    return pre.set_output(transform="pandas")


def prepare_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Validate the schema and coerce numeric columns (e.g. '52,000' strings -> numbers, junk -> NaN)."""
    missing = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"input is missing required columns: {missing}")
    out = df[REQUIRED_COLS].copy()
    for col in NUMERIC_COLS:
        if not pd.api.types.is_numeric_dtype(out[col]):
            out[col] = pd.to_numeric(out[col].astype(str).str.replace(",", "", regex=False), errors="coerce")
    return out
