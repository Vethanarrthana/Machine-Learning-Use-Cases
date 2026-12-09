"""Model factory. Every model is a Pipeline that takes the same RAW feature DataFrame.

Fairness: same rows, same columns, same seed. Random Forest / XGBoost / LightGBM get median-imputed numerics and
one-hot categoricals; CatBoost keeps categoricals as text because handling them natively is its main feature.
"""
from __future__ import annotations

import warnings

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from data import CATEGORICAL, NUMERIC

N_JOBS = -1


class CatBoostSK(ClassifierMixin, BaseEstimator):
    """Thin scikit-learn wrapper around CatBoostClassifier.

    Recent scikit-learn versions cannot clone the raw CatBoost estimator, which breaks cross-validation and
    RandomizedSearchCV. This wrapper declares its parameters explicitly so clone/set_params work, and builds
    the real CatBoostClassifier inside fit().
    """

    def __init__(self, iterations=300, learning_rate=0.1, depth=6, l2_leaf_reg=3.0,
                 cat_features=None, random_state=42, thread_count=-1):
        self.iterations = iterations
        self.learning_rate = learning_rate
        self.depth = depth
        self.l2_leaf_reg = l2_leaf_reg
        self.cat_features = cat_features
        self.random_state = random_state
        self.thread_count = thread_count

    def fit(self, X, y):
        from catboost import CatBoostClassifier
        self.classes_ = np.unique(y)
        self.model_ = CatBoostClassifier(
            iterations=self.iterations, learning_rate=self.learning_rate, depth=self.depth,
            l2_leaf_reg=self.l2_leaf_reg, cat_features=self.cat_features, random_seed=self.random_state,
            thread_count=self.thread_count, verbose=0, allow_writing_files=False)
        self.model_.fit(X, y)
        return self

    def predict_proba(self, X):
        return self.model_.predict_proba(X)

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


def _onehot_prep() -> ColumnTransformer:
    return ColumnTransformer(
        [("num", SimpleImputer(strategy="median"), NUMERIC),
         ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL)],
        verbose_feature_names_out=False).set_output(transform="pandas")


def _native_cat_prep() -> ColumnTransformer:
    return ColumnTransformer(
        [("num", SimpleImputer(strategy="median"), NUMERIC), ("cat", "passthrough", CATEGORICAL)],
        verbose_feature_names_out=False).set_output(transform="pandas")


def build_models(seed: int = 42) -> tuple[dict[str, Pipeline], list[str]]:
    """Return ({name: pipeline}, notes). Missing optional libraries are reported, never silently ignored."""
    models, notes = {}, []
    models["Random Forest"] = Pipeline([
        ("prep", _onehot_prep()),
        ("clf", RandomForestClassifier(n_estimators=300, min_samples_leaf=3, n_jobs=N_JOBS, random_state=seed))])
    try:
        from xgboost import XGBClassifier
        models["XGBoost"] = Pipeline([
            ("prep", _onehot_prep()),
            ("clf", XGBClassifier(n_estimators=300, learning_rate=0.1, max_depth=4, subsample=0.9,
                                  colsample_bytree=0.9, eval_metric="logloss", n_jobs=N_JOBS, random_state=seed))])
    except ImportError:
        notes.append("xgboost is not installed -> XGBoost skipped (pip install xgboost)")
    try:
        from lightgbm import LGBMClassifier
        models["LightGBM"] = Pipeline([
            ("prep", _onehot_prep()),
            ("clf", LGBMClassifier(n_estimators=300, learning_rate=0.1, num_leaves=31, subsample=0.9,
                                   subsample_freq=1, colsample_bytree=0.9, n_jobs=N_JOBS, random_state=seed,
                                   verbose=-1))])
    except ImportError:
        notes.append("lightgbm is not installed -> LightGBM skipped (pip install lightgbm)")
    try:
        import catboost  # noqa: F401  (only checks that it can be imported)
        models["CatBoost"] = Pipeline([
            ("prep", _native_cat_prep()),
            ("clf", CatBoostSK(iterations=300, learning_rate=0.1, depth=6, cat_features=CATEGORICAL,
                               random_state=seed, thread_count=N_JOBS))])
    except ImportError:
        models["Gradient Boosting (CatBoost substitute)"] = Pipeline([
            ("prep", _onehot_prep()),
            ("clf", GradientBoostingClassifier(n_estimators=300, learning_rate=0.1, max_depth=3, random_state=seed))])
        notes.append("catboost could not be imported -> replaced by sklearn GradientBoostingClassifier "
                     "(allowed by the brief; pip install catboost to use the real one)")
    if len(models) < 3:
        warnings.warn("fewer than 4 models available; see notes")
    return models, notes


# Small random-search spaces (keys use the pipeline step name 'clf__').
SEARCH_SPACES = {
    "Random Forest": {"clf__max_depth": [6, 10, 16, None], "clf__min_samples_leaf": [1, 3, 5, 10],
                      "clf__max_features": ["sqrt", 0.5, 0.8]},
    "XGBoost": {"clf__max_depth": [2, 3, 4, 5], "clf__learning_rate": [0.03, 0.05, 0.1],
                "clf__n_estimators": [150, 300, 500], "clf__subsample": [0.7, 0.9, 1.0],
                "clf__min_child_weight": [1, 5, 10]},
    "LightGBM": {"clf__num_leaves": [7, 15, 31], "clf__learning_rate": [0.03, 0.05, 0.1],
                 "clf__n_estimators": [150, 300, 500], "clf__min_child_samples": [20, 50, 100],
                 "clf__reg_lambda": [0.0, 1.0, 5.0]},
    "CatBoost": {"clf__depth": [4, 6, 8], "clf__learning_rate": [0.03, 0.05, 0.1], "clf__l2_leaf_reg": [1, 3, 10]},
}
