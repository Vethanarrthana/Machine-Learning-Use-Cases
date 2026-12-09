"""Training/timing, metrics, tuning, permutation importance and plain-language driver descriptions."""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.inspection import permutation_importance
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, cross_val_score

from data import CATEGORICAL, TARGET
from models import SEARCH_SPACES


def evaluate(model, X_train, y_train, X_test, y_test) -> tuple[dict, np.ndarray]:
    """Fit once (timed), then score on the held-out test set."""
    t0 = time.perf_counter()
    model.fit(X_train, y_train)
    fit_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    proba = model.predict_proba(X_test)[:, 1]
    pred_s = time.perf_counter() - t0
    pred = (proba >= 0.5).astype(int)
    return {"accuracy": accuracy_score(y_test, pred), "precision": precision_score(y_test, pred),
            "recall": recall_score(y_test, pred), "f1": f1_score(y_test, pred),
            "roc_auc": roc_auc_score(y_test, proba), "train_s": fit_s, "predict_s": pred_s}, proba


def cv_auc(model, X_train, y_train, seed: int, folds: int = 5) -> tuple[float, float]:
    s = cross_val_score(clone(model), X_train, y_train, scoring="roc_auc",
                        cv=StratifiedKFold(folds, shuffle=True, random_state=seed))
    return s.mean(), s.std()


def tune(name, model, X_train, y_train, seed: int, n_iter: int = 12, folds: int = 3):
    """Random search on the TRAIN split only (cross-validated ROC-AUC). Returns the fitted search object."""
    search = RandomizedSearchCV(clone(model), SEARCH_SPACES[name], n_iter=n_iter, scoring="roc_auc",
                                cv=StratifiedKFold(folds, shuffle=True, random_state=seed),
                                random_state=seed, n_jobs=1, refit=False)
    search.fit(X_train, y_train)
    return search


def top_importances(model, X_test, y_test, seed: int, n_repeats: int = 10) -> pd.DataFrame:
    """Permutation importance on RAW columns: drop in test ROC-AUC when one column is shuffled.

    Works the same for every library, and one-hot columns are not split into pieces, so each row is a business column.
    """
    r = permutation_importance(model, X_test, y_test, scoring="roc_auc", n_repeats=n_repeats,
                               random_state=seed, n_jobs=1)
    return (pd.DataFrame({"feature": X_test.columns, "importance": r.importances_mean, "std": r.importances_std})
            .sort_values("importance", ascending=False).reset_index(drop=True))


def describe_driver(df: pd.DataFrame, feature: str) -> str:
    """Data-driven sentence: how the churn rate differs across the values of a feature."""
    base = df[TARGET].mean()
    if feature in CATEGORICAL:
        rates = df.groupby(feature)[TARGET].mean().sort_values(ascending=False)
        parts = ", ".join(f"{k}: {v:.0%}" for k, v in rates.items())
        return f"churn by {feature} -> {parts} (overall {base:.0%})"
    q = pd.qcut(df[feature], 4, duplicates="drop")
    rates = df.groupby(q, observed=True)[TARGET].mean()
    return (f"churn goes from {rates.iloc[0]:.0%} in the lowest quartile of {feature} "
            f"{rates.index[0]} to {rates.iloc[-1]:.0%} in the highest quartile {rates.index[-1]} (overall {base:.0%})")
