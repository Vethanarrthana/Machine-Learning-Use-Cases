"""Model pipelines, metrics and the experiment grid."""
from __future__ import annotations

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline  # like sklearn's, but allows resampling steps that only run in fit()
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.base import clone
from sklearn.metrics import precision_recall_curve
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from selection import VoteSelector

# name -> (use feature selection, use SMOTE, use class_weight='balanced')
CONFIGS = {
    "A. All features, imbalanced": (False, False, False),
    "B. Selected features, imbalanced": (True, False, False),
    "C. Selected + SMOTE": (True, True, False),
    "D. Selected + class_weight": (True, False, True),
}  # (E and F = setup B with a tuned decision threshold, built in run_experiments)


def build_model(kind: str, select: bool, smote: bool, class_weight: bool, seed: int = 42) -> Pipeline:
    cw = "balanced" if class_weight else None
    if kind == "Logistic Regression":
        clf = LogisticRegression(max_iter=2000, class_weight=cw, random_state=seed)
    elif kind == "Decision Tree":
        # depth/leaf limits stop the tree memorising the few fraud rows
        clf = DecisionTreeClassifier(max_depth=5, min_samples_leaf=10, class_weight=cw, random_state=seed)
    else:
        raise ValueError(f"unknown model: {kind}")
    steps = [("scale", StandardScaler().set_output(transform="pandas"))]
    if select:
        steps.append(("select", VoteSelector(random_state=seed)))
    if smote:
        # Inside the pipeline SMOTE only runs while fitting, i.e. on training rows only.
        steps.append(("smote", SMOTE(k_neighbors=5, random_state=seed)))
    steps.append(("clf", clf))
    return Pipeline(steps)


def fraud_metrics(y_true, y_pred, y_score) -> dict:
    """All fraud-class metrics (fraud = label 1) plus accuracy and the confusion matrix counts."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, y_score),
        "pr_auc": average_precision_score(y_true, y_score),
        "TN": tn, "FP": fp, "FN": fn, "TP": tp,
    }


def tune_threshold(model, X_train, y_train, cv, objective: str = "f1",
                   fn_cost: float = 100.0, fp_cost: float = 5.0) -> float:
    """Pick the probability cut-off on out-of-fold TRAIN predictions (the test set is never used).

    objective="f1" maximises F1; objective="cost" minimises fn_cost*FN + fp_cost*FP.
    """
    oof = cross_val_predict(clone(model), X_train, y_train, cv=cv, method="predict_proba")[:, 1]
    prec, rec, thr = precision_recall_curve(y_train, oof)
    prec, rec = prec[:-1], rec[:-1]
    if objective == "f1":
        value = -2 * prec * rec / np.clip(prec + rec, 1e-12, None)          # negative F1, so argmin works for both
    else:
        n_pos = int(np.sum(y_train))
        tp = rec * n_pos
        fn = n_pos - tp
        fp = tp / np.clip(prec, 1e-12, None) - tp
        value = fn_cost * fn + fp_cost * fp
    return float(thr[int(np.argmin(value))])


def run_experiments(X_train, X_test, y_train, y_test, seed: int = 42, cv_folds: int = 5,
                    fn_cost: float = 100.0, fp_cost: float = 5.0):
    """Fit every model x configuration (+ two threshold-tuned variants of B).

    Returns (results table, test predictions, test scores). Cost = fn_cost * missed frauds + fp_cost * false alarms.
    """
    cv = StratifiedKFold(cv_folds, shuffle=True, random_state=seed)
    rows, preds, scores = [], {}, {}

    def add(kind, cfg, pred, score, cv_f1=None, thr=0.5):
        r = {"model": kind, "setup": cfg, **fraud_metrics(y_test, pred, score), "threshold": thr,
             "cv_f1_mean": np.nan if cv_f1 is None else cv_f1.mean(),
             "cv_f1_std": np.nan if cv_f1 is None else cv_f1.std()}
        r["cost"] = fn_cost * r["FN"] + fp_cost * r["FP"]
        rows.append(r)
        preds[(kind, cfg)], scores[(kind, cfg)] = pred, score

    for kind in ("Logistic Regression", "Decision Tree"):
        for cfg, (sel, smote, cw) in CONFIGS.items():
            model = build_model(kind, sel, smote, cw, seed)
            cv_f1 = cross_val_score(model, X_train, y_train, cv=cv, scoring="f1")  # selection + SMOTE refit per fold
            model.fit(X_train, y_train)
            score = model.predict_proba(X_test)[:, 1]
            add(kind, cfg, model.predict(X_test), score, cv_f1)
            if cfg == "B. Selected features, imbalanced":
                thr = tune_threshold(model, X_train, y_train, cv, "f1")
                add(kind, "E. Selected, F1-tuned threshold", (score >= thr).astype(int), score, thr=thr)
                thr = tune_threshold(model, X_train, y_train, cv, "cost", fn_cost, fp_cost)
                add(kind, "F. Selected, cost-tuned threshold", (score >= thr).astype(int), score, thr=thr)
    table = pd.DataFrame(rows).sort_values(["model", "setup"], kind="stable").reset_index(drop=True)
    return table, preds, scores
