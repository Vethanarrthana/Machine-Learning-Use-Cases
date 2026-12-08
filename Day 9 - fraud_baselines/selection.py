"""Feature selection: three techniques combined by voting, inside a sklearn-compatible transformer.

Because the selector is a pipeline step, it is refitted on the training part of every
cross-validation fold, so the selection never sees validation or test rows.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectFromModel, SelectKBest, mutual_info_classif
from sklearn.linear_model import LogisticRegression
import sklearn


def _l1_logistic(C: float = 0.05) -> LogisticRegression:
    """L1-penalised logistic regression, written to work on old and new scikit-learn.

    scikit-learn 1.8 deprecated penalty='l1' in favour of l1_ratio=1.
    """
    major, minor = (int(p) for p in sklearn.__version__.split(".")[:2])
    kw = {"l1_ratio": 1} if (major, minor) >= (1, 8) else {"penalty": "l1"}
    return LogisticRegression(solver="liblinear", C=C, class_weight="balanced", max_iter=1000, **kw)


class VoteSelector(BaseEstimator, TransformerMixin):
    """Keep features chosen by at least `min_votes` of 3 methods.

    1. Filter (mutual information, SelectKBest): scores each feature alone against the target;
       model-free and catches non-linear dependence, but ignores redundancy between features.
    2. Embedded L1 logistic regression (SelectFromModel): the L1 penalty drives weak coefficients to
       exactly zero; class_weight='balanced' stops the 2% class from zeroing everything.
    3. Embedded tree importance (random forest, SelectFromModel top-k): captures non-linear effects and interactions.
    """

    def __init__(self, k: int = 8, min_votes: int = 2, random_state: int = 42):
        self.k = k
        self.min_votes = min_votes
        self.random_state = random_state

    def fit(self, X, y):
        X = pd.DataFrame(X)
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        mi = SelectKBest(lambda a, b: mutual_info_classif(a, b, random_state=self.random_state), k=self.k).fit(X, y)
        l1 = SelectFromModel(_l1_logistic()).fit(X, y)
        rf = SelectFromModel(RandomForestClassifier(n_estimators=100, min_samples_leaf=5, n_jobs=-1,
                                                    class_weight="balanced_subsample",
                                                    random_state=self.random_state),
                             threshold=-np.inf, max_features=self.k).fit(X, y)
        self.votes_ = pd.DataFrame({
            "mutual_info": mi.get_support(), "l1_logistic": l1.get_support(), "tree_importance": rf.get_support(),
        }, index=self.feature_names_in_)
        self.votes_["n_votes"] = self.votes_.sum(axis=1)
        self.mi_scores_ = pd.Series(mi.scores_, index=self.feature_names_in_)
        self.support_ = (self.votes_["n_votes"] >= self.min_votes).to_numpy()
        if not self.support_.any():
            raise ValueError("feature selection kept no features")
        return self

    @property
    def selected_features_(self) -> list[str]:
        return list(self.feature_names_in_[self.support_])

    def transform(self, X):
        return pd.DataFrame(X, columns=self.feature_names_in_).loc[:, self.support_]

    def get_feature_names_out(self, input_features=None):
        return np.asarray(self.selected_features_, dtype=object)
