"""Dataset generation (make_classification, ~98/2) with validation."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split

MIN_ROWS = 5_000


def make_fraud_data(n_samples: int = 20_000, seed: int = 42) -> tuple[pd.DataFrame, pd.Series]:
    """About 2% fraud. 6 informative + 4 redundant features, 10 pure-noise features."""
    if n_samples < MIN_ROWS:
        raise ValueError(f"n_samples must be >= {MIN_ROWS:,} (got {n_samples:,})")
    X, y = make_classification(
        n_samples=n_samples, n_features=20, n_informative=6, n_redundant=4, n_repeated=0,
        n_clusters_per_class=2, weights=[0.98, 0.02], flip_y=0.005, class_sep=0.9,
        shuffle=False,        # keeps informative columns first, so we can check selection against the truth
        random_state=seed)
    cols = [f"v{i:02d}" for i in range(1, 21)]
    X = pd.DataFrame(X, columns=cols)
    # shuffle rows only (columns stay in place)
    idx = np.random.default_rng(seed).permutation(n_samples)
    X, y = X.iloc[idx].reset_index(drop=True), pd.Series(y[idx], name="is_fraud")
    rate = y.mean()
    if not 0.01 <= rate <= 0.03:
        raise ValueError(f"fraud rate {rate:.2%} is outside the expected 1-3% range")
    if X.isna().any().any():
        raise ValueError("generated features contain NaN")
    return X, y


def split(X, y, seed: int = 42):
    """Stratified split so train and test keep the same ~2% fraud rate."""
    return train_test_split(X, y, test_size=0.25, stratify=y, random_state=seed)
