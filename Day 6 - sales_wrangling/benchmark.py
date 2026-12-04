"""Vectorised pandas/NumPy vs a Python loop, with timing and a correctness check."""
from __future__ import annotations

import time

import numpy as np
import pandas as pd

from validation import check


def _timed(fn, repeats: int = 1):
    best, result = float("inf"), None
    for _ in range(repeats):
        t0 = time.perf_counter()
        result = fn()
        best = min(best, time.perf_counter() - t0)
    return result, best


def revenue_vectorised(qty: np.ndarray, price: np.ndarray) -> float:
    return float((qty * price).sum())


def revenue_loop(qty: list, price: list) -> float:
    total = 0.0
    for q, p in zip(qty, price):
        total += q * p
    return total


def revenue_iterrows(df: pd.DataFrame) -> float:
    total = 0.0
    for _, row in df.iterrows():
        total += row["quantity"] * row["price"]
    return total


def run_benchmark(df: pd.DataFrame, iterrows_sample: int = 20_000) -> pd.DataFrame:
    """Total revenue three ways. iterrows is so slow it is timed on a sample and scaled up."""
    qty = df["quantity"].to_numpy(dtype="float64")
    price = df["price"].to_numpy(dtype="float64")
    n = len(df)

    vec, t_vec = _timed(lambda: revenue_vectorised(qty, price), repeats=5)
    q_list, p_list = qty.tolist(), price.tolist()
    loop, t_loop = _timed(lambda: revenue_loop(q_list, p_list))
    sample = df.head(iterrows_sample)
    _, t_iter_sample = _timed(lambda: revenue_iterrows(sample))
    t_iter = t_iter_sample * n / len(sample)

    check(np.isclose(vec, loop, rtol=1e-9), f"vectorised ({vec}) and loop ({loop}) disagree")
    return pd.DataFrame({
        "method": ["NumPy vectorised", "Python for-loop (zip)", f"DataFrame.iterrows (est. from {iterrows_sample:,} rows)"],
        "milliseconds": [t_vec * 1000, t_loop * 1000, t_iter * 1000],
        "speedup_vs_vectorised": [1.0, t_loop / t_vec, t_iter / t_vec],
        "total_revenue": [vec, loop, np.nan],
    }).round({"milliseconds": 2, "speedup_vs_vectorised": 1, "total_revenue": 2})
