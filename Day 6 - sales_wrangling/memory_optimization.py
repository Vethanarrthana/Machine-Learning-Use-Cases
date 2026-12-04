"""Memory reduction: downcast numerics, category dtype, drop unused columns."""
from __future__ import annotations

import numpy as np
import pandas as pd

from validation import check

UNUSED_COLUMNS = ["cashier_note", "batch_code"]  # never used by any analysis


def mb(n_bytes: float) -> float:
    return n_bytes / 1024 ** 2


def optimize(df: pd.DataFrame) -> pd.DataFrame:
    """Return a smaller copy with the same information needed for analysis."""
    out = df.drop(columns=[c for c in UNUSED_COLUMNS if c in df.columns])
    for col in out.select_dtypes(include="integer").columns:
        out[col] = pd.to_numeric(out[col], downcast="unsigned")   # ids/quantity are never negative
    for col in out.select_dtypes(include="float").columns:
        out[col] = pd.to_numeric(out[col], downcast="float")      # float64 -> float32
    for col in out.select_dtypes(include=["object", "string"]).columns:
        if out[col].nunique() / len(out) < 0.5:                   # low cardinality -> category
            out[col] = out[col].astype("category")
    return out


def memory_table(before: pd.DataFrame, after: pd.DataFrame) -> pd.DataFrame:
    """Per-column table: dtype and MB before/after, with % saved. Dropped columns show 'dropped'."""
    b = before.memory_usage(deep=True, index=False)
    a = after.memory_usage(deep=True, index=False)
    rows = []
    for col in before.columns:
        a_bytes = a.get(col, 0)
        rows.append({
            "column": col,
            "dtype_before": str(before[col].dtype),
            "dtype_after": str(after[col].dtype) if col in after.columns else "dropped",
            "MB_before": round(mb(b[col]), 2),
            "MB_after": round(mb(a_bytes), 2),
            "saved_%": round(100 * (1 - a_bytes / b[col]), 1),
        })
    total_b, total_a = b.sum(), a.sum()
    rows.append({"column": "TOTAL", "dtype_before": "", "dtype_after": "",
                 "MB_before": round(mb(total_b), 2), "MB_after": round(mb(total_a), 2),
                 "saved_%": round(100 * (1 - total_a / total_b), 1)})
    return pd.DataFrame(rows)


def assert_same_results(before: pd.DataFrame, after: pd.DataFrame) -> None:
    """Optimisation must not change the answers (float32 prices -> compare with tolerance)."""
    check(len(before) == len(after), "optimisation changed the row count")
    rev_b = (before["quantity"].astype("float64") * before["price"]).sum()
    rev_a = (after["quantity"].astype("float64") * after["price"].astype("float64")).sum()
    check(np.isclose(rev_b, rev_a, rtol=1e-6), f"total revenue changed: {rev_b:,.2f} vs {rev_a:,.2f}")
    for col in ("store_id", "product_id", "quantity"):
        check((before[col].to_numpy() == after[col].to_numpy()).all(), f"{col} values changed")
