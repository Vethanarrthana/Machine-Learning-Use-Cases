from __future__ import annotations

import numpy as np
import pandas as pd

from preprocessing import CANONICAL, NOMINAL_COLS, NUMERIC_COLS, ORDINAL_COLS, _normalise

PLACEHOLDER_TEXT = {"", "n/a", "?", "unknown", "none", "-", "na", "null"}


def iqr_outlier_count(s: pd.Series, k: float = 1.5) -> int:
    q1, q3 = s.quantile([0.25, 0.75])
    iqr = q3 - q1
    return int(((s < q1 - k * iqr) | (s > q3 + k * iqr)).sum())


def numeric_report(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for c in NUMERIC_COLS:
        s = df[c]
        rows.append({"column": c, "dtype": str(s.dtype), "missing_%": round(100 * s.isna().mean(), 1),
                     "outliers_IQR": iqr_outlier_count(s.dropna()), "min": s.min(), "median": s.median(),
                     "max": s.max(), "std": s.std()})
    return pd.DataFrame(rows).round(1)


def categorical_report(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for c in ORDINAL_COLS + NOMINAL_COLS:
        raw = df[c]
        is_placeholder = raw.isna() | raw.astype(str).str.strip().str.lower().isin(PLACEHOLDER_TEXT)
        cleaned = raw.map(lambda v: CANONICAL[c].get(_normalise(v), np.nan))
        rows.append({"column": c, "dtype": str(raw.dtype),
                     "missing_%_incl_placeholders": round(100 * is_placeholder.mean(), 1),
                     "distinct_raw_spellings": int(raw[~is_placeholder].nunique()),
                     "distinct_after_cleaning": int(cleaned.nunique())})
    return pd.DataFrame(rows)


def print_quality_report(df: pd.DataFrame) -> None:
    print(f"Rows: {len(df):,}   Columns: {df.shape[1]}   Duplicate customer_ids: {int(df['customer_id'].duplicated().sum())}")
    print("\nNumeric columns (note the very different scales: min/median/max/std)")
    print(numeric_report(df).to_string(index=False))
    print("\nCategorical columns (inconsistent spelling + hidden missing values)")
    print(categorical_report(df).to_string(index=False))
