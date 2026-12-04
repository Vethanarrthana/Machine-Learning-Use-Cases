"""Business questions answered with groupby, pivot_table and time-based resampling.

Every function takes the merged (and optimised) DataFrame and returns a DataFrame.
Revenue is computed in float64 so float32 price columns do not lose accuracy in sums.
"""
from __future__ import annotations

import pandas as pd


def add_metrics(df: pd.DataFrame) -> pd.DataFrame:
    """Vectorised revenue / profit columns (float64)."""
    out = df.copy()
    qty = out["quantity"].astype("float64")
    out["revenue"] = qty * out["price"].astype("float64")
    out["profit"] = out["revenue"] - qty * out["unit_cost"].astype("float64")
    return out


def q1_monthly_revenue_per_store(df: pd.DataFrame) -> pd.DataFrame:
    """Resampling: revenue per store per month (rows = month, columns = store)."""
    monthly = (df.set_index("order_date")
                 .groupby("store_id", observed=True)["revenue"]
                 .resample("MS").sum()
                 .unstack("store_id"))
    return monthly


def q2_top_products(df: pd.DataFrame, n: int = 10) -> pd.DataFrame:
    """groupby: top-N products by revenue with units, profit and margin."""
    g = (df.groupby(["product_id", "product_name", "category"], observed=True)
           .agg(units=("quantity", "sum"), revenue=("revenue", "sum"), profit=("profit", "sum"))
           .nlargest(n, "revenue"))
    g["margin_%"] = (100 * g["profit"] / g["revenue"]).round(1)
    return g.round(2).reset_index()


def q3_region_category_pivot(df: pd.DataFrame) -> pd.DataFrame:
    """pivot_table: revenue by region (rows) and category (columns) with totals."""
    return df.pivot_table(index="region", columns="category", values="revenue",
                          aggfunc="sum", margins=True, margins_name="TOTAL", observed=True).round(0)


def q4_month_over_month(df: pd.DataFrame) -> pd.DataFrame:
    """Resampling + pct_change: company-wide monthly revenue and growth."""
    m = df.set_index("order_date")["revenue"].resample("MS").sum().to_frame("revenue")
    m["mom_growth_%"] = (m["revenue"].pct_change() * 100).round(1)
    m["rolling_3m_avg"] = m["revenue"].rolling(3).mean().round(0)
    m["revenue"] = m["revenue"].round(0)
    return m


def q5_best_store_per_region(df: pd.DataFrame) -> pd.DataFrame:
    """groupby + idxmax: highest-revenue store in each region and its share of the region."""
    per_store = df.groupby(["region", "store_name"], observed=True)["revenue"].sum().reset_index()
    per_store["region_share_%"] = (100 * per_store["revenue"]
                                   / per_store.groupby("region", observed=True)["revenue"].transform("sum")).round(1)
    best = per_store.loc[per_store.groupby("region", observed=True)["revenue"].idxmax()]
    best = best.sort_values("revenue", ascending=False).reset_index(drop=True)
    best["revenue"] = best["revenue"].round(0)
    return best


def q6_weekday_pattern(df: pd.DataFrame) -> pd.DataFrame:
    """groupby on a datetime accessor: which weekday earns the most?"""
    g = df.groupby(df["order_date"].dt.day_name(), observed=True)["revenue"].agg(["sum", "mean"])
    order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    return g.reindex(order).round(0).rename(columns={"sum": "total_revenue", "mean": "avg_line_value"})
