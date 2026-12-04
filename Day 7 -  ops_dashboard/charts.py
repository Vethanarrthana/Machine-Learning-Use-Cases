"""All plotting code. Each function takes DataFrames only - no SQL here."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # headless-safe: write PNGs without needing a display
import matplotlib.pyplot as plt
import pandas as pd
import plotly.express as px
import seaborn as sns

sns.set_theme(style="whitegrid", context="notebook")


def _finish(fig, ax, title, xlabel, ylabel, insight, out: Path, name: str) -> Path:
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    fig.text(0.01, 0.005, f"Insight: {insight}", fontsize=9, style="italic", color="#333")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    path = out / f"{name}.png"
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def revenue_trend(m: pd.DataFrame, out: Path) -> tuple[Path, str]:
    fig, ax = plt.subplots(figsize=(10, 5))
    x = range(len(m))  # numeric positions avoid matplotlib's categorical-string warning
    ax.bar(x, m["revenue"], color="#9ecae1", label="Monthly revenue")
    ax.plot(x, m["moving_avg_3m"], color="#08519c", marker="o", label="3-month moving average")
    ax.set_xticks(list(x))
    ax.set_xticklabels(m["month"], rotation=60)
    ax.legend()
    peak = m.loc[m["revenue"].idxmax()]
    first, last = m["revenue"].iloc[:3].mean(), m["revenue"].iloc[-3:].mean()
    insight = (f"Revenue peaked in {peak['month']} ({peak['revenue']:,.0f}); "
               f"the last 3 months average {last / first:.1f}x the first 3.")
    return _finish(fig, ax, "Monthly Revenue Trend", "Month", "Revenue", insight, out, "01_revenue_trend"), insight


def delivery_time_distribution(d: pd.DataFrame, out: Path) -> tuple[Path, str]:
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.histplot(data=d, x="delivery_days", hue="region", multiple="stack", discrete=True, ax=ax)
    med = d.groupby("region")["delivery_days"].median()
    insight = (f"Median delivery is {med.min():.0f}-{med.max():.0f} days by region, with a long right tail "
               f"(95th percentile {d['delivery_days'].quantile(.95):.0f} days).")
    return _finish(fig, ax, "Delivery Time Distribution by Region", "Delivery time (days)", "Orders", insight, out, "02_delivery_distribution"), insight


def on_time_by_carrier(p: pd.DataFrame, out: Path) -> tuple[Path, str]:
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.barplot(data=p, x="region", y="on_time_pct", hue="carrier", ax=ax)
    ax.set_ylim(0, 115)
    ax.legend(ncol=4, loc="upper center", title=None)
    worst = p.loc[p["on_time_pct"].idxmin()]
    best = p.loc[p["on_time_pct"].idxmax()]
    insight = (f"Best: {best['carrier']} in {best['region']} ({best['on_time_pct']:.0f}% on time); "
               f"worst: {worst['carrier']} in {worst['region']} ({worst['on_time_pct']:.0f}%).")
    return _finish(fig, ax, "On-Time Delivery Rate by Region and Carrier", "Region", "On-time deliveries (%)", insight, out, "03_on_time_by_carrier"), insight


def order_value_outliers(d: pd.DataFrame, out: Path) -> tuple[Path, str]:
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.boxplot(data=d, x="segment", y="order_value", hue="segment", legend=False, ax=ax, flierprops={"markersize": 3})
    ax.set_yscale("log")
    q1, q3 = d["order_value"].quantile([0.25, 0.75])
    n_out = int((d["order_value"] > q3 + 1.5 * (q3 - q1)).sum())
    top_seg = d.groupby("segment")["order_value"].median().idxmax()
    insight = f"{n_out} orders ({n_out / len(d):.1%}) are statistical outliers; {top_seg} has the highest median basket."
    return _finish(fig, ax, "Order Value Outliers by Segment (log scale)", "Customer segment", "Order value (log scale)", insight, out, "04_order_value_outliers"), insight


def correlation_heatmap(d: pd.DataFrame, out: Path) -> tuple[Path, str]:
    cols = ["order_value", "items", "discount_pct", "shipping_cost", "delivery_days", "is_late"]
    corr = d[cols].corr()
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", vmin=-1, vmax=1, ax=ax)
    # delivery_days -> is_late is true by construction, so look at the other drivers
    drivers = corr["is_late"].drop(["is_late", "delivery_days"])
    pair = drivers.abs().idxmax()
    insight = (f"Excluding delivery time itself, lateness is most linked to '{pair}' "
               f"(r={drivers[pair]:.2f}); discount has r={drivers['discount_pct']:.2f}.")
    return _finish(fig, ax, "Correlation of Order Metrics", "Metric", "Metric", insight, out, "05_correlation_heatmap"), insight


def reorder_gap_distribution(g: pd.DataFrame, out: Path) -> tuple[Path, str]:
    gaps = g["days_since_prev_order"].dropna()
    gaps = gaps[gaps <= gaps.quantile(0.99)]
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.histplot(gaps, bins=40, kde=True, ax=ax, color="#31a354")
    insight = f"Median gap between repeat orders is {gaps.median():.0f} days - a natural window for re-engagement."
    return _finish(fig, ax, "Days Between a Customer's Consecutive Orders", "Days since previous order", "Orders", insight, out, "06_reorder_gaps"), insight


def top_customers_chart(t: pd.DataFrame, out: Path) -> tuple[Path, str]:
    top = t[t["region_rank"] == 1].sort_values("total_spend")
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.barh(top["region"] + " - " + top["name"], top["total_spend"], color="#fd8d3c")
    insight = f"The #1 customer per region spends {top['total_spend'].min():,.0f}-{top['total_spend'].max():,.0f}; losing one would hurt."
    return _finish(fig, ax, "Top Customer in Each Region (RANK = 1)", "Total spend", "Region - customer", insight, out, "07_top_customers"), insight


def interactive_delivery_scatter(d: pd.DataFrame, out: Path) -> Path:
    """Interactive Plotly chart: delivery days vs order value, hover for details."""
    sample = d.sample(min(2000, len(d)), random_state=1)
    fig = px.scatter(
        sample, x="order_value", y="delivery_days", color="carrier", symbol="is_late",
        hover_data=["order_id", "region", "segment", "items"], log_x=True,
        labels={"order_value": "Order value (log scale)", "delivery_days": "Delivery time (days)",
                "is_late": "Late (1) / on time (0)"},
        title="Interactive: Delivery Time vs Order Value (hover, zoom, click legend to filter)",
    )
    path = out / "08_interactive_delivery_scatter.html"
    fig.write_html(path, include_plotlyjs="cdn")
    return path
