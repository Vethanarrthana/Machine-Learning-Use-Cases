"""Entry point: build DB -> run SQL -> validate -> charts -> insights.

Usage:  python main.py [--db operations.db] [--orders 6000] [--seed 42]
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import analysis
import charts
from database import build_database, get_engine

OUT = Path(__file__).with_name("outputs")


def manager_insights(data) -> list[str]:
    carriers = data["delivery_performance_by_carrier"]
    by_region = carriers.groupby("region").apply(
        lambda g: (g["on_time_pct"] * g["delivered_orders"]).sum() / g["delivered_orders"].sum(),
        include_groups=False)
    worst_region = by_region.idxmin()
    worst = carriers.loc[carriers["on_time_pct"].idxmin()]
    best = carriers.loc[carriers["on_time_pct"].idxmax()]

    m = data["monthly_revenue_trend"]
    peak = m.loc[m["revenue"].idxmax()]

    t = data["top_customers_by_region"]
    share = t.groupby("region")["total_spend"].sum().sum()

    return [
        f"DELIVERY: {worst_region} has the lowest on-time rate ({by_region[worst_region]:.1f}%). "
        f"{worst['carrier']} in {worst['region']} is the weakest lane ({worst['on_time_pct']:.1f}% on time) vs "
        f"{best['carrier']} in {best['region']} ({best['on_time_pct']:.1f}%) -> shift volume or renegotiate SLAs.",
        f"DEMAND: revenue peaks in {peak['month']} ({peak['revenue']:,.0f}). Plan carrier capacity and stock "
        f"ahead of that season to avoid late deliveries.",
        f"CUSTOMERS: the top 5 customers in each region account for {share:,.0f} in spend. "
        f"Assign account managers and prioritise their shipments.",
    ]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Customer orders & delivery exploratory dashboard")
    ap.add_argument("--db", default="operations.db")
    ap.add_argument("--orders", type=int, default=6000, help="number of orders (min 5000)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    try:
        engine = get_engine(args.db)
        build_database(engine, n_orders=args.orders, seed=args.seed)
        data = analysis.load_all(engine)
        analysis.validate(engine, data)
    except (ValueError, RuntimeError, AssertionError, FileNotFoundError) as exc:
        logging.error("FAILED: %s", exc)
        return 1

    for name, df in data.items():
        print(f"\n=== {name} ({len(df)} rows) ===")
        print(df.head(6).to_string(index=False))

    OUT.mkdir(exist_ok=True)
    detail = data["order_detail"]
    results = [
        charts.revenue_trend(data["monthly_revenue_trend"], OUT),
        charts.delivery_time_distribution(detail, OUT),
        charts.on_time_by_carrier(data["delivery_performance_by_carrier"], OUT),
        charts.order_value_outliers(detail, OUT),
        charts.correlation_heatmap(detail, OUT),
        charts.reorder_gap_distribution(data["customer_reorder_gaps"], OUT),
        charts.top_customers_chart(data["top_customers_by_region"], OUT),
    ]
    html = charts.interactive_delivery_scatter(detail, OUT)

    print("\n=== Chart insights ===")
    for path, insight in results:
        print(f"- {path.name}: {insight}")
    print(f"- {html.name}: open in a browser (interactive Plotly)")

    print("\n=== 3 insights a manager can act on ===")
    for i, line in enumerate(manager_insights(data), 1):
        print(f"{i}. {line}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
