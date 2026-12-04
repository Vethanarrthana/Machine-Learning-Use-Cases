"""Entry point.  Usage:  python main.py [--rows 600000] [--seed 42]"""
from __future__ import annotations

import argparse
import sys

import pandas as pd

import benchmark
import business_questions as bq
import memory_optimization as mo
from data_generation import generate
from validation import DataValidationError, safe_merge, validate_inputs

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 20)
pd.set_option("display.float_format", lambda v: f"{v:,.2f}")


def section(title: str) -> None:
    print(f"\n{'=' * 8} {title} {'=' * 8}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Large sales data wrangling with memory optimisation")
    ap.add_argument("--rows", type=int, default=600_000, help="sales rows (min 500,000)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)

    try:
        section("1. Generate data")
        sales, products, stores = generate(args.rows, args.seed)
        print(f"sales {sales.shape}, products {products.shape}, stores {stores.shape} (seed={args.seed})")
        validate_inputs(sales, products, stores)
        print("Input validation OK")

        section("2. Merge + row-count check")
        merged = safe_merge(sales, products, stores)

        section("3. Memory optimisation (before vs after)")
        optimised = mo.optimize(merged)
        mo.assert_same_results(merged, optimised)
        print(mo.memory_table(merged, optimised).to_string(index=False))
        print("Result check OK: revenue, ids and quantities unchanged after optimisation")

        data = bq.add_metrics(optimised)

        section("4. Business questions")
        print("\nQ1. Monthly revenue per store (resample) - first 6 months x first 5 stores")
        print(bq.q1_monthly_revenue_per_store(data).iloc[:6, :5])
        print("\nQ2. Top 10 products by revenue (groupby)")
        print(bq.q2_top_products(data).to_string(index=False))
        print("\nQ3. Revenue by region x category (pivot_table)")
        print(bq.q3_region_category_pivot(data).to_string())
        print("\nQ4. Company-wide month-over-month growth (resample + pct_change) - last 6 months")
        print(bq.q4_month_over_month(data).tail(6))
        print("\nQ5. Best store per region (groupby + idxmax)")
        print(bq.q5_best_store_per_region(data).to_string(index=False))
        print("\nQ6. Revenue by weekday (groupby on datetime)")
        print(bq.q6_weekday_pattern(data))

        section("5. Vectorised vs loop timing")
        print(benchmark.run_benchmark(data).to_string(index=False))
    except (ValueError, DataValidationError) as exc:
        print(f"FAILED: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
