"""Data-quality checks and merge validation. Raise DataValidationError on failure."""
from __future__ import annotations

import pandas as pd


class DataValidationError(Exception):
    pass


def check(condition: bool, message: str) -> None:
    if not condition:
        raise DataValidationError(message)


def validate_inputs(sales: pd.DataFrame, products: pd.DataFrame, stores: pd.DataFrame) -> None:
    required = {"order_date", "store_id", "product_id", "quantity", "price", "category"}
    check(required <= set(sales.columns), f"sales is missing columns: {required - set(sales.columns)}")
    check(products["product_id"].is_unique, "product_id is not unique in products")
    check(stores["store_id"].is_unique, "store_id is not unique in stores")
    check(sales[list(required)].notna().all().all(), "sales has missing values in required columns")
    check((sales["quantity"] > 0).all(), "sales has non-positive quantities")
    check((sales["price"] > 0).all(), "sales has non-positive prices")
    check(sales["product_id"].isin(products["product_id"]).all(), "sales has unknown product_id")
    check(sales["store_id"].isin(stores["store_id"]).all(), "sales has unknown store_id")


def safe_merge(sales: pd.DataFrame, products: pd.DataFrame, stores: pd.DataFrame) -> pd.DataFrame:
    """Left-merge dimensions onto sales and prove no rows were duplicated or lost."""
    n = len(sales)
    prod_cols = ["product_id", "product_name", "brand", "unit_cost", "category"]
    # validate="m:1" makes pandas itself raise if a dimension key is duplicated.
    merged = sales.merge(products[prod_cols], on="product_id", how="left",
                         validate="m:1", suffixes=("", "_product"))
    check(len(merged) == n, f"product merge changed row count: {n:,} -> {len(merged):,}")
    # The category recorded on the sale must agree with the product master.
    check((merged["category"] == merged["category_product"]).all(),
          "category on sales disagrees with product table")
    merged = merged.drop(columns="category_product")

    merged = merged.merge(stores[["store_id", "store_name", "region", "size_sqft"]], on="store_id",
                          how="left", validate="m:1")
    check(len(merged) == n, f"store merge changed row count: {n:,} -> {len(merged):,}")
    check(merged["region"].notna().all() and merged["unit_cost"].notna().all(),
          "merge left unmatched rows")
    print(f"Merge check OK: {n:,} sales rows -> {len(merged):,} merged rows (no duplicates, no orphans)")
    return merged
