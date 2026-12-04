"""Reproducible synthetic retail data: sales (>= 500k rows), products, stores."""
from __future__ import annotations

import numpy as np
import pandas as pd

MIN_ROWS = 500_000
CATEGORIES = ["Grocery", "Electronics", "Apparel", "Home & Garden", "Toys", "Beauty", "Sports"]
REGIONS = ["North", "South", "East", "West", "Central"]
# Typical price level per category, so category pivots show real differences.
CATEGORY_PRICE = {"Grocery": 6, "Electronics": 220, "Apparel": 45, "Home & Garden": 60,
                  "Toys": 25, "Beauty": 18, "Sports": 70}


def make_products(rng: np.random.Generator, n_products: int = 500) -> pd.DataFrame:
    cat = rng.choice(CATEGORIES, n_products)
    base = np.array([CATEGORY_PRICE[c] for c in cat])
    list_price = np.round(base * rng.uniform(0.5, 1.8, n_products), 2)
    return pd.DataFrame({
        "product_id": np.arange(1, n_products + 1),
        "product_name": [f"Product {i:04d}" for i in range(1, n_products + 1)],
        "category": cat,
        "brand": rng.choice([f"Brand {c}" for c in "ABCDEFGH"], n_products),
        "unit_cost": np.round(list_price * rng.uniform(0.45, 0.8, n_products), 2),
        "list_price": list_price,
    })


def make_stores(rng: np.random.Generator, n_stores: int = 50) -> pd.DataFrame:
    return pd.DataFrame({
        "store_id": np.arange(1, n_stores + 1),
        "store_name": [f"Store {i:02d}" for i in range(1, n_stores + 1)],
        "region": rng.choice(REGIONS, n_stores),
        "city": [f"City {i % 20:02d}" for i in range(n_stores)],
        "size_sqft": rng.integers(4_000, 40_000, n_stores),
    })


def make_sales(rng: np.random.Generator, products: pd.DataFrame, stores: pd.DataFrame,
               n_rows: int) -> pd.DataFrame:
    """Deliberately 'naive' dtypes (int64 / float64 / object) like a raw CSV load.

    Includes two columns the analysis never uses (cashier_note, batch_code) so that
    dropping unused columns is part of the memory story.
    """
    days = pd.date_range("2023-01-01", "2024-12-31", freq="D")
    # Seasonal weights: autumn peak, weekend bump.
    doy = days.dayofyear.to_numpy()
    # sine term peaks in mid-November; weekends get an extra 25% weight
    w = 1 + 0.4 * np.sin((doy - 228) / 365 * 2 * np.pi) + 0.25 * (days.dayofweek >= 5)
    order_date = rng.choice(days.to_numpy(), size=n_rows, p=w / w.sum())

    # A few products and stores sell much more than the rest (heavy tail).
    pw = rng.pareto(1.3, len(products)) + 1
    prod_idx = rng.choice(len(products), size=n_rows, p=pw / pw.sum())
    product_id = products["product_id"].to_numpy()[prod_idx]
    list_price = products["list_price"].to_numpy()[prod_idx]
    category = products["category"].to_numpy()[prod_idx]

    sw = rng.uniform(0.5, 2.0, len(stores))
    store_id = rng.choice(stores["store_id"].to_numpy(), size=n_rows, p=sw / sw.sum())

    discount = rng.choice([0.0, 0.05, 0.10, 0.20], size=n_rows, p=[0.6, 0.2, 0.15, 0.05])
    price = np.round(list_price * (1 - discount), 2)
    quantity = np.clip(rng.poisson(2.0, n_rows), 1, 12)

    return pd.DataFrame({
        "sale_id": np.arange(1, n_rows + 1),
        "order_date": pd.to_datetime(order_date),
        "store_id": store_id,
        "product_id": product_id,
        "quantity": quantity,
        "price": price,
        "category": pd.Series(category, dtype=object),
        "cashier_note": pd.Series(np.full(n_rows, "no issues recorded"), dtype=object),
        "batch_code": pd.Series([f"B{v:06d}" for v in rng.integers(0, 10**6, n_rows)], dtype=object),
    })


def generate(n_rows: int = 600_000, seed: int = 42):
    """Return (sales, products, stores). Same seed -> identical data."""
    if n_rows < MIN_ROWS:
        raise ValueError(f"n_rows must be >= {MIN_ROWS:,} (got {n_rows:,})")
    rng = np.random.default_rng(seed)
    products, stores = make_products(rng), make_stores(rng)
    return make_sales(rng, products, stores, n_rows), products, stores
