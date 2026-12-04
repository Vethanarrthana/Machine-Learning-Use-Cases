"""Loads named SQL queries from queries.sql and runs them into Pandas via SQLAlchemy."""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd
from sqlalchemy import text
from sqlalchemy.engine import Engine
from sqlalchemy.exc import SQLAlchemyError

SQL_FILE = Path(__file__).with_name("queries.sql")


def load_queries(path: Path = SQL_FILE) -> dict[str, str]:
    """Split the .sql file into {query_name: sql} using '-- name:' markers."""
    if not path.exists():
        raise FileNotFoundError(f"SQL file not found: {path}")
    parts = re.split(r"^-- name:\s*(\w+)\s*$", path.read_text(encoding="utf-8"), flags=re.M)
    queries = {parts[i]: parts[i + 1].strip() for i in range(1, len(parts), 2)}
    if not queries:
        raise ValueError("No '-- name:' queries found in SQL file")
    return queries


def run_query(engine: Engine, sql: str, name: str = "query") -> pd.DataFrame:
    try:
        with engine.connect() as conn:
            df = pd.read_sql_query(text(sql), conn)
    except SQLAlchemyError as exc:
        raise RuntimeError(f"Query '{name}' failed: {exc}") from exc
    if df.empty:
        raise ValueError(f"Query '{name}' returned no rows - was the database seeded?")
    return df


def load_all(engine: Engine) -> dict[str, pd.DataFrame]:
    return {name: run_query(engine, sql, name) for name, sql in load_queries().items()}


def validate(engine: Engine, data: dict[str, pd.DataFrame]) -> None:
    """Sanity checks on the data and on the query results; raise AssertionError on failure."""
    with engine.connect() as conn:
        n_orders = conn.execute(text("SELECT COUNT(*) FROM orders")).scalar()
        orphans = conn.execute(text(
            "SELECT COUNT(*) FROM orders o LEFT JOIN customers c "
            "ON c.customer_id = o.customer_id WHERE c.customer_id IS NULL")).scalar()
        bad_dates = conn.execute(text(
            "SELECT COUNT(*) FROM orders WHERE delivered_date < order_date")).scalar()
        plan = conn.execute(text(
            "EXPLAIN QUERY PLAN SELECT * FROM orders WHERE customer_id = 5")).fetchall()
    assert n_orders >= 5000, f"expected >= 5000 orders, found {n_orders}"
    assert orphans == 0, f"{orphans} orders reference a missing customer"
    assert bad_dates == 0, f"{bad_dates} orders delivered before they were placed"
    assert any("ix_orders_customer_date" in str(r) for r in plan), "index is not being used"
    m = data["monthly_revenue_trend"]
    assert m["running_revenue"].is_monotonic_increasing, "running total must never decrease"
    assert m["mom_growth_pct"].iloc[0] != m["mom_growth_pct"].iloc[0], "first LAG value must be NULL"
    assert data["top_customers_by_region"]["region_rank"].min() == 1
    assert data["delivery_performance_by_carrier"]["on_time_pct"].between(0, 100).all()
