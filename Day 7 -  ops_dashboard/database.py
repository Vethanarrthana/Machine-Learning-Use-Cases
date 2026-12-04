"""Schema (SQLAlchemy ORM) and reproducible synthetic data generation."""
from __future__ import annotations

import logging
from datetime import date, timedelta
from pathlib import Path

import numpy as np
from sqlalchemy import (Date, Float, ForeignKey, Index, Integer, String,
                        create_engine, func, select)
from sqlalchemy.engine import Engine
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, relationship

log = logging.getLogger(__name__)

REGIONS = ["North", "South", "East", "West"]
SEGMENTS = ["Consumer", "Corporate", "Small Business"]
CARRIERS = ["SwiftShip", "BlueDart Express", "QuickMove", "EcoFreight"]
MIN_ORDERS = 5_000


class Base(DeclarativeBase):
    pass


class Customer(Base):
    __tablename__ = "customers"
    customer_id: Mapped[int] = mapped_column(Integer, primary_key=True)
    name: Mapped[str] = mapped_column(String(60), nullable=False)
    region: Mapped[str] = mapped_column(String(10), nullable=False)
    segment: Mapped[str] = mapped_column(String(20), nullable=False)
    signup_date: Mapped[date] = mapped_column(Date, nullable=False)
    orders: Mapped[list["Order"]] = relationship(back_populates="customer")


class Order(Base):
    __tablename__ = "orders"
    order_id: Mapped[int] = mapped_column(Integer, primary_key=True)
    customer_id: Mapped[int] = mapped_column(ForeignKey("customers.customer_id"), nullable=False)
    order_date: Mapped[date] = mapped_column(Date, nullable=False)
    promised_date: Mapped[date] = mapped_column(Date, nullable=False)
    delivered_date: Mapped[date | None] = mapped_column(Date)  # NULL until delivered / if cancelled
    order_value: Mapped[float] = mapped_column(Float, nullable=False)
    items: Mapped[int] = mapped_column(Integer, nullable=False)
    discount_pct: Mapped[float] = mapped_column(Float, nullable=False)
    shipping_cost: Mapped[float] = mapped_column(Float, nullable=False)
    carrier: Mapped[str] = mapped_column(String(30), nullable=False)
    status: Mapped[str] = mapped_column(String(15), nullable=False)  # Delivered / Cancelled / In Transit
    customer: Mapped[Customer] = relationship(back_populates="orders")

    __table_args__ = (
        # Why: every analytics query joins/groups by customer and filters/sorts by date.
        # A composite (customer_id, order_date) index lets SQLite serve the PARTITION BY
        # customer ORDER BY date window (LAG) and the customer join without a full scan.
        Index("ix_orders_customer_date", "customer_id", "order_date"),
    )


def get_engine(db_path: str | Path = "operations.db") -> Engine:
    return create_engine(f"sqlite:///{db_path}", future=True)


def build_database(engine: Engine, n_customers: int = 600, n_orders: int = 6_000, seed: int = 42) -> None:
    """Drop and recreate tables, then fill them with reproducible synthetic data."""
    if n_orders < MIN_ORDERS:
        raise ValueError(f"n_orders must be >= {MIN_ORDERS} (got {n_orders})")
    rng = np.random.default_rng(seed)
    Base.metadata.drop_all(engine)
    Base.metadata.create_all(engine)

    start = date(2024, 1, 1)
    span_days = 700  # ~23 months of orders

    customers = [
        Customer(
            customer_id=i + 1,
            name=f"Customer {i + 1:04d}",
            region=str(rng.choice(REGIONS, p=[0.30, 0.25, 0.25, 0.20])),
            segment=str(rng.choice(SEGMENTS, p=[0.55, 0.20, 0.25])),
            signup_date=start - timedelta(days=int(rng.integers(0, 400))),
        )
        for i in range(n_customers)
    ]
    region_of = {c.customer_id: c.region for c in customers}
    segment_of = {c.customer_id: c.segment for c in customers}

    # Heavy-tailed customer activity: a few customers order far more often.
    weights = rng.pareto(1.6, n_customers) + 1
    weights /= weights.sum()
    cust_ids = rng.choice(np.arange(1, n_customers + 1), size=n_orders, p=weights)

    # Seasonal demand: more orders late in the year, plus mild growth.
    day_offsets = np.arange(span_days)
    season = 1 + 0.35 * np.sin((day_offsets % 365) / 365 * 2 * np.pi - 1.2) + day_offsets / span_days * 0.4
    day_choice = rng.choice(day_offsets, size=n_orders, p=season / season.sum())

    seg_mult = {"Consumer": 1.0, "Corporate": 2.6, "Small Business": 1.6}
    carrier_base = {"SwiftShip": 3.0, "BlueDart Express": 3.6, "QuickMove": 4.2, "EcoFreight": 5.5}
    region_delay = {"North": 0.0, "South": 0.3, "East": 0.9, "West": 0.2}  # East is slowest

    orders = []
    for k in range(n_orders):
        cid = int(cust_ids[k])
        odate = start + timedelta(days=int(day_choice[k]))
        items = int(rng.integers(1, 9))
        value = float(rng.lognormal(4.0, 0.55)) * items ** 0.6 * seg_mult[segment_of[cid]]
        if rng.random() < 0.012:                       # genuine outliers (bulk orders)
            value *= rng.uniform(5, 9)
        discount = float(rng.choice([0, 5, 10, 15, 20], p=[0.45, 0.2, 0.15, 0.12, 0.08]))
        value = round(value * (1 - discount / 100), 2)
        carrier = str(rng.choice(CARRIERS, p=[0.3, 0.3, 0.25, 0.15]))
        promised_days = int(rng.choice([3, 4, 5, 7], p=[0.25, 0.3, 0.3, 0.15]))
        promised = odate + timedelta(days=promised_days)

        roll = rng.random()
        if roll < 0.04:
            status, delivered = "Cancelled", None
        elif odate > start + timedelta(days=span_days - 8) and roll < 0.30:
            status, delivered = "In Transit", None
        else:
            mean = carrier_base[carrier] + region_delay[region_of[cid]] + 0.08 * items
            days = max(1, int(round(rng.gamma(shape=6, scale=mean / 6))))
            status, delivered = "Delivered", odate + timedelta(days=days)

        orders.append(Order(
            order_id=k + 1, customer_id=cid, order_date=odate, promised_date=promised,
            delivered_date=delivered, order_value=value, items=items, discount_pct=discount,
            shipping_cost=round(2 + 0.9 * items + float(rng.uniform(0, 3)), 2),
            carrier=carrier, status=status,
        ))

    with Session(engine) as s:
        s.add_all(customers)
        s.add_all(orders)
        s.commit()
        n_c = s.scalar(select(func.count(Customer.customer_id)))
        n_o = s.scalar(select(func.count(Order.order_id)))
    log.info("Database ready: %d customers, %d orders", n_c, n_o)
