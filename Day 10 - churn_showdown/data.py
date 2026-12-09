"""Business-style telecom churn data (generated with a fixed seed) and the shared train/test split."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

MIN_ROWS = 5_000
NUMERIC = ["tenure_months", "monthly_charge", "total_charges", "support_calls_6m",
           "late_payments_12m", "data_usage_gb", "num_services"]
CATEGORICAL = ["contract_type", "internet_service", "payment_method", "tech_support",
               "paperless_billing", "senior_citizen"]
FEATURES = NUMERIC + CATEGORICAL
TARGET = "churned"


def make_churn_data(n_rows: int = 8_000, seed: int = 42) -> pd.DataFrame:
    """Churn is driven by contract, tenure, support calls, price, fibre internet and late payments,
    including a few interactions, so tree ensembles have something non-linear to find."""
    if n_rows < MIN_ROWS:
        raise ValueError(f"n_rows must be >= {MIN_ROWS:,} (got {n_rows:,})")
    rng = np.random.default_rng(seed)

    contract = rng.choice(["Month-to-month", "One year", "Two year"], n_rows, p=[0.55, 0.25, 0.20])
    internet = rng.choice(["Fiber optic", "DSL", "None"], n_rows, p=[0.45, 0.35, 0.20])
    payment = rng.choice(["Electronic check", "Credit card", "Bank transfer", "Mailed check"], n_rows,
                         p=[0.35, 0.25, 0.25, 0.15])
    tech = np.where(internet == "None", "No", rng.choice(["Yes", "No"], n_rows, p=[0.4, 0.6]))
    paperless = rng.choice(["Yes", "No"], n_rows, p=[0.6, 0.4])
    senior = rng.choice(["Yes", "No"], n_rows, p=[0.16, 0.84])

    tenure = np.where(contract == "Month-to-month", rng.exponential(14, n_rows),
                      np.where(contract == "One year", rng.uniform(6, 60, n_rows), rng.uniform(12, 72, n_rows)))
    tenure = np.clip(tenure.round(), 1, 72)
    base = np.select([internet == "Fiber optic", internet == "DSL"], [75, 50], default=25)
    monthly = np.clip(base + rng.normal(0, 8, n_rows) + 5 * (tech == "Yes"), 18, 125).round(2)
    total = (monthly * tenure * rng.uniform(0.95, 1.05, n_rows)).round(2)
    calls = rng.poisson(np.where(internet == "Fiber optic", 1.6, 1.0) * np.where(tech == "Yes", 0.6, 1.2))
    late = rng.poisson(np.where(payment == "Electronic check", 1.0, 0.4))
    usage = np.clip(rng.lognormal(3.0, 0.7, n_rows) * np.where(internet == "None", 0.1, 1.0), 0, 500).round(1)
    n_serv = np.clip(rng.poisson(2.5, n_rows) + (internet != "None") + (tech == "Yes"), 0, 8)

    z = (-1.3
         + 1.5 * (contract == "Month-to-month") - 1.0 * (contract == "Two year")
         - 0.045 * tenure + 0.30 * np.minimum(calls, 6) + 0.020 * (monthly - 60)
         + 0.45 * (internet == "Fiber optic") + 0.25 * np.minimum(late, 4)
         - 0.40 * (tech == "Yes") + 0.25 * (senior == "Yes") + 0.15 * (payment == "Electronic check")
         + 0.6 * ((contract == "Month-to-month") & (tenure < 6))            # new + no commitment = very risky
         + 0.4 * ((internet == "Fiber optic") & (calls >= 3))               # fibre customers who call a lot
         - 0.04 * n_serv)
    churn = (rng.random(n_rows) < 1 / (1 + np.exp(-z))).astype(int)

    df = pd.DataFrame({
        "customer_id": np.arange(10_000, 10_000 + n_rows),
        "tenure_months": tenure, "monthly_charge": monthly, "total_charges": total,
        "support_calls_6m": calls, "late_payments_12m": late, "data_usage_gb": usage, "num_services": n_serv,
        "contract_type": contract, "internet_service": internet, "payment_method": payment,
        "tech_support": tech, "paperless_billing": paperless, "senior_citizen": senior, TARGET: churn})
    # realistic gaps: a few usage readings are missing
    df.loc[rng.random(n_rows) < 0.03, "data_usage_gb"] = np.nan
    return df


def validate(df: pd.DataFrame) -> None:
    missing = [c for c in FEATURES + [TARGET] if c not in df.columns]
    if missing:
        raise ValueError(f"dataset is missing columns: {missing}")
    if df[TARGET].isna().any() or not set(df[TARGET].unique()) <= {0, 1}:
        raise ValueError("target must be 0/1 with no missing values")
    if df["customer_id"].duplicated().any():
        raise ValueError("duplicate customer_id values")
    rate = df[TARGET].mean()
    if not 0.10 <= rate <= 0.45:
        raise ValueError(f"churn rate {rate:.1%} is outside the expected 10-45% range")


def split(df: pd.DataFrame, seed: int = 42):
    """ONE stratified split used by every model."""
    return train_test_split(df[FEATURES], df[TARGET], test_size=0.25, stratify=df[TARGET], random_state=seed)
