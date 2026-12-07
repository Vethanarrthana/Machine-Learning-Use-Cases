"""Problems injected on purpose:
  * missing values (different rates per column, some with placeholder text like "N/A")
  * numeric outliers (impossible ages, extreme incomes/balances/transaction counts)
  * inconsistent category spelling, case, whitespace and abbreviations
  * numeric columns on very different scales (age ~40, income ~50,000, balance ~15,000)
The binary target `churned` is generated from the CLEAN values, before corruption.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

MIN_ROWS = 2_000

# Messy spellings for each clean value (the preprocessing code does not import these).
VARIANTS = {
    "gender": {
        "Male": ["Male", "male", "MALE", "M", "m", " male", "Male "],
        "Female": ["Female", "female", "FEMALE", "F", "f", "fem", "Female "],
        "Other": ["Other", "other", "Non-binary", "non binary"],
    },
    "employment_status": {
        "Employed": ["Employed", "employed", "EMPLOYED", "Full-time", "full time", "emp."],
        "Self-employed": ["Self-employed", "self employed", "Self Employed", "self_employed", "Selfemployed"],
        "Unemployed": ["Unemployed", "unemployed", "UNEMPLOYED", "jobless"],
        "Retired": ["Retired", "retired", "RETIRED", "pensioner"],
    },
    "education": {
        "High School": ["High School", "high school", "HS", "highschool", "High-School"],
        "Bachelor": ["Bachelor", "Bachelors", "bachelor's", "BSc", "Bachelors Degree"],
        "Master": ["Master", "Masters", "master's", "MSc"],
        "PhD": ["PhD", "phd", "Ph.D", "Doctorate"],
    },
    "region": {
        "North": ["North", "north", "NORTH", "N", "North "],
        "South": ["South", "south", "SOUTH", "S", " south"],
        "East": ["East", "east", "EAST", "E"],
        "West": ["West", "west", "WEST", "W", "West "],
        "Central": ["Central", "central", "CENTRAL", "C"],
    },
    "has_credit_card": {
        "Yes": ["Yes", "yes", "Y", "y", "1", "TRUE", "true"],
        "No": ["No", "no", "N", "n", "0", "FALSE", "false"],
    },
}
PLACEHOLDERS = ["N/A", "?", "unknown", "", "none", "-"]


def _messify(rng: np.random.Generator, clean: np.ndarray, col: str, missing_rate: float) -> pd.Series:
    """Replace each clean category by a random messy spelling, then blank out some values."""
    out = np.array([rng.choice(VARIANTS[col][v]) for v in clean], dtype=object)
    miss = rng.random(len(out)) < missing_rate
    placeholder = rng.random(len(out)) < 0.5
    out[miss & placeholder] = rng.choice(PLACEHOLDERS, (miss & placeholder).sum())
    out[miss & ~placeholder] = np.nan
    return pd.Series(out, dtype=object)


def _inject(rng, s: np.ndarray, missing: float, outlier: float, mult=(8, 20)) -> np.ndarray:
    s = s.astype(float).copy()
    out = rng.random(len(s)) < outlier
    s[out] *= rng.uniform(*mult, out.sum())
    s[rng.random(len(s)) < missing] = np.nan
    return s


def generate_raw_customers(n_rows: int = 3_000, seed: int = 42) -> pd.DataFrame:
    if n_rows < MIN_ROWS:
        raise ValueError(f"n_rows must be >= {MIN_ROWS:,} (got {n_rows:,})")
    rng = np.random.default_rng(seed)

    age = np.clip(rng.normal(42, 12, n_rows), 18, 85).round()
    education = rng.choice(["High School", "Bachelor", "Master", "PhD"], n_rows, p=[0.35, 0.40, 0.20, 0.05])
    employment = np.where(
        (age > 65) & (rng.random(n_rows) < 0.8), "Retired",
        rng.choice(["Employed", "Self-employed", "Unemployed", "Retired"], n_rows, p=[0.62, 0.18, 0.12, 0.08]))
    gender = rng.choice(["Male", "Female", "Other"], n_rows, p=[0.48, 0.49, 0.03])
    region = rng.choice(["North", "South", "East", "West", "Central"], n_rows)
    card = rng.choice(["Yes", "No"], n_rows, p=[0.7, 0.3])

    edu_mult = pd.Series(education).map({"High School": 0.8, "Bachelor": 1.0, "Master": 1.4, "PhD": 1.8}).to_numpy()
    emp_mult = pd.Series(employment).map({"Employed": 1.0, "Self-employed": 1.2, "Unemployed": 0.3, "Retired": 0.6}).to_numpy()
    income = rng.lognormal(np.log(52_000), 0.45, n_rows) * edu_mult * emp_mult
    balance = income * rng.uniform(0.0, 0.8, n_rows) + rng.normal(0, 3_000, n_rows)   # can be negative
    credit = np.clip(600 + (income - 52_000) / 1_000 + (age - 42) + rng.normal(0, 45, n_rows), 300, 850).round()
    tenure = np.round(np.clip(age - 18, 0, None) * rng.uniform(0, 0.5, n_rows), 1)
    products = rng.integers(1, 5, n_rows)
    txn = rng.poisson(25, n_rows)

    # Target from the clean values: low balance/credit, few products, unemployment, short tenure -> churn.
    z = (-0.00006 * balance - 0.008 * (credit - 600) - 0.35 * products - 0.05 * tenure
         + 1.0 * (employment == "Unemployed") - 0.02 * (txn - 25) + 0.9)
    churned = (rng.random(n_rows) < 1 / (1 + np.exp(-z))).astype(int)

    # ---- corrupt: outliers + missing values + messy text ----
    age_c = age.copy()
    bad = rng.random(n_rows) < 0.006
    age_c[bad] = rng.uniform(150, 250, bad.sum())                 # impossible ages
    age_c[rng.random(n_rows) < 0.04] = np.nan

    df = pd.DataFrame({
        "customer_id": np.arange(100_000, 100_000 + n_rows),
        "age": age_c,
        "annual_income": _inject(rng, income, missing=0.08, outlier=0.015).round(2),
        "account_balance": _inject(rng, balance, missing=0.06, outlier=0.012).round(2),
        "credit_score": _inject(rng, credit, missing=0.12, outlier=0.0),
        "tenure_years": _inject(rng, tenure, missing=0.03, outlier=0.0),
        "num_products": products.astype(float),
        "monthly_txn_count": _inject(rng, txn.astype(float), missing=0.05, outlier=0.01, mult=(6, 12)).round(),
        "gender": _messify(rng, gender, "gender", 0.04),
        "employment_status": _messify(rng, employment, "employment_status", 0.05),
        "education": _messify(rng, education, "education", 0.07),
        "region": _messify(rng, region, "region", 0.03),
        "has_credit_card": _messify(rng, card, "has_credit_card", 0.03),
        "churned": churned,
    })
    return df
