import functools
import time
from typing import Any, Callable, Optional

import pandas as pd

NUMERIC_COLUMNS = ["age", "salary"]
REQUIRED_COLUMNS = ["name"]


# ---------------------------------------------------------------------------
# Custom exception
# ---------------------------------------------------------------------------
class DataCleaningError(Exception):
    """Raised when a CSV file cannot be loaded or cleaned."""


# ---------------------------------------------------------------------------
# Decorators
# ---------------------------------------------------------------------------
def timer(func: Callable) -> Callable:
    """Print how long the decorated function took."""

    @functools.wraps(func)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        start = time.time()
        result = func(*args, **kwargs)
        print(f"[timer] {func.__name__} took {time.time() - start:.4f}s")
        return result

    return wrapper


def log_call(func: Callable) -> Callable:
    """Print the function name, its arguments and the size of the result."""

    @functools.wraps(func)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        shown = ["DataFrame" if isinstance(a, pd.DataFrame) else str(a)
                 for a in args]
        result = func(*args, **kwargs)
        size = len(result) if hasattr(result, "__len__") else "n/a"
        print(f"[log] {func.__name__}({', '.join(shown)}) "
              f"-> result size: {size}")
        return result

    return wrapper


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------
def create_sample_csv(path: str = "sample_data.csv") -> str:
    """Write a small CSV containing missing values and bad rows."""
    lines = [
        "id,name,age,city,salary",
        "1,alice johnson,29,chennai,52000",
        "2,BOB SMITH,34,  Coimbatore ,61000",
        "3,  carol   white,,chennai,58000",           # missing age
        "4,david lee,41,madurai,",                    # missing salary
        "5,eve adams,abc,Salem,47000",                # text in age
        "6,frank moore,-5,chennai,39000",             # impossible age
        "7,grace kim,27,coimbatore,not_available",    # text in salary
        "1,alice johnson,29,chennai,52000",           # duplicate row
        "9,henry ford,38,,72000",                     # missing city
        "10,,31,salem,45000",                         # missing name
        "11,irene clark,250,madurai,66000",           # impossible age
        "12,jack ryan,30,chennai,50000,EXTRA,FIELDS",  # malformed row
    ]
    with open(path, "w", encoding="utf-8") as file:
        file.write("\n".join(lines) + "\n")
    return path


@timer
@log_call
def load_csv(path: str) -> pd.DataFrame:
    """Load a CSV file. Rows with too many fields are skipped."""
    try:
        data = pd.read_csv(path, on_bad_lines="skip")
    except FileNotFoundError:
        raise DataCleaningError(f"File not found: {path}")
    except pd.errors.EmptyDataError:
        raise DataCleaningError(f"File is empty: {path}")
    if data.empty:
        raise DataCleaningError(f"File has no data rows: {path}")
    return data


@log_call
def fix_numbers(data: pd.DataFrame, columns: list) -> pd.DataFrame:
    """Turn columns into numbers; bad values like 'abc' become missing."""
    data = data.copy()
    for column in columns:
        if column not in data.columns:
            raise DataCleaningError(f"Column not found: {column}")
        data[column] = pd.to_numeric(data[column], errors="coerce")
        if data[column].isna().all():
            raise DataCleaningError(f"Column '{column}' has no valid numbers")
    return data


def tidy_text(value: Any) -> Any:
    """Remove extra spaces and use Title Case. Blank text becomes missing."""
    if not isinstance(value, str):
        return value
    cleaned = " ".join(value.split()).title()
    return cleaned if cleaned else None


def clean_text(data: pd.DataFrame, numeric_columns: list) -> pd.DataFrame:
    """Tidy every text column (functional style: list comprehension + map)."""
    data = data.copy()
    text_columns = [c for c in data.columns if c not in numeric_columns]
    for column in text_columns:
        data[column] = data[column].map(tidy_text)
    return data


@log_call
def remove_bad_rows(data: pd.DataFrame) -> pd.DataFrame:
    """Drop rows with no name, an impossible age or a negative salary."""
    data = data.dropna(subset=REQUIRED_COLUMNS)
    age_ok = data["age"].isna() | data["age"].between(0, 120)
    salary_ok = data["salary"].isna() | (data["salary"] >= 0)
    return data[age_ok & salary_ok]


def fill_missing(data: pd.DataFrame, numeric_columns: list) -> pd.DataFrame:
    """Fill missing numbers with the median and missing text with Unknown."""
    data = data.copy()
    for column in data.columns:
        if column in numeric_columns:
            data[column] = data[column].fillna(data[column].median())
        else:
            data[column] = data[column].fillna("Unknown")
    return data


# ---------------------------------------------------------------------------
# Main cleaning pipeline
# ---------------------------------------------------------------------------
@timer
def clean_data(data: pd.DataFrame) -> tuple:
    """Run all cleaning steps. Returns (clean_data, report_dictionary)."""
    report = {"rows_loaded": len(data)}

    data = fix_numbers(data, NUMERIC_COLUMNS)
    report["missing_before"] = int(data.isna().sum().sum())

    data = clean_text(data, NUMERIC_COLUMNS)
    before = len(data)
    data = remove_bad_rows(data)
    report["bad_rows_removed"] = before - len(data)

    before = len(data)
    data = data.drop_duplicates()
    report["duplicates_removed"] = before - len(data)

    if data.empty:
        raise DataCleaningError("No valid rows left after cleaning")
    data = fill_missing(data, NUMERIC_COLUMNS)
    report["rows_final"] = len(data)
    return data.reset_index(drop=True), report


def run(path: str) -> Optional[pd.DataFrame]:
    """Load and clean a CSV. Prints a message instead of crashing."""
    try:
        data = load_csv(path)
        clean, report = clean_data(data)
    except DataCleaningError as error:
        print(f"Could not clean the file -> {error}")
        return None
    print("\n=== Cleaning report ===")
    for key, value in report.items():
        print(f"{key:20}: {value}")
    print("\nCleaned data:")
    print(clean.to_string(index=False))
    clean.to_csv("cleaned_data.csv", index=False)
    print("\nSaved to cleaned_data.csv")
    return clean


if __name__ == "__main__":
    run(create_sample_csv())
