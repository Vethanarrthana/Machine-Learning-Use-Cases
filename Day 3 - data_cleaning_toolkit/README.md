# Use case
Your team keeps rewriting the same helper code for loading and cleaning CSV files. Build a small, reusable Python utility module that loads a CSV file, cleans it and reports what it did. Generate a sample CSV in code (with some missing values and bad rows) so the module can be run anywhere.

# Your solution must have

A module with at least 4 functions, written to PEP8 style (clear names, docstrings, type hints, no function longer than about 40 lines).

At least 2 custom decorators, for example @timer (prints run time) and @log_call (logs name, arguments and result size).

Exception handling: a custom exception class, handling for a missing file, an empty file and bad values, and a graceful message instead of a crash.

Functional-programming style in at least one place (map/filter/comprehension or functools).

A requirements.txt or environment.yml (Conda or Poetry) and a README with how to run and a sample output.

A small test section (assert statements or pytest) showing the decorators and the error handling work.

# Reusable Data-Cleaning Utility Toolkit

A small Python module that **loads a CSV file, cleans it and reports what it
did**. It creates its own sample CSV (with missing values and bad rows), so it
runs anywhere with no extra files.

## Files
- `data_cleaner.py`: the toolkit
- `test_data_cleaner.py`: tests (decorators + error handling + full pipeline)
- `requirements.txt`: `pandas`, `pytest`

## How to run
```bash
pip install -r requirements.txt
python data_cleaner.py            # create sample CSV, clean it, print report
python test_data_cleaner.py       # run tests (no pytest needed)
python -m pytest -q               # or run tests with pytest
```

## What it does
1. `load_csv`: loads the file and skips malformed rows
2. `fix_numbers`: turns `abc` / `not_available` into missing values
3. `clean_text`: removes extra spaces and uses Title Case
4. `remove_bad_rows`: drops rows with no name, age outside 0-120, or negative salary
5. `drop_duplicates`: removes repeated rows
6. `fill_missing`: median for numbers, `Unknown` for text
7. Saves the result to `cleaned_data.csv` (small extra)

## Requirements checklist
| Requirement | Where |
|---|---|
| 4+ PEP8 functions with docstrings, type hints, under 40 lines | 9 functions + 2 decorators, all with type hints, longest 21 lines; `flake8` clean |
| 2+ custom decorators | `@timer` and `@log_call` |
| Custom exception class | `DataCleaningError` |
| Missing file / empty file / bad values handled | `load_csv` and `fix_numbers` raise it; `run()` prints a friendly message |
| Functional style | list comprehension + `map` in `clean_text` |
| requirements + README + sample output | this folder |
| Tests | `test_data_cleaner.py` (7 tests) |

## Sample output (`python data_cleaner.py`)
```text
[log] load_csv(sample_data.csv) -> result size: 11
[timer] load_csv took 0.0013s
[log] fix_numbers(DataFrame, ['age', 'salary']) -> result size: 11
[log] remove_bad_rows(DataFrame) -> result size: 8
[timer] clean_data took 0.0048s

=== Cleaning report ===
rows_loaded         : 11
missing_before      : 6
bad_rows_removed    : 3
duplicates_removed  : 1
rows_final          : 7

Cleaned data:
 id          name  age       city  salary
  1 Alice Johnson 29.0    Chennai 52000.0
  2     Bob Smith 34.0 Coimbatore 61000.0
  3   Carol White 34.0    Chennai 58000.0
  4     David Lee 41.0    Madurai 58000.0
  5     Eve Adams 34.0      Salem 47000.0
  7     Grace Kim 27.0 Coimbatore 58000.0
  9    Henry Ford 38.0    Unknown 72000.0

Saved to cleaned_data.csv
```
The sample has 12 data lines: 1 malformed line is skipped on load (so 11 rows
are loaded), 3 bad rows are removed (blank name, age -5, age 250) and 1
duplicate is removed.

## Error handling (friendly message, no crash)
```text
Could not clean the file -> File not found: nope.csv
Could not clean the file -> File is empty: empty.csv
```

## Tests
```text
$ python test_data_cleaner.py
PASSED  test_bad_values_error
PASSED  test_empty_file_error
PASSED  test_full_pipeline
PASSED  test_log_call_decorator
PASSED  test_missing_file_error
PASSED  test_run_prints_message_instead_of_crashing
PASSED  test_timer_decorator

All 7 tests passed.
```
