# Use case
A retailer sends you a large sales table (at least 500,000 rows) plus a product table and a store table. Generate them in code with a fixed seed. Wrangle them into answers a manager can use, and show how you reduced memory.

# Your solution must have
Generate at least 500,000 sales rows with order date, store id, product id, quantity, price and a text category column.

Merge sales with the product and store tables and check the merge row count (no accidental duplicates).

At least 4 business questions answered with groupby, a pivot table and time-based resampling (for example monthly revenue per store, top 10 products, region by category pivot).

Memory optimization: report memory usage before and after (downcast numeric types, category dtype, drop unused columns) with a table showing the saving.

A comparison of a vectorized NumPy/Pandas operation against a Python loop with timing.

A README with how to run and a sample output.

# Large Sales Data Wrangling with Memory Optimization

A retailer's sales table (600,000 rows) plus product (500) and store (50) tables are generated in code
with a fixed seed, merged safely, wrangled into manager-ready answers, and shrunk from **~270 MB to ~18 MB (93% saved)**.

## How to run

```bash
pip install -r requirements.txt
python main.py                          # defaults: 600,000 rows, seed 42
python main.py --rows 1000000 --seed 7  # optional
```
Python 3.10+, pandas 2.x or 3.x. Runtime is under a minute on a typical laptop (much of it is the deliberately slow
`iterrows` timing). No input files are needed; all data is generated. `--rows` below 500,000 is rejected.

## Project structure

| File | Purpose |
|---|---|
| `data_generation.py` | Seeded generator for `sales`, `products`, `stores` (naive int64/float64/text dtypes, two unused columns) |
| `validation.py` | Input checks and `safe_merge` (row-count, key, and consistency checks) |
| `memory_optimization.py` | `optimize()`, before/after memory table, `assert_same_results()` |
| `business_questions.py` | Six questions using groupby, pivot_table, resample |
| `benchmark.py` | Vectorised vs Python loop vs `iterrows`, with timing and correctness check |
| `main.py` | Orchestration and printed report |
| `sample_output.txt` | Output of one full run |

## What each requirement maps to

- **500k+ rows with date, store, product, quantity, price, text category:** `data_generation.make_sales` (seed via `np.random.default_rng`).
- **Merge with row-count check:** `validation.safe_merge` uses `validate="m:1"` (pandas raises on duplicate dimension keys),
  asserts the row count is unchanged after each merge, checks there are no unmatched rows, and checks the `category`
  recorded on each sale agrees with the product table.
- **Business questions (groupby, pivot, resampling):**
  1. Monthly revenue per store - `groupby` + `resample("MS")` + `unstack`
  2. Top 10 products by revenue, units, profit and margin - `groupby().agg()` + `nlargest`
  3. Revenue by region x category - `pivot_table` with totals
  4. Company-wide month-over-month growth and 3-month rolling average - `resample` + `pct_change` + `rolling`
  5. Best store per region and its share of the region - `groupby` + `idxmax` + `transform`
  6. Revenue by weekday - `groupby` on `dt.day_name()`
- **Memory optimisation:** unused columns dropped, integers downcast to the smallest unsigned type, floats to float32,
  low-cardinality text to `category`. A per-column before/after table is printed. `assert_same_results` proves total revenue
  (relative tolerance 1e-6 for float32), ids and quantities are unchanged. Revenue is always computed in float64 so
  float32 prices cannot accumulate rounding error in sums.
- **Vectorised vs loop:** total revenue computed with NumPy, a Python `for` loop over `zip`, and `DataFrame.iterrows`
  (timed on 20,000 rows and scaled up because it is so slow). Results are asserted equal.

## Error handling

Bad `--rows` (ValueError), missing columns, nulls, non-positive quantity or price, unknown product/store ids,
duplicate dimension keys, changed row counts and category mismatches all raise a clear error. `main` prints
`FAILED: <reason>` and exits with code 1.

## Findings (from the sample run)

- Memory fell from 269.97 MB to 18.34 MB. Text columns dominated: the two unused text columns alone were about 70 MB, and the
  text columns converted to `category` shrank by 96-98%.
- Electronics produce about half of total revenue ($46.7M of $90.3M) and 8 of the top 10 products are electronics; grocery is under 2%.
- Revenue builds through the year to an autumn peak and flattens in November-December; weekends earn more than weekdays.
- The vectorised version is roughly 15-20x faster than a plain Python loop and thousands of times faster than `iterrows`
  (exact timings vary by machine).

## Sample output (`python main.py`)

```
======== 1. Generate data ========
sales (600000, 9), products (500, 6), stores (50, 5) (seed=42)
Input validation OK

======== 2. Merge + row-count check ========
Merge check OK: 600,000 sales rows -> 600,000 merged rows (no duplicates, no orphans)

======== 3. Memory optimisation (before vs after) ========
      column   dtype_before    dtype_after  MB_before  MB_after  saved_%
     sale_id          int64         uint32       4.58      2.29    50.00
  order_date datetime64[us] datetime64[us]       4.58      4.58     0.00
    store_id          int64          uint8       4.58      0.57    87.50
  product_id          int64         uint16       4.58      1.14    75.00
    quantity          int64          uint8       4.58      0.57    87.50
       price        float64        float32       4.58      2.29    50.00
    category         object       category      32.54      0.57    98.20
cashier_note         object        dropped      38.34      0.00   100.00
  batch_code         object        dropped      32.04      0.00   100.00
product_name            str       category      34.90      1.17    96.60
       brand            str       category      32.04      0.57    98.20
   unit_cost        float64        float32       4.58      2.29    50.00
  store_name            str       category      32.62      0.57    98.20
      region            str       category      30.86      0.57    98.10
   size_sqft          int64         uint16       4.58      1.14    75.00
       TOTAL                                   269.97     18.34    93.20
Result check OK: revenue, ids and quantities unchanged after optimisation

======== 4. Business questions ========

Q1. Monthly revenue per store (resample) - first 6 months x first 5 stores
store_id           1         2          3         4          5
order_date                                                    
2023-01-01 48,382.36 91,915.55 116,869.55 99,726.16 113,144.25
2023-02-01 46,226.92 64,473.54  83,092.85 81,715.11 100,657.30
2023-03-01 37,563.61 60,265.82  87,905.92 59,378.65  93,680.58
2023-04-01 38,499.10 40,639.22  74,499.38 51,970.29  67,616.28
2023-05-01 26,616.73 45,364.73  64,297.48 48,046.66  62,501.34
2023-06-01 33,826.40 53,951.60  60,847.84 52,407.33  67,273.17

Q2. Top 10 products by revenue (groupby)
 product_id product_name      category  units      revenue       profit  margin_%
         97 Product 0097   Electronics  14219 5,225,495.03 2,376,007.52     45.50
        339 Product 0339   Electronics  29123 4,631,432.15   996,590.59     21.50
        230 Product 0230   Electronics  11825 2,597,093.53 1,328,980.56     51.20
        262 Product 0262   Electronics   7431 2,515,117.35   975,934.29     38.80
        362 Product 0362        Sports  25232 2,301,095.99   913,335.99     39.70
         32 Product 0032   Electronics  12477 1,947,802.08   529,791.01     27.20
        350 Product 0350   Electronics   6833 1,897,738.30   932,577.05     49.10
        253 Product 0253   Electronics   3836 1,381,059.30   678,649.34     49.10
         78 Product 0078   Electronics   5202 1,318,210.39   470,076.34     35.70
        284 Product 0284 Home & Garden  13137 1,013,732.60   308,012.95     30.40

Q3. Revenue by region x category (pivot_table)
category      Apparel       Beauty   Electronics      Grocery  Home & Garden        Sports         Toys         TOTAL
region                                                                                                               
Central  1,369,638.00   641,107.00  7,569,802.00   184,071.00   2,116,635.00  2,061,937.00   687,880.00 14,631,072.00
East     1,518,155.00   702,322.00  8,482,435.00   206,574.00   2,358,646.00  2,287,992.00   758,183.00 16,314,308.00
North    1,702,122.00   801,507.00  9,379,859.00   234,622.00   2,649,025.00  2,593,907.00   844,283.00 18,205,324.00
South    2,069,005.00   943,157.00 11,319,536.00   276,748.00   3,120,711.00  3,081,844.00 1,021,711.00 21,832,711.00
West     1,798,884.00   834,457.00  9,991,573.00   243,695.00   2,805,906.00  2,751,762.00   899,287.00 19,325,566.00
TOTAL    8,457,805.00 3,922,551.00 46,743,205.00 1,145,710.00  13,050,924.00 12,777,442.00 4,211,345.00 90,308,981.00

Q4. Company-wide month-over-month growth (resample + pct_change) - last 6 months
                revenue  mom_growth_%  rolling_3m_avg
order_date                                           
2024-07-01 3,086,177.00         21.80    2,660,161.00
2024-08-01 3,867,705.00         25.30    3,162,423.00
2024-09-01 4,400,088.00         13.80    3,784,657.00
2024-10-01 5,005,075.00         13.70    4,424,289.00
2024-11-01 5,074,413.00          1.40    4,826,525.00
2024-12-01 5,022,566.00         -1.00    5,034,018.00

Q5. Best store per region (groupby + idxmax)
 region store_name      revenue  region_share_%
  North   Store 27 2,753,079.00           15.10
  South   Store 41 2,707,143.00           12.40
   East   Store 07 2,640,502.00           16.20
Central   Store 36 2,540,632.00           17.40
   West   Store 05 2,471,394.00           12.80

Q6. Revenue by weekday (groupby on datetime)
            total_revenue  avg_line_value
order_date                               
Monday      12,133,783.00          151.00
Tuesday     12,189,240.00          151.00
Wednesday   11,909,672.00          150.00
Thursday    12,004,426.00          151.00
Friday      12,015,676.00          150.00
Saturday    14,853,174.00          150.00
Sunday      15,203,011.00          151.00

======== 5. Vectorised vs loop timing ========
                                    method  milliseconds  speedup_vs_vectorised  total_revenue
                          NumPy vectorised          0.72                   1.00  90,308,981.19
                     Python for-loop (zip)         13.98                  19.40  90,308,981.19
DataFrame.iterrows (est. from 20,000 rows)      9,136.67              12,655.10            NaN
```
