# Use case

An operations team wants to understand customer orders and delivery performance. Create a small SQLite database in code (use SQLAlchemy; PostgreSQL or MySQL is optional), query it with advanced SQL and explore the results visually.

# Your solution must have

Create at least 2 related tables (for example orders and customers) with at least 5,000 order rows, using SQLAlchemy, and add an index with a short comment on why.

At least 3 SQL queries using a window function (RANK, running total or LAG) and at least 1 CTE, loaded into Pandas with SQLAlchemy.

At least 5 visualizations with Matplotlib/Seaborn and at least 1 interactive Plotly chart (distribution, trend, comparison, correlation, outliers), each with a title, labelled axes and a one-line insight.

A short summary of 3 insights a manager can act on.

Clean structure: the SQL kept in clearly named strings or a .sql file, not mixed into plotting code.

A README with how to run and a sample output (screenshots of charts are welcome).

# Customer Orders & Delivery Performance - Exploratory Dashboard

An operations team wants to know **how orders and deliveries are performing**. This project builds a
SQLite database with SQLAlchemy (600 customers, 6,000 orders), explores it with advanced SQL
(window functions + CTEs), loads results into Pandas, and visualises them with Matplotlib, Seaborn and Plotly.

## How to run

```bash
pip install -r requirements.txt
python main.py                      # builds operations.db, runs queries, writes charts to outputs/
python main.py --orders 10000 --seed 7   # optional: more rows / different random data
```

Requires Python 3.10+. Everything is generated in code (no download needed). Open
`outputs/08_interactive_delivery_scatter.html` in a browser for the interactive chart.

## Project structure

| File          | Purpose                                                                                   |
| ------------- | ----------------------------------------------------------------------------------------- |
| `database.py` | SQLAlchemy models (`customers`, `orders`), index, reproducible data generator             |
| `queries.sql` | **All SQL**, as named queries (`-- name: ...`), kept apart from plotting code             |
| `analysis.py` | Loads named queries, runs them into Pandas via SQLAlchemy, validates results              |
| `charts.py`   | Seven Matplotlib/Seaborn charts + one interactive Plotly chart (DataFrames in, files out) |
| `main.py`     | Orchestration, console report, manager insights                                           |
| `outputs/`    | Generated PNG charts, Plotly HTML, `sample_output.txt`                                    |

## Data model

- `customers(customer_id PK, name, region, segment, signup_date)`
- `orders(order_id PK, customer_id FK -> customers, order_date, promised_date, delivered_date, order_value, items, discount_pct, shipping_cost, carrier, status)`
- **Index** `ix_orders_customer_date (customer_id, order_date)`: every query joins or groups by customer and the `LAG`/`RANK`
  windows partition by customer ordered by date, so the index avoids full table scans. `validate()` checks via
  `EXPLAIN QUERY PLAN` that SQLite really uses it.

Data is synthetic but deliberately realistic: heavy-tailed customer activity, seasonality, ~1% bulk-order outliers,
carrier and regional delivery differences, ~4% cancellations, and a few recent orders still "In Transit". The seed
makes runs reproducible.

## SQL (in `queries.sql`)

| Query                             | Window function(s)                                                                                                    | CTE                         |
| --------------------------------- | --------------------------------------------------------------------------------------------------------------------- | --------------------------- |
| `monthly_revenue_trend`           | `LAG` (month-over-month growth), `SUM() OVER` (running total), `AVG() OVER ROWS 2 PRECEDING` (3-month moving average) | `monthly_orders`            |
| `top_customers_by_region`         | `RANK() OVER (PARTITION BY region ...)`                                                                               | `customer_totals`, `ranked` |
| `delivery_performance_by_carrier` | `RANK()` of carriers by on-time rate within region                                                                    | `order_level`               |
| `customer_reorder_gaps`           | `LAG` per customer (days between orders)                                                                              | -                           |
| `order_detail`                    | - (flat join feeding distribution/correlation/outlier charts)                                                         | -                           |

## Validation and error handling

- `build_database` rejects fewer than 5,000 orders (`ValueError`).
- `load_queries` raises a clear error if `queries.sql` is missing or has no named queries.
- `run_query` wraps `SQLAlchemyError` with the query name and rejects empty results.
- `validate()` asserts: >= 5,000 orders, no orphan foreign keys, no delivery before order date, index used by the
  planner, running total never decreases, first `LAG` is NULL, ranks start at 1, on-time % within 0-100.
- `main` returns exit code 1 with a readable message on any failure.

## Visualisations (all have title, labelled axes and a one-line insight printed on the chart)

1. `01_revenue_trend.png` - trend (bars + 3-month moving average)
2. `02_delivery_distribution.png` - distribution of delivery days by region
3. `03_on_time_by_carrier.png` - comparison of on-time rate by carrier and region
4. `04_order_value_outliers.png` - outliers (box plot, log scale) by segment
5. `05_correlation_heatmap.png` - correlation of order metrics
6. `06_reorder_gaps.png` - distribution of days between repeat orders
7. `07_top_customers.png` - top customer per region (RANK = 1)
8. `08_interactive_delivery_scatter.html` - **interactive Plotly** scatter (hover, zoom, legend filtering)

## Three insights a manager can act on

1. **Fix the slow lanes.** East has the lowest on-time rate and EcoFreight is worst in every region (about a third of
   orders on time) versus SwiftShip (63-80%). Shift volume to SwiftShip or renegotiate EcoFreight's SLA.
2. **Plan for the seasonal peak.** Revenue peaks around April 2025 and the last three months average about 1.3x the first
   three. Book carrier capacity and stock ahead of the peak to avoid late deliveries.
3. **Protect the top accounts.** The top 5 customers per region generate about 365k in spend; Corporate orders have the
   highest median basket and a few bulk-order outliers. Assign account managers and prioritise their shipments.

(Exact numbers are printed by `main.py`; see below.)

## Sample output (`python main.py`)

```
Database ready: 600 customers, 6000 orders

=== monthly_revenue_trend (23 rows) ===
  month  orders  revenue  prev_month_revenue  mom_growth_pct  running_revenue  moving_avg_3m
2024-01     154 31841.20                 NaN             NaN         31841.20       31841.20
2024-02     155 33727.31            31841.20             5.9         65568.51       32784.25
2024-03     209 44429.08            33727.31            31.7        109997.59       36665.86
2024-04     256 50522.32            44429.08            13.7        160519.91       42892.90
2024-05     320 70195.02            50522.32            38.9        230714.93       55048.81
2024-06     310 66231.37            70195.02            -5.6        296946.30       62316.24

=== top_customers_by_region (20 rows) ===
 customer_id          name region        segment  orders  total_spend  region_rank
         418 Customer 0418   East       Consumer     164     24553.78            1
         196 Customer 0196   East      Corporate      18     21148.64            2
         435 Customer 0435   East Small Business      66     15472.55            3
         230 Customer 0230   East Small Business      53     14740.63            4
         201 Customer 0201   East Small Business      59     12377.58            5
         190 Customer 0190  North       Consumer     187     27769.94            1

=== delivery_performance_by_carrier (16 rows) ===
region          carrier  delivered_orders  avg_delivery_days  on_time_pct  on_time_rank
  East        SwiftShip               460               4.36         63.5             1
  East BlueDart Express               472               4.97         54.0             2
  East        QuickMove               356               5.55         43.3             3
  East       EcoFreight               234               6.79         32.9             4
 North        SwiftShip               494               3.48         80.0             1
 North BlueDart Express               488               3.98         71.5             2

=== customer_reorder_gaps (5760 rows) ===
 customer_id  order_id order_date  order_value  days_since_prev_order
           1      4911 2024-01-08        61.16                    NaN
           1      4000 2024-09-03        45.08                  239.0
           1      1031 2024-09-05       127.10                    2.0
           1       760 2025-01-15        56.45                  132.0
           1      3362 2025-04-19       216.59                   94.0
           1      1383 2025-04-23        52.89                    4.0

=== order_detail (5750 rows) ===
 order_id order_date  order_value  items  discount_pct  shipping_cost          carrier    status  delivery_days  is_late region        segment
        1 2024-09-29       152.66      8           5.0          10.07        QuickMove Delivered              2        0  North       Consumer
        2 2025-03-23       159.31      4          15.0           6.35 BlueDart Express Delivered              2        0   East       Consumer
        3 2025-06-05       159.89      7           5.0          10.24        QuickMove Delivered              6        1  North       Consumer
        4 2024-06-03       384.20      7           0.0          10.85       EcoFreight Delivered              7        1  South Small Business
        5 2025-10-18        84.37      4           5.0           7.86        QuickMove Delivered              7        1  South       Consumer
        6 2024-09-13       139.35      6          15.0           9.05        SwiftShip Delivered              7        1   East Small Business

=== Chart insights ===
- 01_revenue_trend.png: Revenue peaked in 2025-04 (77,050); the last 3 months average 1.3x the first 3.
- 02_delivery_distribution.png: Median delivery is 4-5 days by region, with a long right tail (95th percentile 9 days).
- 03_on_time_by_carrier.png: Best: SwiftShip in North (80% on time); worst: EcoFreight in South (32%).
- 04_order_value_outliers.png: 379 orders (6.6%) are statistical outliers; Corporate has the highest median basket.
- 05_correlation_heatmap.png: Excluding delivery time itself, lateness is most linked to 'items' (r=0.09); discount has r=0.01.
- 06_reorder_gaps.png: Median gap between repeat orders is 19 days - a natural window for re-engagement.
- 07_top_customers.png: The #1 customer per region spends 24,554-65,860; losing one would hurt.
- 08_interactive_delivery_scatter.html: open in a browser (interactive Plotly)

=== 3 insights a manager can act on ===
1. DELIVERY: East has the lowest on-time rate (51.1%). EcoFreight in South is the weakest lane (31.9% on time) vs SwiftShip in North (80.0%) -> shift volume or renegotiate SLAs.
2. DEMAND: revenue peaks in 2025-04 (77,050). Plan carrier capacity and stock ahead of that season to avoid late deliveries.
3. CUSTOMERS: the top 5 customers in each region account for 365,348 in spend. Assign account managers and prioritise their shipments.
```

Chart screenshots are saved in `outputs/` after running.
