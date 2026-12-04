-- All SQL for the dashboard lives here, separate from plotting code.
-- Each query starts with a "-- name: <query_name>" line and ends at the next one.
-- Window functions used: RANK, SUM() OVER (running total), LAG, AVG() OVER (moving average).
-- CTEs used: monthly_orders, customer_totals, order_level.

-- name: monthly_revenue_trend
-- CTE builds monthly totals; LAG gives previous month, SUM OVER a running total,
-- AVG OVER a 3-month moving average.
WITH monthly_orders AS (
    SELECT strftime('%Y-%m', order_date) AS month,
           COUNT(*)                      AS orders,
           ROUND(SUM(order_value), 2)    AS revenue
    FROM orders
    WHERE status != 'Cancelled'
    GROUP BY strftime('%Y-%m', order_date)
)
SELECT month,
       orders,
       revenue,
       LAG(revenue) OVER (ORDER BY month)                              AS prev_month_revenue,
       ROUND(100.0 * (revenue - LAG(revenue) OVER (ORDER BY month))
             / LAG(revenue) OVER (ORDER BY month), 1)                  AS mom_growth_pct,
       ROUND(SUM(revenue) OVER (ORDER BY month), 2)                    AS running_revenue,
       ROUND(AVG(revenue) OVER (ORDER BY month
             ROWS BETWEEN 2 PRECEDING AND CURRENT ROW), 2)             AS moving_avg_3m
FROM monthly_orders
ORDER BY month;

-- name: top_customers_by_region
-- CTE totals spend per customer; RANK() ranks customers inside each region.
WITH customer_totals AS (
    SELECT c.customer_id,
           c.name,
           c.region,
           c.segment,
           COUNT(o.order_id)           AS orders,
           ROUND(SUM(o.order_value),2) AS total_spend
    FROM customers c
    JOIN orders o ON o.customer_id = c.customer_id
    WHERE o.status != 'Cancelled'
    GROUP BY c.customer_id, c.name, c.region, c.segment
),
ranked AS (
    SELECT *,
           RANK() OVER (PARTITION BY region ORDER BY total_spend DESC) AS region_rank
    FROM customer_totals
)
SELECT * FROM ranked WHERE region_rank <= 5 ORDER BY region, region_rank;

-- name: delivery_performance_by_carrier
-- CTE computes delivery days and a late flag per delivered order; RANK orders the
-- carriers by on-time rate within each region.
WITH order_level AS (
    SELECT o.order_id,
           c.region,
           o.carrier,
           CAST(julianday(o.delivered_date) - julianday(o.order_date) AS INTEGER) AS delivery_days,
           CASE WHEN o.delivered_date > o.promised_date THEN 1 ELSE 0 END         AS is_late
    FROM orders o
    JOIN customers c ON c.customer_id = o.customer_id
    WHERE o.status = 'Delivered'
)
SELECT region,
       carrier,
       COUNT(*)                                  AS delivered_orders,
       ROUND(AVG(delivery_days), 2)              AS avg_delivery_days,
       ROUND(100.0 * AVG(1 - is_late), 1)        AS on_time_pct,
       RANK() OVER (PARTITION BY region ORDER BY AVG(1 - is_late) DESC) AS on_time_rank
FROM order_level
GROUP BY region, carrier
ORDER BY region, on_time_rank;

-- name: customer_reorder_gaps
-- LAG finds days between a customer's consecutive orders (repeat-purchase behaviour).
SELECT customer_id,
       order_id,
       order_date,
       order_value,
       CAST(julianday(order_date) - julianday(
            LAG(order_date) OVER (PARTITION BY customer_id ORDER BY order_date, order_id)
       ) AS INTEGER) AS days_since_prev_order
FROM orders
WHERE status != 'Cancelled'
ORDER BY customer_id, order_date;

-- name: order_detail
-- Flat order-level table (joined) used for distribution / correlation / outlier charts.
SELECT o.order_id, o.order_date, o.order_value, o.items, o.discount_pct, o.shipping_cost,
       o.carrier, o.status,
       CAST(julianday(o.delivered_date) - julianday(o.order_date) AS INTEGER) AS delivery_days,
       CASE WHEN o.delivered_date > o.promised_date THEN 1 ELSE 0 END AS is_late,
       c.region, c.segment
FROM orders o
JOIN customers c ON c.customer_id = o.customer_id
WHERE o.status = 'Delivered';
