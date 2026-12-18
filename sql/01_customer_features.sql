-- Customer features as of a cutoff date (:cutoff), plus the churn label from the 90 days after it.
-- Population: customers with at least one purchase in the 180 days before the cutoff.
-- Features use only data on or before the cutoff; the label and future spend use only data after it.
WITH params AS (SELECT :cutoff AS cutoff),
hist AS (
    SELECT t.*
    FROM transactions t, params p
    WHERE t.txn_date <= p.cutoff
      AND t.txn_date >  date(p.cutoff, '-365 days')
),
gaps AS (
    SELECT customer_id,
           julianday(txn_date) - julianday(LAG(txn_date) OVER (PARTITION BY customer_id ORDER BY txn_date)) AS gap
    FROM hist
),
gap_stats AS (
    SELECT customer_id, AVG(gap) AS avg_gap_days, MAX(gap) AS max_gap_days
    FROM gaps WHERE gap IS NOT NULL GROUP BY customer_id
),
agg AS (
    SELECT h.customer_id,
           MAX(h.txn_date)                                                   AS last_txn_date,
           COUNT(*)                                                          AS frequency_365,
           SUM(h.basket_value)                                               AS monetary_365,
           AVG(h.basket_value)                                               AS avg_basket,
           AVG(h.items)                                                      AS avg_items,
           SUM(h.promo_discount) / SUM(h.basket_value)                       AS promo_share,
           AVG(CASE WHEN h.channel = 'online' THEN 1.0 ELSE 0.0 END)         AS online_share,
           AVG(h.n_categories)                                               AS avg_categories,
           SUM(CASE WHEN h.txn_date > date(p.cutoff, '-90 days') THEN 1 ELSE 0 END) AS txns_last_90,
           SUM(CASE WHEN h.txn_date <= date(p.cutoff, '-90 days')
                     AND h.txn_date >  date(p.cutoff, '-180 days') THEN 1 ELSE 0 END) AS txns_prev_90,
           SUM(CASE WHEN h.txn_date > date(p.cutoff, '-90 days') THEN h.basket_value ELSE 0 END) AS spend_last_90,
           SUM(CASE WHEN h.txn_date <= date(p.cutoff, '-90 days')
                     AND h.txn_date >  date(p.cutoff, '-180 days') THEN h.basket_value ELSE 0 END) AS spend_prev_90
    FROM hist h, params p
    GROUP BY h.customer_id
),
issues AS (
    SELECT s.customer_id,
           SUM(CASE WHEN s.issue_date > date(p.cutoff, '-90 days') THEN 1 ELSE 0 END) AS issues_90d,
           COUNT(*)                                                                 AS issues_365d
    FROM service_issues s, params p
    WHERE s.issue_date <= p.cutoff AND s.issue_date > date(p.cutoff, '-365 days')
    GROUP BY s.customer_id
),
future AS (
    SELECT t.customer_id, COUNT(*) AS future_txns_90, SUM(t.basket_value) AS future_spend_90
    FROM transactions t, params p
    WHERE t.txn_date > p.cutoff AND t.txn_date <= date(p.cutoff, '+90 days')
    GROUP BY t.customer_id
)
SELECT c.customer_id, c.age_band, c.region, c.app_user,
       julianday(p.cutoff) - julianday(c.signup_date)        AS tenure_days,
       julianday(p.cutoff) - julianday(a.last_txn_date)      AS recency_days,
       a.frequency_365, ROUND(a.monetary_365, 2)             AS monetary_365,
       ROUND(a.avg_basket, 2) AS avg_basket, ROUND(a.avg_items, 2) AS avg_items,
       ROUND(a.promo_share, 4) AS promo_share, ROUND(a.online_share, 4) AS online_share,
       ROUND(a.avg_categories, 2) AS avg_categories,
       a.txns_last_90, a.txns_prev_90,
       ROUND(a.spend_last_90, 2) AS spend_last_90, ROUND(a.spend_prev_90, 2) AS spend_prev_90,
       ROUND(g.avg_gap_days, 2) AS avg_gap_days, g.max_gap_days,
       COALESCE(i.issues_90d, 0) AS issues_90d, COALESCE(i.issues_365d, 0) AS issues_365d,
       CASE WHEN f.customer_id IS NULL THEN 1 ELSE 0 END     AS churned_next_90d,
       ROUND(COALESCE(f.future_spend_90, 0), 2)              AS future_spend_90
FROM agg a
JOIN customers c   ON c.customer_id = a.customer_id
LEFT JOIN gap_stats g ON g.customer_id = a.customer_id
LEFT JOIN issues i    ON i.customer_id = a.customer_id
LEFT JOIN future f    ON f.customer_id = a.customer_id
CROSS JOIN params p
WHERE a.last_txn_date > date(p.cutoff, '-180 days');
