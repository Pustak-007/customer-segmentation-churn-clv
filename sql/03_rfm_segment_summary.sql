-- Size, value and realised churn of each RFM segment (churn known because the data is simulated
-- up to 90 days after the cutoff).
SELECT r.rfm_segment,
       COUNT(*)                                        AS customers,
       ROUND(1.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 4) AS share_of_customers,
       ROUND(SUM(f.monetary_365), 0)                   AS spend_365,
       ROUND(SUM(f.monetary_365) / SUM(SUM(f.monetary_365)) OVER (), 4) AS share_of_spend,
       ROUND(AVG(f.recency_days), 1)                   AS avg_recency_days,
       ROUND(AVG(f.frequency_365), 1)                  AS avg_frequency,
       ROUND(AVG(f.monetary_365), 0)                   AS avg_spend_365,
       ROUND(AVG(f.churned_next_90d), 4)               AS churn_rate_next_90d
FROM rfm r
JOIN features_score f ON f.customer_id = r.customer_id
GROUP BY r.rfm_segment
ORDER BY spend_365 DESC;
