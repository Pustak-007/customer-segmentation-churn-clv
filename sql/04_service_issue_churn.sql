-- Does a recent service issue raise churn? Active customers (bought in the last 45 days) at the scoring snapshot.
SELECT CASE WHEN online_share >= 0.25 THEN 'online-heavy (25%+ of trips online)' ELSE 'mainly in store' END AS shopper_type,
       CASE WHEN issues_90d > 0 THEN 'service issue in last 90 days' ELSE 'no recent issue' END       AS issue_status,
       COUNT(*)                                  AS customers,
       ROUND(AVG(churned_next_90d), 4)           AS churn_rate_next_90d
FROM features_score
WHERE recency_days <= :recency
GROUP BY 1, 2
ORDER BY 1, 2;
