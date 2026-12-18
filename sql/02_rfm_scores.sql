-- RFM scoring with quintiles (5 = best) and rule-based RFM segments.
-- Reads the feature table written for the scoring snapshot (features_score).
WITH scored AS (
    SELECT customer_id, recency_days, frequency_365, monetary_365,
           NTILE(5) OVER (ORDER BY recency_days DESC)  AS r_score,   -- most recent = 5
           NTILE(5) OVER (ORDER BY frequency_365 ASC)  AS f_score,
           NTILE(5) OVER (ORDER BY monetary_365 ASC)   AS m_score
    FROM features_score
)
SELECT customer_id, recency_days, frequency_365, monetary_365, r_score, f_score, m_score,
       r_score || f_score || m_score AS rfm_code,
       CASE
           WHEN r_score >= 4 AND f_score >= 4 AND m_score >= 4 THEN 'Champions'
           WHEN r_score >= 3 AND f_score >= 4                  THEN 'Loyal'
           WHEN r_score <= 2 AND f_score >= 4 AND m_score >= 4 THEN 'Cannot lose them'
           WHEN r_score <= 2 AND f_score >= 3                  THEN 'At risk'
           WHEN r_score >= 4 AND f_score <= 2                  THEN 'New or promising'
           WHEN r_score >= 3 AND f_score >= 2                  THEN 'Potential loyalists'
           WHEN r_score <= 2 AND f_score <= 2                  THEN 'Hibernating'
           ELSE 'Need attention'
       END AS rfm_segment
FROM scored;
