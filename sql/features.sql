-- ============================================================
-- Слой FEATURES: итоговая витрина признаков клиента
-- признаки заявки (features.application_features, считаются в Python)
-- + агрегаты бюро (features.bureau_agg)
-- Клиенты без кредитной истории: счетчики и суммы = 0,
-- "дни с последнего кредита" = медиана по train, флаг has_bureau_history = 0
-- ============================================================
DROP TABLE IF EXISTS features.client_features CASCADE;
CREATE TABLE features.client_features AS
WITH med AS (
    SELECT
        percentile_cont(0.5) WITHIN GROUP (ORDER BY b.bureau_days_since_last)  AS days_last,
        percentile_cont(0.5) WITHIN GROUP (ORDER BY b.bureau_days_since_first) AS days_first
    FROM features.bureau_agg b
    JOIN features.application_features a USING (sk_id_curr)
    WHERE a.sample = 'train'
)
SELECT
    a.*,
    (b.sk_id_curr IS NOT NULL)::int                                AS has_bureau_history,
    COALESCE(b.bureau_loans_cnt, 0)                                AS bureau_loans_cnt,
    COALESCE(b.bureau_active_cnt, 0)                               AS bureau_active_cnt,
    COALESCE(b.bureau_closed_share, 0)                             AS bureau_closed_share,
    COALESCE(b.bureau_bad_debt_flag, 0)                            AS bureau_bad_debt_flag,
    COALESCE(b.bureau_overdue_now_cnt, 0)                          AS bureau_overdue_now_cnt,
    COALESCE(b.bureau_max_days_overdue, 0)                         AS bureau_max_days_overdue,
    COALESCE(b.bureau_max_overdue_amt, 0)                          AS bureau_max_overdue_amt,
    COALESCE(b.bureau_overdue_sum, 0)                              AS bureau_overdue_sum,
    COALESCE(b.bureau_active_debt_sum, 0)                          AS bureau_active_debt_sum,
    COALESCE(b.bureau_active_credit_sum, 0)                        AS bureau_active_credit_sum,
    COALESCE(b.bureau_active_debt_sum / NULLIF(b.bureau_active_credit_sum, 0), 0) AS bureau_debt_to_credit,
    COALESCE(b.bureau_active_debt_sum / NULLIF(a.amt_income_total, 0), 0)         AS bureau_debt_to_income,
    COALESCE(b.bureau_prolong_cnt, 0)                              AS bureau_prolong_cnt,
    COALESCE(b.bureau_microloan_cnt, 0)                            AS bureau_microloan_cnt,
    COALESCE(b.bureau_credit_card_cnt, 0)                          AS bureau_credit_card_cnt,
    COALESCE(b.bureau_new_loans_1y, 0)                             AS bureau_new_loans_1y,
    COALESCE(b.bureau_days_since_last, med.days_last)              AS bureau_days_since_last,
    COALESCE(b.bureau_days_since_first, med.days_first)            AS bureau_days_since_first
FROM features.application_features a
LEFT JOIN features.bureau_agg b USING (sk_id_curr)
CROSS JOIN med;

CREATE UNIQUE INDEX ON features.client_features (sk_id_curr);
