-- ============================================================
-- Слой CLEANED: очистка данных бюро кредитных историй
-- ============================================================
DROP TABLE IF EXISTS cleaned.bureau CASCADE;
CREATE TABLE cleaned.bureau AS
SELECT DISTINCT ON (sk_id_bureau)
    sk_id_curr,
    sk_id_bureau,
    credit_active,
    credit_type,
    days_credit,
    COALESCE(credit_day_overdue, 0)                      AS credit_day_overdue,
    -- даты окончания дальше 100 лет в прошлое - ошибки ввода
    CASE WHEN days_credit_enddate < -36500 THEN NULL ELSE days_credit_enddate END AS days_credit_enddate,
    COALESCE(amt_credit_max_overdue, 0)                  AS amt_credit_max_overdue,
    COALESCE(cnt_credit_prolong, 0)                      AS cnt_credit_prolong,
    COALESCE(amt_credit_sum, 0)                          AS amt_credit_sum,
    -- отрицательный долг (переплата) считаем нулевым
    GREATEST(COALESCE(amt_credit_sum_debt, 0), 0)        AS amt_credit_sum_debt,
    COALESCE(amt_credit_sum_overdue, 0)                  AS amt_credit_sum_overdue
FROM raw.bureau
ORDER BY sk_id_bureau;

CREATE INDEX ON cleaned.bureau (sk_id_curr);

-- ============================================================
-- Слой FEATURES: агрегаты кредитной истории на уровне клиента
-- ============================================================
DROP TABLE IF EXISTS features.bureau_agg CASCADE;
CREATE TABLE features.bureau_agg AS
SELECT
    sk_id_curr,
    COUNT(*)                                                        AS bureau_loans_cnt,
    SUM((credit_active = 'Active')::int)                            AS bureau_active_cnt,
    AVG((credit_active = 'Closed')::int)                            AS bureau_closed_share,
    MAX((credit_active IN ('Bad debt', 'Sold'))::int)               AS bureau_bad_debt_flag,
    SUM((credit_day_overdue > 0)::int)                              AS bureau_overdue_now_cnt,
    MAX(credit_day_overdue)                                         AS bureau_max_days_overdue,
    MAX(amt_credit_max_overdue)                                     AS bureau_max_overdue_amt,
    SUM(amt_credit_sum_overdue)                                     AS bureau_overdue_sum,
    SUM(CASE WHEN credit_active = 'Active' THEN amt_credit_sum_debt ELSE 0 END) AS bureau_active_debt_sum,
    SUM(CASE WHEN credit_active = 'Active' THEN amt_credit_sum ELSE 0 END)      AS bureau_active_credit_sum,
    SUM(cnt_credit_prolong)                                         AS bureau_prolong_cnt,
    SUM((credit_type = 'Microloan')::int)                           AS bureau_microloan_cnt,
    SUM((credit_type = 'Credit card')::int)                         AS bureau_credit_card_cnt,
    SUM((days_credit >= -365)::int)                                 AS bureau_new_loans_1y,
    -MAX(days_credit)                                               AS bureau_days_since_last,
    -MIN(days_credit)                                               AS bureau_days_since_first
FROM cleaned.bureau
GROUP BY sk_id_curr;

CREATE UNIQUE INDEX ON features.bureau_agg (sk_id_curr);
