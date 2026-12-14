-- ============================================================
-- FEATURE STORE (offline): централизованное хранилище признаков
--
-- Группы признаков (feature views):
--   feature_store.application_features - признаки заявки клиента
--   feature_store.bureau_features      - признаки кредитной истории (БКИ)
--   feature_store.macro_features       - макро-признаки (ключевая ставка ЦБ, веб-скрапинг)
--
-- Каждая строка - срез признаков клиента на момент feature_timestamp.
-- Несколько срезов одного клиента = история; выборка "на дату" - point-in-time.
-- ============================================================
CREATE SCHEMA IF NOT EXISTS feature_store;

-- Реестр сущностей: клиенты, для которых есть признаки
CREATE TABLE IF NOT EXISTS feature_store.entity_client (
    sk_id_curr      BIGINT PRIMARY KEY,
    registered_at   TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- Признаки заявки (32 признака модели)
CREATE TABLE IF NOT EXISTS feature_store.application_features (
    sk_id_curr                  BIGINT       NOT NULL REFERENCES feature_store.entity_client (sk_id_curr),
    feature_timestamp           TIMESTAMPTZ  NOT NULL,
    feature_version             TEXT         NOT NULL DEFAULT 'v1',
    -- внешние скоринговые баллы
    ext_source_mean             DOUBLE PRECISION CHECK (ext_source_mean BETWEEN 0 AND 1),
    ext_source_1                DOUBLE PRECISION CHECK (ext_source_1 BETWEEN 0 AND 1),
    ext_source_2                DOUBLE PRECISION CHECK (ext_source_2 BETWEEN 0 AND 1),
    ext_source_3                DOUBLE PRECISION CHECK (ext_source_3 BETWEEN 0 AND 1),
    -- кредит
    credit_term                 DOUBLE PRECISION CHECK (credit_term > 0),
    amt_goods_price             DOUBLE PRECISION CHECK (amt_goods_price > 0),
    amt_annuity                 DOUBLE PRECISION CHECK (amt_annuity > 0),
    goods_to_credit             DOUBLE PRECISION,
    -- клиент
    age_years                   DOUBLE PRECISION CHECK (age_years BETWEEN 18 AND 100),
    employed_years              DOUBLE PRECISION CHECK (employed_years >= 0),
    days_employed_anom          SMALLINT CHECK (days_employed_anom IN (0, 1)),
    occupation_type             TEXT,
    organization_type           TEXT,
    name_income_type            TEXT,
    name_education_type         TEXT,
    phone_change_years          DOUBLE PRECISION,
    id_publish_years            DOUBLE PRECISION,
    registration_years          DOUBLE PRECISION,
    flag_document_3             SMALLINT,
    documents_cnt               SMALLINT,
    -- регион и адрес
    region_rating_client_w_city SMALLINT CHECK (region_rating_client_w_city BETWEEN 1 AND 3),
    region_population_relative  DOUBLE PRECISION,
    reg_city_not_work_city      SMALLINT,
    reg_city_not_live_city      SMALLINT,
    -- жилье
    totalarea_mode              DOUBLE PRECISION,
    floorsmax_avg               DOUBLE PRECISION,
    years_beginexpluatation_avg DOUBLE PRECISION,
    basementarea_avg            DOUBLE PRECISION,
    housing_info_missing        SMALLINT,
    wallsmaterial_mode          TEXT,
    emergencystate_mode         TEXT,
    housetype_mode              TEXT,
    PRIMARY KEY (sk_id_curr, feature_timestamp)
);

-- Признаки кредитной истории (6 признаков модели)
CREATE TABLE IF NOT EXISTS feature_store.bureau_features (
    sk_id_curr               BIGINT       NOT NULL REFERENCES feature_store.entity_client (sk_id_curr),
    feature_timestamp        TIMESTAMPTZ  NOT NULL,
    feature_version          TEXT         NOT NULL DEFAULT 'v1',
    bureau_closed_share      DOUBLE PRECISION CHECK (bureau_closed_share BETWEEN 0 AND 1),
    bureau_days_since_last   DOUBLE PRECISION CHECK (bureau_days_since_last >= 0),
    bureau_days_since_first  DOUBLE PRECISION CHECK (bureau_days_since_first >= 0),
    bureau_debt_to_credit    DOUBLE PRECISION CHECK (bureau_debt_to_credit >= 0),
    bureau_new_loans_1y      INTEGER CHECK (bureau_new_loans_1y >= 0),
    bureau_active_cnt        INTEGER CHECK (bureau_active_cnt >= 0),
    PRIMARY KEY (sk_id_curr, feature_timestamp)
);

-- Макро-признаки: ключевая ставка ЦБ по дням (заполняется скрапингом cbr.ru)
CREATE TABLE IF NOT EXISTS feature_store.macro_features (
    rate_date     DATE PRIMARY KEY,
    key_rate      NUMERIC(5, 2) NOT NULL CHECK (key_rate > 0),
    source        TEXT NOT NULL DEFAULT 'cbr.ru',
    loaded_at     TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS app_feat_ts_idx ON feature_store.application_features (feature_timestamp);
CREATE INDEX IF NOT EXISTS bureau_feat_ts_idx ON feature_store.bureau_features (feature_timestamp);


-- ============================================================
-- SQL-функции заполнения исторических данных (backfill)
-- p_as_of - момент среза; p_ids - список клиентов (NULL = все)
-- Повторный запуск с тем же p_as_of удаляет и заново записывает срез (идемпотентно)
-- ============================================================
CREATE OR REPLACE FUNCTION feature_store.backfill_application_features(
    p_as_of TIMESTAMPTZ DEFAULT now(), p_ids BIGINT[] DEFAULT NULL, p_version TEXT DEFAULT 'v1')
RETURNS INTEGER LANGUAGE plpgsql AS $$
DECLARE n INTEGER;
BEGIN
    INSERT INTO feature_store.entity_client (sk_id_curr)
    SELECT sk_id_curr FROM features.client_features
    WHERE p_ids IS NULL OR sk_id_curr = ANY (p_ids)
    ON CONFLICT DO NOTHING;

    DELETE FROM feature_store.application_features
    WHERE feature_timestamp = p_as_of AND (p_ids IS NULL OR sk_id_curr = ANY (p_ids));

    INSERT INTO feature_store.application_features (
        sk_id_curr, feature_timestamp, feature_version,
        ext_source_mean, ext_source_1, ext_source_2, ext_source_3,
        credit_term, amt_goods_price, amt_annuity, goods_to_credit,
        age_years, employed_years, days_employed_anom, occupation_type, organization_type,
        name_income_type, name_education_type, phone_change_years, id_publish_years, registration_years,
        flag_document_3, documents_cnt, region_rating_client_w_city, region_population_relative,
        reg_city_not_work_city, reg_city_not_live_city, totalarea_mode, floorsmax_avg,
        years_beginexpluatation_avg, basementarea_avg, housing_info_missing,
        wallsmaterial_mode, emergencystate_mode, housetype_mode)
    SELECT
        sk_id_curr, p_as_of, p_version,
        ext_source_mean, ext_source_1, ext_source_2, ext_source_3,
        credit_term, amt_goods_price, amt_annuity, goods_to_credit,
        age_years, employed_years, days_employed_anom, occupation_type, organization_type,
        name_income_type, name_education_type, phone_change_years, id_publish_years, registration_years,
        flag_document_3, documents_cnt, region_rating_client_w_city, region_population_relative,
        reg_city_not_work_city, reg_city_not_live_city, totalarea_mode, floorsmax_avg,
        years_beginexpluatation_avg, basementarea_avg, housing_info_missing,
        wallsmaterial_mode, emergencystate_mode, housetype_mode
    FROM features.client_features
    WHERE p_ids IS NULL OR sk_id_curr = ANY (p_ids);
    GET DIAGNOSTICS n = ROW_COUNT;
    RETURN n;
END;
$$;

CREATE OR REPLACE FUNCTION feature_store.backfill_bureau_features(
    p_as_of TIMESTAMPTZ DEFAULT now(), p_ids BIGINT[] DEFAULT NULL, p_version TEXT DEFAULT 'v1')
RETURNS INTEGER LANGUAGE plpgsql AS $$
DECLARE n INTEGER;
BEGIN
    INSERT INTO feature_store.entity_client (sk_id_curr)
    SELECT sk_id_curr FROM features.client_features
    WHERE p_ids IS NULL OR sk_id_curr = ANY (p_ids)
    ON CONFLICT DO NOTHING;

    DELETE FROM feature_store.bureau_features
    WHERE feature_timestamp = p_as_of AND (p_ids IS NULL OR sk_id_curr = ANY (p_ids));

    INSERT INTO feature_store.bureau_features (
        sk_id_curr, feature_timestamp, feature_version, bureau_closed_share, bureau_days_since_last,
        bureau_days_since_first, bureau_debt_to_credit, bureau_new_loans_1y, bureau_active_cnt)
    SELECT sk_id_curr, p_as_of, p_version, bureau_closed_share, bureau_days_since_last,
           bureau_days_since_first, bureau_debt_to_credit, bureau_new_loans_1y, bureau_active_cnt
    FROM features.client_features
    WHERE p_ids IS NULL OR sk_id_curr = ANY (p_ids);
    GET DIAGNOSTICS n = ROW_COUNT;
    RETURN n;
END;
$$;

-- Загрузка/обновление ключевой ставки за день
CREATE OR REPLACE FUNCTION feature_store.upsert_key_rate(p_date DATE, p_rate NUMERIC, p_source TEXT DEFAULT 'cbr.ru')
RETURNS VOID LANGUAGE sql AS $$
    INSERT INTO feature_store.macro_features (rate_date, key_rate, source)
    VALUES (p_date, p_rate, p_source)
    ON CONFLICT (rate_date) DO UPDATE SET key_rate = EXCLUDED.key_rate, source = EXCLUDED.source, loaded_at = now();
$$;

-- Ключевая ставка, действовавшая на дату (последняя известная не позже p_date)
CREATE OR REPLACE FUNCTION feature_store.key_rate_as_of(p_date DATE DEFAULT current_date)
RETURNS NUMERIC LANGUAGE sql STABLE AS $$
    SELECT key_rate FROM feature_store.macro_features
    WHERE rate_date <= p_date ORDER BY rate_date DESC LIMIT 1;
$$;


-- ============================================================
-- Point-in-time: признаки клиентов в том виде, в каком они были на момент p_as_of
-- (последний срез каждой группы не позже p_as_of) - защита от утечки будущего при обучении
-- ============================================================
DROP VIEW IF EXISTS feature_store.latest_features CASCADE;
CREATE VIEW feature_store.latest_features AS
SELECT a.*, b.feature_timestamp AS bureau_feature_timestamp,
       b.bureau_closed_share, b.bureau_days_since_last, b.bureau_days_since_first,
       b.bureau_debt_to_credit, b.bureau_new_loans_1y, b.bureau_active_cnt
FROM (SELECT DISTINCT ON (sk_id_curr) * FROM feature_store.application_features
      ORDER BY sk_id_curr, feature_timestamp DESC) a
JOIN (SELECT DISTINCT ON (sk_id_curr) * FROM feature_store.bureau_features
      ORDER BY sk_id_curr, feature_timestamp DESC) b USING (sk_id_curr);

CREATE OR REPLACE FUNCTION feature_store.features_as_of(p_as_of TIMESTAMPTZ, p_ids BIGINT[] DEFAULT NULL)
RETURNS SETOF feature_store.latest_features LANGUAGE sql STABLE AS $$
    SELECT a.*, b.feature_timestamp AS bureau_feature_timestamp,
           b.bureau_closed_share, b.bureau_days_since_last, b.bureau_days_since_first,
           b.bureau_debt_to_credit, b.bureau_new_loans_1y, b.bureau_active_cnt
    FROM (SELECT DISTINCT ON (sk_id_curr) * FROM feature_store.application_features
          WHERE feature_timestamp <= p_as_of AND (p_ids IS NULL OR sk_id_curr = ANY (p_ids))
          ORDER BY sk_id_curr, feature_timestamp DESC) a
    JOIN (SELECT DISTINCT ON (sk_id_curr) * FROM feature_store.bureau_features
          WHERE feature_timestamp <= p_as_of AND (p_ids IS NULL OR sk_id_curr = ANY (p_ids))
          ORDER BY sk_id_curr, feature_timestamp DESC) b USING (sk_id_curr);
$$;
