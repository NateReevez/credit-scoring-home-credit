-- Проверочные запросы по слоям данных

-- 1. Количество строк в каждом слое
SELECT 'raw.application_train' AS layer, COUNT(*) FROM raw.application_train
UNION ALL SELECT 'raw.bureau', COUNT(*) FROM raw.bureau
UNION ALL SELECT 'cleaned.application', COUNT(*) FROM cleaned.application
UNION ALL SELECT 'cleaned.bureau', COUNT(*) FROM cleaned.bureau
UNION ALL SELECT 'features.client_features', COUNT(*) FROM features.client_features
UNION ALL SELECT 'enriched.model_features', COUNT(*) FROM enriched.model_features;

-- 2. Баланс таргета в train / test (стратификация должна дать одинаковую долю)
SELECT sample, COUNT(*) AS clients, ROUND(AVG(target)::numeric, 4) AS default_rate
FROM features.client_features
GROUP BY sample;

-- 3. Уровень дефолта у клиентов с кредитной историей и без
SELECT has_bureau_history, COUNT(*) AS clients, ROUND(AVG(target)::numeric, 4) AS default_rate
FROM features.client_features
GROUP BY has_bureau_history;

-- 4. Уровень дефолта по полу и возрастным группам (для аудита fairness)
SELECT code_gender,
       CASE WHEN age_years < 25 THEN '<25'
            WHEN age_years < 40 THEN '25-39'
            WHEN age_years < 60 THEN '40-59'
            ELSE '60+' END AS age_group,
       COUNT(*) AS clients,
       ROUND(AVG(target)::numeric, 4) AS default_rate
FROM enriched.audit_attributes
GROUP BY 1, 2
ORDER BY 1, 2;

-- 5. Отобранные признаки по убыванию IV
SELECT feature, ROUND(iv::numeric, 4) AS iv
FROM enriched.feature_selection
WHERE selected
ORDER BY iv DESC;
