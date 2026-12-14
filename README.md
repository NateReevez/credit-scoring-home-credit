# Скоринг кредитоспособности (Credit Scoring)

Итоговая аттестация курса «Инженер-архитектор в сфере искусственного интеллекта» (Университет Иннополис).
Вариант В: банковская сфера, оценка кредитоспособности для решения о выдаче потребительского кредита.

**Легенда:** условный «Банк X», необеспеченный потребительский кредит, application-скоринг новых клиентов.
**Данные:** [Home Credit Default Risk](https://www.kaggle.com/competitions/home-credit-default-risk) —
заявки (`application_train`, 307 тыс. клиентов, 122 признака) и кредитная история из бюро (`bureau`, 1.7 млн кредитов).

Требования и метрики — [docs/requirements.md](docs/requirements.md).

![Архитектура](docs/architecture.png)

## Результаты

| Требование | Результат |
|---|---|
| AUC-ROC ≥ 0.75 | **0.772** на test (95% ДИ 0.765–0.778), LightGBM |
| Интерпретируемость | SHAP: глобальная важность + причины решения (reason codes) по каждому клиенту; скор-карта как champion |
| Fairness | пол и семейное положение исключены (AUC −0.001), правило 4/5 по полу выполнено (DI = 0.92); молодые до 25 — DI = 0.73, нужны меры |
| Инференс < 200 мс | ~1.5 мс модель, ~15 мс обработка запроса в API (~30 мс с сетью) |

| Модель | AUC test | Gini | Переобучение |
|---|---|---|---|
| Скор-карта (WoE + логрегрессия), baseline | 0.753 | 0.506 | нет |
| Random Forest (tuned) | 0.755 | 0.509 | сильное |
| **LightGBM (tuned) — финальная** | **0.772** | **0.544** | умеренное |
| MLP (tuned) | 0.743 | 0.486 | слабое |

Порог отсечения выбран по максимуму прибыли (PD < 0.155): модель одобряет 86.5% потока, уже прошедшего отбор банка
(в данных только выданные кредиты), и снижает дефолт среди одобренных с 8.1% до 5.3%;
прибыль портфеля test выше на 16% относительно «одобрить всех» и на 2–3% относительно скор-карты.

## Структура проекта

```
credit-scoring/
├── README.md
├── requirements.txt          # зависимости для разработки (ноутбуки, тесты)
├── requirements-docker.txt   # зависимости образа (API + ETL)
├── Dockerfile
├── docker-compose.yml        # postgres + api + etl
├── .env.example
├── pytest.ini
├── data/raw/                 # CSV с Kaggle (в git не попадают)
├── sql/
│   ├── schema.sql            # схемы слоев + raw-таблицы
│   ├── layers.sql            # cleaned.bureau + агрегаты бюро
│   ├── features.sql          # итоговая витрина признаков клиента
│   ├── feature_store.sql     # feature store: группы признаков, backfill, point-in-time
│   └── queries.sql           # проверочные запросы
├── notebooks/
│   ├── 01_data_preparation.ipynb   # загрузка в PostgreSQL, EDA, очистка, слои
│   ├── 02_baseline_scorecard.ipynb # baseline: скор-карта WoE + логрегрессия
│   ├── 03_model_experiments.ipynb  # RF, LightGBM, MLP + подбор гиперпараметров
│   ├── 04_final_model.ipynb        # выбор, глубокая оценка, SHAP, экономика порога, fairness, экспорт
│   ├── 05_hypotheses_ab_test.ipynb # проверка гипотез, план A/B-теста, расчет мощности
│   └── 06_feature_store.ipynb      # feature store: PostgreSQL + Redis + скрапинг ставки ЦБ
├── src/
│   ├── config.py, db.py
│   ├── data/                 # load_raw, cleaning, features, selection
│   ├── models/               # scorecard, metrics, economics, fairness, preprocess, predict
│   ├── feature_store/        # offline (PostgreSQL), online (Redis), scraping (cbr.ru)
│   └── etl_pipeline.py       # raw -> cleaned -> features -> enriched
├── api/                      # FastAPI: main.py, schemas.py
├── models/                   # final_model.joblib, model_metadata.json, reference_sample.csv, скор-карта
├── tests/                    # unit + интеграционные тесты (46 тестов, покрытие 86%)
└── docs/
    ├── requirements.md       # бизнес-задача, метрики, функциональные и нефункциональные требования
    ├── architecture.png      # схема архитектуры (исходник: architecture.py)
    ├── figures/              # графики для отчета
    └── hypotheses_results.csv
```

## Логические слои данных (PostgreSQL)

| Слой | Таблицы | Содержание |
|---|---|---|
| `raw` | `application_train`, `bureau` | исходные CSV без изменений |
| `cleaned` | `application`, `bureau` | без дубликатов и аномалий, пропуски заполнены, выбросы обрезаны, зафиксировано разбиение train/test |
| `features` | `application_features`, `bureau_agg`, `client_features` | вычисляемые признаки + агрегаты кредитной истории |
| `enriched` | `model_features`, `audit_attributes`, `feature_selection` | отобранные признаки (IV, корреляции) в one-hot; защищенные признаки отдельно для аудита fairness |
| `feature_store` | `application_features`, `bureau_features`, `macro_features` | offline feature store: срезы признаков по времени, функции backfill и point-in-time, ключевая ставка ЦБ |
| Redis | `features:client:<id>`, `macro:key_rate` | online feature store: последний срез признаков для скоринга в реальном времени |

## Запуск

### 1. Данные
Скачать с Kaggle (нужно принять правила соревнования) и положить в `data/raw/`:
`application_train.csv`, `bureau.csv`, `HomeCredit_columns_description.csv`.

### 2. Всё в Docker
```bash
cp .env.example .env
docker compose up -d --build                  # PostgreSQL + API
docker compose --profile etl run --rm etl     # построить слои данных в БД (~3 мин)
docker compose --profile fs run --rm feature-store   # feature store: срез признаков, скрапинг ставки, Redis
```
API: http://localhost:8000/docs (Swagger UI).

### 3. Локально (ноутбуки, тесты)
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
docker compose up -d postgres
python -m src.etl_pipeline                    # слои данных
jupyter notebook                              # ноутбуки 01 -> 05 по порядку
pytest                                        # тесты + отчет о покрытии
uvicorn api.main:app --reload                 # API без Docker
```

## API

| Метод | Путь | Что делает |
|---|---|---|
| GET | `/health` | статус, версия модели, порог |
| POST | `/score` | скоринг одного клиента |
| POST | `/score/batch` | скоринг до 1000 клиентов |
| GET | `/score/client/{sk_id_curr}` | скоринг клиента по id: признаки из онлайн feature store (Redis) |
| GET | `/macro` | текущая ключевая ставка (скрапинг cbr.ru) и точка безубыточности PD при ней |

Пример запроса — в Swagger UI (кнопка «Try it out» у `/score` подставит пример клиента). Ответ:
```json
{"pd": 0.0789, "score": 558, "decision": "approve",
 "reason_codes": ["amt_goods_price", "credit_term", "name_education_type"],
 "model_version": "1.0.0", "latency_ms": 13.9}
```
Входные данные валидируются (диапазоны, обязательные поля, нормализация категорий), при ошибке — HTTP 422.
При старте API загружает модель и проверяет ее на эталонных клиентах (`src/models/predict.py`).

## Гипотезы (ноутбук 05)

| Гипотеза | Результат | Вердикт |
|---|---|---|
| H1. Без пола и семейного положения AUC падает < 0.005 | ΔAUC = +0.001 (p = 0.08) | подтверждена |
| H2. Скор-карта дает AUC ≥ 0.75 | 0.753, нижняя граница 0.747 | не подтверждена статистически |
| H3. Данные бюро значимо улучшают модель | ΔAUC = +0.003 (p < 0.001) | подтверждена |
| H4. LightGBM лучше скор-карты > 0.01 AUC | ΔAUC = +0.019, ДИ [0.016; 0.022] | подтверждена |
| H5. Порог по прибыли лучше порога по F1 | в базовом сценарии пороги совпали; при других марже/LGD выигрыш до 32 млн | опровергнута в базовом сценарии |
| B2. Микрозаймы — стоп-фактор | риск ×2.6, модель недооценивает, но жесткий отказ убыточен | частично подтверждена |
| B4. Выше ПДН — выше дефолт | связь слабая и немонотонная (смещение отбора) | опровергнута |
| B8. Молодых одобряют ≥ 80% от максимума | DI = 0.73 | опровергнута |

## Feature Store (ноутбук 06)

- **Offline (PostgreSQL, схема `feature_store`):** три группы признаков с явной схемой и `CHECK`-ограничениями;
  каждая строка — срез признаков клиента на момент `feature_timestamp`. SQL-функции: `backfill_application_features`,
  `backfill_bureau_features` (заполнение исторических срезов), `features_as_of` (признаки «на дату»), `upsert_key_rate`, `key_rate_as_of`.
  ETL: `python -m src.feature_store.offline`.
- **Online (Redis):** материализация последнего среза (`python -m src.feature_store.online --sample test`),
  Python API `OnlineFeatureStore.get / get_many / get_macro`; чтение признаков клиента — ~0.1 мс против ~4 мс в PostgreSQL.
- **Веб-скрапинг:** ключевая ставка Банка России с cbr.ru (`python -m src.feature_store.scraping`) →
  `feature_store.macro_features` и Redis. От ставки зависит маржа и точка безубыточности PD:
  при 14% — 0.155 (= порог модели), при 16% — 0.033. `GET /macro` сигнализирует, когда порог пора пересмотреть.

## Экономические допущения

Ставка 18%, маржа после фондирования и расходов 2.5% годовых, срок 24 мес.; target = 1 трактуется как выход в просрочку 30+;
roll rates 60% (31–60 → 61–90) и 80% (61–90 → 90+); EAD = 85% суммы; LGD = 65%;
затраты на взыскание 0.5% / 1.5% / 3% от EAD по бакетам. Точка безубыточности PD = 15.5%.
