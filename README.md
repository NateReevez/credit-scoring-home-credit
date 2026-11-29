# Скоринг кредитоспособности (Credit Scoring)

Итоговая аттестация курса «Инженер-архитектор в сфере искусственного интеллекта» (Университет Иннополис).
Вариант В: банковская сфера, оценка кредитоспособности для решения о выдаче потребительского кредита.

**Легенда:** условный «Банк X», необеспеченный потребительский кредит, application-скоринг новых клиентов.
**Данные:** [Home Credit Default Risk](https://www.kaggle.com/competitions/home-credit-default-risk) —
заявки (`application_train`, 307 тыс. клиентов, 122 признака) и кредитная история из бюро (`bureau`, 1.7 млн кредитов).

**Бизнес-требования:** AUC-ROC ≥ 0.75, интерпретируемость модели, отсутствие дискриминации
по защищенным признакам (fairness), время инференса < 200 мс.

## Структура проекта

```
credit-scoring/
├── README.md
├── requirements.txt
├── docker-compose.yml        # PostgreSQL
├── .env.example
├── data/
│   └── raw/                  # CSV с Kaggle (в git не попадают)
├── sql/
│   ├── schema.sql            # схемы слоев + raw-таблицы
│   ├── layers.sql            # cleaned.bureau + агрегаты бюро
│   ├── features.sql          # итоговая витрина признаков клиента
│   └── queries.sql           # проверочные запросы
├── notebooks/
│   ├── 01_data_preparation.ipynb   # загрузка, EDA, очистка, слои
│   ├── 02_baseline_scorecard.ipynb # baseline: скор-карта WoE + логрегрессия
│   └── 03_model_experiments.ipynb  # RF, LightGBM, MLP + подбор гиперпараметров
├── src/
│   ├── config.py, db.py
│   ├── data/                 # load_raw, cleaning, features, selection
│   ├── models/               # scorecard, metrics, economics, fairness, preprocess
│   └── etl_pipeline.py       # raw -> cleaned -> features -> enriched
├── models/                   # сохраненные модели (.joblib) и таблица скор-карты
└── docs/
    └── figures/              # графики для отчета
```

## Логические слои данных (PostgreSQL)

| Слой | Таблицы | Содержание |
|---|---|---|
| `raw` | `application_train`, `bureau` | исходные CSV без изменений |
| `cleaned` | `application`, `bureau` | без дубликатов и аномалий, пропуски заполнены, выбросы обрезаны, зафиксировано разбиение train/test |
| `features` | `application_features`, `bureau_agg`, `client_features` | вычисляемые признаки + агрегаты кредитной истории |
| `enriched` | `model_features`, `audit_attributes`, `feature_selection` | отобранные признаки (IV, корреляции) в one-hot; защищенные признаки отдельно для аудита fairness |

## Запуск

1. Скачать данные с Kaggle (нужно принять правила соревнования) и положить
   `application_train.csv`, `bureau.csv`, `HomeCredit_columns_description.csv` в `data/raw/`.
2. Поднять PostgreSQL и установить зависимости (Python 3.11+):
   ```bash
   cp .env.example .env
   docker compose up -d
   python3 -m venv .venv && source .venv/bin/activate
   pip install -r requirements.txt
   ```
3. Построить все слои данных одной командой:
   ```bash
   python -m src.etl_pipeline
   ```
   или пошагово в ноутбуке `notebooks/01_data_preparation.ipynb` (`jupyter notebook`).
4. Проверить результат: `sql/queries.sql`.

## Статус

- [x] Блок 2. Работа с данными: загрузка в PostgreSQL, EDA, очистка, слои raw / cleaned / features / enriched
- [ ] Блок 1. Требования, архитектура, гипотезы и A/B-тест
- [x] Блок 3.1. Baseline: скор-карта (AUC 0.753 на test)
- [x] Блок 3.2. Эксперименты: RF, LightGBM, MLP + подбор гиперпараметров (лучший LightGBM, AUC 0.772)
- [ ] Блок 3.3. Финальная модель
- [ ] Блок 5. FastAPI + Docker Compose
- [ ] Блок 6. Тесты и документация
