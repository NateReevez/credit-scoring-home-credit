"""Очистка заявок (raw -> cleaned).

Все статистики (медианы, квантили) считаются только по train-части,
чтобы не было утечки информации из test.
"""
import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import RANDOM_STATE, TEST_SIZE

DAYS_EMPLOYED_ANOMALY = 365243   # "1000 лет стажа" - так в данных закодированы пенсионеры/безработные
MAX_MISSING_SHARE = 0.6          # признаки с долей пропусков больше 60% удаляем
CLIP_QUANTILES = (0.001, 0.999)  # границы для обрезки выбросов

# Группы признаков с большой долей пропусков: по одному флагу пропуска на группу
MISSING_FLAGS = {
    "ext_source_1_missing": "ext_source_1",
    "ext_source_3_missing": "ext_source_3",
    "bureau_req_missing": "amt_req_credit_bureau_year",
    "housing_info_missing": "totalarea_mode",
}


def categorical_columns(df):
    return [c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c])]


def numeric_columns(df, exclude=("sk_id_curr", "target")):
    return [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c]) and c not in exclude]


def add_sample_split(df):
    """Фиксированное разбиение train/test (80/20, стратификация по target)."""
    train_ids, _ = train_test_split(
        df["sk_id_curr"], test_size=TEST_SIZE, stratify=df["target"], random_state=RANDOM_STATE
    )
    df = df.copy()
    df["sample"] = "test"
    df.loc[df["sk_id_curr"].isin(train_ids), "sample"] = "train"
    return df


def drop_duplicates_and_bad_rows(df):
    """Дубликаты по id и по всем полям + единичные строки с неизвестным полом/семейным статусом."""
    df = df.drop_duplicates(subset="sk_id_curr")
    df = df.drop_duplicates(subset=[c for c in df.columns if c != "sk_id_curr"])
    df = df[(df["code_gender"] != "XNA") & (df["name_family_status"] != "Unknown")]
    return df.reset_index(drop=True)


def drop_redundant_columns(df):
    """Удаляет дубли статистик по дому (_mode/_medi при наличии _avg) и признаки с >60% пропусков."""
    redundant = [
        c for c in df.columns
        if c.endswith(("_mode", "_medi")) and c.rsplit("_", 1)[0] + "_avg" in df.columns
    ]
    df = df.drop(columns=redundant)
    missing = df.isna().mean()
    too_sparse = missing[missing > MAX_MISSING_SHARE].index.tolist()
    return df.drop(columns=too_sparse), redundant, too_sparse


def fix_anomalies(df):
    """DAYS_EMPLOYED = 365243 -> стаж 0 + флаг аномалии."""
    df = df.copy()
    anom = df["days_employed"] == DAYS_EMPLOYED_ANOMALY
    df["days_employed_anom"] = anom.astype(int)
    df.loc[anom, "days_employed"] = 0
    return df


def add_missing_flags(df):
    df = df.copy()
    for flag, col in MISSING_FLAGS.items():
        if col in df.columns:
            df[flag] = df[col].isna().astype(int)
    return df


def fill_missing(df, train_mask):
    """Числовые - медиана train, категориальные - отдельная категория 'Unknown'."""
    df = df.copy()
    num_cols = numeric_columns(df)
    medians = df.loc[train_mask, num_cols].median()
    df[num_cols] = df[num_cols].fillna(medians)
    for c in categorical_columns(df):
        if c != "sample":
            df[c] = df[c].fillna("Unknown")
    return df


def clip_outliers(df, train_mask):
    """Обрезка непрерывных признаков по квантилям 0.1% и 99.9% train (винзоризация)."""
    df = df.copy()
    cont = [c for c in numeric_columns(df) if df[c].nunique() > 2]
    low = df.loc[train_mask, cont].quantile(CLIP_QUANTILES[0])
    high = df.loc[train_mask, cont].quantile(CLIP_QUANTILES[1])
    clipped = ((df[cont] < low) | (df[cont] > high)).sum()
    df[cont] = df[cont].clip(lower=low, upper=high, axis=1)
    return df, clipped[clipped > 0].sort_values(ascending=False)


def clean_application(raw):
    """Полный цикл очистки. Возвращает очищенный DataFrame и отчет о сделанном."""
    report = {"rows_raw": len(raw)}
    df = drop_duplicates_and_bad_rows(raw)
    report["rows_removed"] = len(raw) - len(df)
    df = add_sample_split(df)
    train = df["sample"] == "train"
    report["anomaly_days_employed"] = int((df["days_employed"] == DAYS_EMPLOYED_ANOMALY).sum())
    df = add_missing_flags(df)
    df, report["dropped_redundant"], report["dropped_sparse"] = drop_redundant_columns(df)
    df = fix_anomalies(df)
    df = fill_missing(df, train)
    df, report["clipped"] = clip_outliers(df, train)
    report["rows_clean"] = len(df)
    report["missing_left"] = int(df.isna().sum().sum())
    return df, report
