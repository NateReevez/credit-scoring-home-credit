"""Обогащение данных веб-скрапингом: ключевая ставка Банка России (cbr.ru).

Ставка — главный макро-фактор для потребкредитования: от нее зависит стоимость фондирования,
маржа и, значит, точка безубыточности PD (порог одобрения).

Запуск из корня проекта:  python -m src.feature_store.scraping --days 730
"""
import argparse
from datetime import date, timedelta
from io import StringIO

import pandas as pd
import requests
from sqlalchemy import text

from src.db import get_engine

URL = "https://www.cbr.ru/hd_base/KeyRate/"
HEADERS = {"User-Agent": "Mozilla/5.0 (credit-scoring study project)"}


def parse_key_rate_table(html):
    """HTML страницы ЦБ -> DataFrame(rate_date, key_rate). Ищем таблицу со столбцами «Дата» и «Ставка»."""
    tables = pd.read_html(StringIO(html), match="Ставка", decimal=",", thousands=" ")
    df = tables[0]
    df.columns = [str(c).strip() for c in df.columns]
    df = df.rename(columns={"Дата": "rate_date", "Ставка": "key_rate"})[["rate_date", "key_rate"]]
    df["rate_date"] = pd.to_datetime(df["rate_date"], format="%d.%m.%Y").dt.date
    df["key_rate"] = pd.to_numeric(df["key_rate"].astype(str).str.replace(",", "."), errors="coerce")
    return df.dropna().sort_values("rate_date").reset_index(drop=True)


def fetch_key_rate(date_from, date_to, session=None, timeout=20):
    """Скачивает таблицу ключевой ставки за период."""
    session = session or requests.Session()
    params = {"UniDbQuery.Posted": "True",
              "UniDbQuery.From": date_from.strftime("%d.%m.%Y"),
              "UniDbQuery.To": date_to.strftime("%d.%m.%Y")}
    resp = session.get(URL, params=params, headers=HEADERS, timeout=timeout)
    resp.raise_for_status()
    return parse_key_rate_table(resp.text)


def save_key_rates(engine, df):
    """Запись в offline-хранилище через SQL-функцию feature_store.upsert_key_rate."""
    with engine.begin() as conn:
        for row in df.itertuples():
            conn.execute(text("SELECT feature_store.upsert_key_rate(:d, :r)"), {"d": row.rate_date, "r": row.key_rate})
    return len(df)


def run(days=730, online_store=None):
    df = fetch_key_rate(date.today() - timedelta(days=days), date.today())
    n = save_key_rates(get_engine(), df)
    last = df.iloc[-1]
    print(f"Загружено значений ставки: {n}, текущая ставка {last.key_rate:.2f}% на {last.rate_date}")
    if online_store is not None:
        online_store.set_macro(last.key_rate, last.rate_date)
    return df


if __name__ == "__main__":
    from src.feature_store.online import OnlineFeatureStore

    parser = argparse.ArgumentParser(description="Скрапинг ключевой ставки ЦБ в feature store")
    parser.add_argument("--days", type=int, default=730)
    args = parser.parse_args()
    run(args.days, OnlineFeatureStore())
