"""Работа с PostgreSQL: подключение, выполнение SQL-файлов, чтение и запись таблиц.

Большие таблицы читаем и пишем через COPY (через временный файл):
это в разы быстрее и экономнее по памяти, чем pd.read_sql / to_sql.
"""
import tempfile

import pandas as pd
from sqlalchemy import create_engine

from src.config import DB_URL, SQL_DIR

CHUNK_ROWS = 50_000


def get_engine(url=DB_URL):
    return create_engine(url)


def run_sql_file(engine, filename):
    """Выполняет SQL-файл из папки sql/ целиком."""
    sql = (SQL_DIR / filename).read_text(encoding="utf-8")
    with engine.begin() as conn:
        conn.exec_driver_sql(sql)


def read_sql(engine, query):
    """Результат SELECT-запроса -> DataFrame (через COPY ... TO STDOUT)."""
    raw_conn = engine.raw_connection()
    try:
        with tempfile.TemporaryFile(mode="w+", encoding="utf-8") as tmp:
            with raw_conn.cursor() as cur:
                cur.copy_expert(f"COPY ({query}) TO STDOUT WITH CSV HEADER", tmp)
            tmp.seek(0)
            df = pd.read_csv(tmp, low_memory=False)
    finally:
        raw_conn.close()
    # boolean из PostgreSQL приходит как 't'/'f'
    for col in df.columns:
        if df[col].dtype == object or pd.api.types.is_string_dtype(df[col]):
            if set(df[col].dropna().unique()) <= {"t", "f"} and df[col].notna().any():
                df[col] = df[col].map({"t": True, "f": False})
    return df


def write_table(engine, df, schema, table):
    """Пересоздает таблицу schema.table и заливает в нее DataFrame через COPY (частями)."""
    with engine.begin() as conn:
        conn.exec_driver_sql(f"DROP TABLE IF EXISTS {schema}.{table} CASCADE")
    df.head(0).to_sql(table, engine, schema=schema, index=False)
    cols = ", ".join(f'"{c}"' for c in df.columns)
    raw_conn = engine.raw_connection()
    try:
        with raw_conn.cursor() as cur:
            for start in range(0, len(df), CHUNK_ROWS):
                with tempfile.TemporaryFile(mode="w+", encoding="utf-8") as tmp:
                    df.iloc[start:start + CHUNK_ROWS].to_csv(tmp, index=False, header=False)
                    tmp.seek(0)
                    cur.copy_expert(f"COPY {schema}.{table} ({cols}) FROM STDIN WITH CSV", tmp)
        raw_conn.commit()
    finally:
        raw_conn.close()


def table_count(engine, schema, table):
    return int(read_sql(engine, f"SELECT COUNT(*) AS n FROM {schema}.{table}")["n"].iloc[0])
