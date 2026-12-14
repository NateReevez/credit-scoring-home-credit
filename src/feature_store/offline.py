"""Offline Feature Store (PostgreSQL): ETL raw -> feature engineering -> запись срезов признаков в хранилище.

Запуск из корня проекта:  python -m src.feature_store.offline
(слои raw/cleaned/features должны быть построены: python -m src.etl_pipeline)
"""
import argparse
from datetime import datetime, timezone

from sqlalchemy import text

from src.db import get_engine, read_sql, run_sql_file, table_count


def create_store(engine):
    """Схема feature_store: таблицы групп признаков, функции backfill и point-in-time."""
    run_sql_file(engine, "feature_store.sql")


def backfill(engine, as_of=None, ids=None):
    """Записывает срез признаков на момент as_of (по умолчанию - сейчас) для клиентов ids (None = все)."""
    as_of = as_of or datetime.now(timezone.utc)
    with engine.begin() as conn:
        params = {"as_of": as_of, "ids": list(ids) if ids is not None else None}
        app = conn.execute(text("SELECT feature_store.backfill_application_features(:as_of, CAST(:ids AS BIGINT[]))"), params).scalar()
        bur = conn.execute(text("SELECT feature_store.backfill_bureau_features(:as_of, CAST(:ids AS BIGINT[]))"), params).scalar()
    return {"application_features": app, "bureau_features": bur, "as_of": as_of}


def features_as_of(engine, as_of, ids=None):
    """Признаки клиентов на момент as_of (point-in-time) -> DataFrame."""
    ids_sql = "NULL" if ids is None else "ARRAY[" + ",".join(str(int(i)) for i in ids) + "]::BIGINT[]"
    return read_sql(engine, f"SELECT * FROM feature_store.features_as_of('{as_of}'::timestamptz, {ids_sql})")


def run(as_of=None):
    engine = get_engine()
    create_store(engine)
    result = backfill(engine, as_of)
    print(f"Срез признаков на {result['as_of']:%Y-%m-%d %H:%M}: "
          f"application_features {result['application_features']}, bureau_features {result['bureau_features']}")
    print("Клиентов в хранилище:", table_count(engine, "feature_store", "entity_client"))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Offline feature store: создание схемы и срез признаков")
    parser.add_argument("--as-of", help="момент среза, например 2026-11-01 (по умолчанию - сейчас)")
    args = parser.parse_args()
    run(datetime.fromisoformat(args.as_of).replace(tzinfo=timezone.utc) if args.as_of else None)
