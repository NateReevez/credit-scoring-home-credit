"""Загрузка исходных CSV Kaggle в raw-слой PostgreSQL без изменений (COPY из файла)."""
import gzip

from src.config import DATA_RAW
from src.db import run_sql_file

RAW_FILES = {
    "application_train": "application_train.csv",
    "bureau": "bureau.csv",
}


def find_file(name):
    """Ищет файл в data/raw: сначала .csv, потом .csv.gz."""
    for path in [DATA_RAW / name, DATA_RAW / (name + ".gz")]:
        if path.exists():
            return path
    raise FileNotFoundError(f"Нет файла {name} в {DATA_RAW}. Скачайте датасет с Kaggle (см. README).")


def open_csv(path):
    if path.suffix == ".gz":
        return gzip.open(path, "rt", encoding="utf-8")
    return open(path, "r", encoding="utf-8")


def load_raw(engine):
    """Создает схемы и raw-таблицы (sql/schema.sql) и заливает в них CSV."""
    run_sql_file(engine, "schema.sql")
    raw_conn = engine.raw_connection()
    try:
        with raw_conn.cursor() as cur:
            for table, filename in RAW_FILES.items():
                cur.execute(f"TRUNCATE raw.{table}")
                with open_csv(find_file(filename)) as f:
                    cur.copy_expert(f"COPY raw.{table} FROM STDIN WITH CSV HEADER", f)
                print(f"raw.{table}: загружено")
        raw_conn.commit()
    finally:
        raw_conn.close()
