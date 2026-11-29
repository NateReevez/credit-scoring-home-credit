"""ETL-пайплайн: raw -> cleaned -> features -> enriched.

Запуск из корня проекта:  python -m src.etl_pipeline
"""
from src.data.cleaning import clean_application
from src.data.features import build_application_features
from src.data.load_raw import load_raw
from src.data.selection import build_enriched, select_features
from src.db import get_engine, read_sql, run_sql_file, table_count, write_table


def build_cleaned(engine):
    raw = read_sql(engine, "SELECT * FROM raw.application_train")
    cleaned, report = clean_application(raw)
    write_table(engine, cleaned, "cleaned", "application")
    run_sql_file(engine, "layers.sql")        # cleaned.bureau + features.bureau_agg
    return report


def build_features(engine):
    cleaned = read_sql(engine, "SELECT * FROM cleaned.application")
    feats, grouped = build_application_features(cleaned)
    write_table(engine, feats, "features", "application_features")
    run_sql_file(engine, "features.sql")      # + агрегаты бюро -> features.client_features
    return grouped


def build_enriched_layer(engine):
    df = read_sql(engine, "SELECT * FROM features.client_features")
    ivs = select_features(df)
    model, audit = build_enriched(df, ivs)
    write_table(engine, ivs, "enriched", "feature_selection")
    write_table(engine, model, "enriched", "model_features")
    write_table(engine, audit, "enriched", "audit_attributes")
    return ivs


def run(load=True):
    engine = get_engine()
    if load:
        load_raw(engine)
    build_cleaned(engine)
    build_features(engine)
    build_enriched_layer(engine)
    for schema, table in [("raw", "application_train"), ("raw", "bureau"),
                          ("cleaned", "application"), ("cleaned", "bureau"),
                          ("features", "client_features"),
                          ("enriched", "model_features"), ("enriched", "audit_attributes")]:
        print(f"{schema}.{table}: {table_count(engine, schema, table)} строк")


if __name__ == "__main__":
    run()
