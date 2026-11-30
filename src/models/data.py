"""Загрузка выборок для моделей из слоев features / enriched."""
from src.db import read_sql

SERVICE = ["sk_id_curr", "target", "sample"]


def load_model_matrix(engine):
    """enriched.model_features: числовая матрица (one-hot) для ML-алгоритмов."""
    df = read_sql(engine, "SELECT * FROM enriched.model_features ORDER BY sk_id_curr")
    features = [c for c in df.columns if c not in SERVICE]
    train, test = df[df["sample"] == "train"], df[df["sample"] == "test"]
    return (train[features].reset_index(drop=True), test[features].reset_index(drop=True),
            train["target"].reset_index(drop=True), test["target"].reset_index(drop=True), features)


def load_client_features(engine):
    """features.client_features: витрина с текстовыми категориями (для скор-карты)."""
    df = read_sql(engine, "SELECT * FROM features.client_features ORDER BY sk_id_curr")
    return (df[df["sample"] == "train"].reset_index(drop=True),
            df[df["sample"] == "test"].reset_index(drop=True))
