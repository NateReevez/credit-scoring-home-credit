"""Преобразование признаков клиента (как в features.client_features) в матрицу модели (как в enriched.model_features).

Используется при инференсе (API): на вход приходят понятные признаки с текстовыми категориями,
на выходе - те же one-hot столбцы и в том же порядке, что при обучении.
"""
import pandas as pd


def categorical_levels(model_columns):
    """{'occupation_type': ['laborers', 'other', ...], ...} из имен one-hot столбцов вида 'признак__категория'."""
    levels = {}
    for col in model_columns:
        if "__" in col:
            feature, level = col.split("__", 1)
            levels.setdefault(feature, []).append(level)
    return levels


def to_model_matrix(df, input_features, model_columns):
    """df с признаками input_features -> DataFrame со столбцами model_columns."""
    levels = categorical_levels(model_columns)
    df = df[input_features].copy()
    for feature, known in levels.items():
        values = df[feature].astype(str)
        # незнакомую категорию считаем редкой -> 'other' (если такой столбец был при обучении)
        fallback = "other" if "other" in known else None
        df[feature] = values.where(values.isin(known), fallback)
    matrix = pd.get_dummies(df, columns=list(levels), prefix_sep="__", dtype=int)
    return matrix.reindex(columns=model_columns, fill_value=0)
