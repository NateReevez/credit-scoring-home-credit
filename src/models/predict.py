"""Загрузка финальной модели и скоринг клиентов (используется в API).

Артефакты в папке models/:
  final_model.joblib       - обученный LightGBM
  model_metadata.json      - версия, входные признаки, столбцы матрицы, порог, метрики, версии библиотек
  reference_sample.csv     - эталонные клиенты с ожидаемой PD для проверки после загрузки
"""
import json
import platform
from importlib.metadata import version

import joblib
import numpy as np
import pandas as pd

from src.config import MODELS_DIR
from src.models.preprocess import to_model_matrix

# Шкала баллов та же, что у скор-карты: 600 = шансы 50:1, +20 баллов = шансы x2
BASE_SCORE, BASE_ODDS, PDO = 600, 50, 20
FACTOR = PDO / np.log(2)
OFFSET = BASE_SCORE - FACTOR * np.log(BASE_ODDS)


def pd_to_score(pd_value):
    pd_value = np.clip(np.asarray(pd_value, dtype=float), 1e-6, 1 - 1e-6)
    return np.round(OFFSET + FACTOR * np.log((1 - pd_value) / pd_value)).astype(int)


class ScoringModel:
    def __init__(self, models_dir=MODELS_DIR):
        self.model = joblib.load(models_dir / "final_model.joblib")
        with open(models_dir / "model_metadata.json", encoding="utf-8") as f:
            self.meta = json.load(f)
        self.reference = pd.read_csv(models_dir / "reference_sample.csv")
        self.input_features = self.meta["input_features"]
        self.model_columns = self.meta["model_columns"]
        self.threshold = self.meta["threshold"]
        self.version = self.meta["model_version"]

    def matrix(self, df):
        return to_model_matrix(df, self.input_features, self.model_columns)

    def predict_pd(self, df):
        return self.model.predict_proba(self.matrix(df))[:, 1]

    def reason_codes(self, X, top=3):
        """Топ-признаки, сильнее всего повысившие риск (вклад SHAP в log-odds)."""
        contrib = self.model.booster_.predict(X, pred_contrib=True)[:, :-1]   # последний столбец - базовое значение
        # one-hot столбцы 'признак__категория' сводим к исходному признаку
        base = pd.Series(self.model_columns).str.split("__").str[0]
        codes = []
        for row in contrib:
            by_feature = pd.Series(row).groupby(base.values).sum().sort_values(ascending=False)
            codes.append(by_feature[by_feature > 0].index[:top].tolist())
        return codes

    def score(self, df):
        """PD, балл, решение и причины для каждого клиента."""
        X = self.matrix(df)
        p = self.model.predict_proba(X)[:, 1]
        return pd.DataFrame({
            "pd": p,
            "score": pd_to_score(p),
            "decision": np.where(p < self.threshold, "approve", "reject"),
            "reason_codes": self.reason_codes(X),
        }, index=df.index)

    def self_check(self, tol=1e-6):
        """Проверка после загрузки: признаки на месте, PD эталонных клиентов совпадает с сохраненной."""
        missing = set(self.input_features) - set(self.reference.columns)
        if missing:
            raise ValueError(f"В эталонной выборке нет признаков: {missing}")
        if self.model.n_features_in_ != len(self.model_columns):
            raise ValueError("Число признаков модели не совпадает с метаданными")
        diff = np.abs(self.predict_pd(self.reference) - self.reference["expected_pd"].values).max()
        if diff > tol:
            raise ValueError(f"PD эталонных клиентов отличается от сохраненной на {diff:.2e}")
        warnings = [f"{lib}: обучено на {v}, установлено {version(lib)}"
                    for lib, v in self.meta["libraries"].items() if version(lib) != v]
        return {"status": "ok", "max_diff": float(diff), "version_warnings": warnings,
                "python": platform.python_version()}


def load_model(models_dir=MODELS_DIR, check=True):
    model = ScoringModel(models_dir)
    if check:
        model.self_check()
    return model
