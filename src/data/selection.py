"""Отбор признаков и сборка enriched-слоя (features -> enriched).

IV (Information Value) - стандартная для скоринга мера силы признака:
  < 0.02 - бесполезный, 0.02-0.1 - слабый, 0.1-0.3 - средний, > 0.3 - сильный.
"""
import numpy as np
import pandas as pd

from src.config import PROTECTED

MIN_IV = 0.02
MAX_CORR = 0.8
MAX_TOP_SHARE = 0.995   # признак, у которого одно значение встречается в 99.5% строк, считаем константой
N_BINS = 10
SERVICE_COLS = ["sk_id_curr", "target", "sample"]


def information_value(x, y, n_bins=N_BINS):
    """IV признака: числовой режем на квантильные бины, категориальный берем по категориям."""
    if pd.api.types.is_numeric_dtype(x) and x.nunique() > n_bins:
        binned = pd.qcut(x, q=n_bins, duplicates="drop")
        # если почти все значения одинаковые (например, 98% нулей), бины схлопываются - делим на "min / больше min"
        x = binned if binned.nunique() > 1 else (x > x.min()).astype(int)
    tab = pd.crosstab(x, y)
    if tab.shape[1] < 2:
        return 0.0
    good = (tab[0] + 0.5) / (tab[0].sum() + 0.5)   # +0.5 - защита от деления на 0
    bad = (tab[1] + 0.5) / (tab[1].sum() + 0.5)
    woe = np.log(good / bad)
    return float(((good - bad) * woe).sum())


def iv_table(df, target="target"):
    feats = [c for c in df.columns if c not in SERVICE_COLS]
    rows = [(f, information_value(df[f], df[target])) for f in feats]
    return pd.DataFrame(rows, columns=["feature", "iv"]).sort_values("iv", ascending=False).reset_index(drop=True)


def select_features(df):
    """Отбор на train: убираем защищенные признаки, константы, слабые (IV<0.02) и коррелирующие (|r|>0.8)."""
    train = df[df["sample"] == "train"]
    ivs = iv_table(train)
    ivs["reason"] = ""
    ivs.loc[ivs["feature"].isin(PROTECTED), "reason"] = "protected"
    top_share = {f: train[f].value_counts(normalize=True).iloc[0] for f in ivs["feature"]}
    ivs.loc[(ivs["reason"] == "") & (ivs["feature"].map(top_share) > MAX_TOP_SHARE), "reason"] = "constant"
    ivs.loc[(ivs["reason"] == "") & (ivs["iv"] < MIN_IV), "reason"] = "low_iv"

    # Корреляции считаем только между числовыми кандидатами; при |r|>0.8 оставляем признак с большим IV
    candidates = ivs.loc[ivs["reason"] == "", "feature"].tolist()   # уже отсортированы по убыванию IV
    numeric = [f for f in candidates if pd.api.types.is_numeric_dtype(train[f])]
    corr = train[numeric].corr().abs()
    kept = []
    for f in numeric:
        partner = next((k for k in kept if corr.loc[f, k] > MAX_CORR), None)
        if partner:
            ivs.loc[ivs["feature"] == f, "reason"] = f"corr>{MAX_CORR} with {partner}"
        else:
            kept.append(f)
    ivs["selected"] = ivs["reason"] == ""
    return ivs


def build_enriched(df, ivs):
    """Матрица для моделей: отобранные признаки, категориальные -> one-hot. Защищенные - в отдельную таблицу."""
    selected = ivs.loc[ivs["selected"], "feature"].tolist()
    cat = [f for f in selected if not pd.api.types.is_numeric_dtype(df[f])]
    model = pd.get_dummies(df[SERVICE_COLS + selected], columns=cat, prefix_sep="__", dtype=int)
    audit = df[SERVICE_COLS + PROTECTED + ["age_years", "region_rating_client"]].copy()
    return model, audit
