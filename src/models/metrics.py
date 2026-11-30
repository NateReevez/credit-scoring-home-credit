"""Метрики качества скоринговых моделей."""
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score, roc_curve


def gini(y, p):
    return 2 * roc_auc_score(y, p) - 1


def ks(y, p):
    """Статистика Колмогорова-Смирнова: максимальный разрыв между TPR и FPR."""
    fpr, tpr, _ = roc_curve(y, p)
    return float(np.max(tpr - fpr))


def summary(y, p):
    return {"AUC": roc_auc_score(y, p), "Gini": gini(y, p), "KS": ks(y, p)}


def bootstrap_auc_ci(y, p, n=500, alpha=0.05, seed=42):
    """Доверительный интервал AUC бутстрепом."""
    rng = np.random.default_rng(seed)
    y, p = np.asarray(y), np.asarray(p)
    aucs = []
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        if y[idx].min() == y[idx].max():
            continue
        aucs.append(roc_auc_score(y[idx], p[idx]))
    return np.quantile(aucs, [alpha / 2, 1 - alpha / 2])


def _midrank(x):
    return stats.rankdata(x)


def delong_test(y, p1, p2):
    """Тест DeLong: значимо ли различаются AUC двух моделей на одних и тех же клиентах.
    Возвращает (AUC1, AUC2, z, p-value)."""
    y = np.asarray(y)
    pos, neg = y == 1, y == 0
    m, n = pos.sum(), neg.sum()
    v01, v10, aucs = [], [], []
    for p in (np.asarray(p1), np.asarray(p2)):
        tx, ty, tz = _midrank(p[pos]), _midrank(p[neg]), _midrank(np.concatenate([p[pos], p[neg]]))
        auc = (tz[:m].sum() - m * (m + 1) / 2) / (m * n)
        v01.append((tz[:m] - tx) / n)
        v10.append(1 - (tz[m:] - ty) / m)
        aucs.append(auc)
    s01, s10 = np.cov(np.vstack(v01)), np.cov(np.vstack(v10))
    s = s01 / m + s10 / n
    var = s[0, 0] + s[1, 1] - 2 * s[0, 1]
    if var <= 1e-12:                       # предсказания совпадают - разницы нет
        return aucs[0], aucs[1], 0.0, 1.0
    z = (aucs[0] - aucs[1]) / np.sqrt(var)
    return aucs[0], aucs[1], z, 2 * stats.norm.sf(abs(z))


def score_bands(y, score, n_bands=10):
    """Таблица по децилям балла: сколько клиентов и какой дефолт в каждой группе."""
    df = pd.DataFrame({"y": np.asarray(y), "score": np.asarray(score)})
    df["band"] = pd.qcut(df["score"], n_bands, duplicates="drop")
    t = df.groupby("band", observed=True).agg(clients=("y", "size"), bad=("y", "sum"), bad_rate=("y", "mean"))
    return t.sort_index(ascending=False)
