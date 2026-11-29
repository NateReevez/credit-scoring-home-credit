"""Скоринговая карта: биннинг -> WoE -> логистическая регрессия -> баллы.

Биннинг числовых признаков - решающим деревом (до MAX_BINS бинов, в каждом не меньше 5% клиентов):
так бины подбираются под таргет и могут ловить немонотонные зависимости.
Категориальные признаки - каждая категория отдельный бин (редкие уже объединены в слое features).
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

MAX_BINS = 6
MIN_BIN_SHARE = 0.05

# Шкала баллов: 600 баллов = шансы 50:1 (хороший:плохой), +20 баллов = шансы удваиваются
BASE_SCORE = 600
BASE_ODDS = 50
PDO = 20


def is_numeric(s):
    return pd.api.types.is_numeric_dtype(s) and s.nunique() > 2


def tree_bins(x, y, max_bins=MAX_BINS, min_share=MIN_BIN_SHARE):
    """Границы бинов из решающего дерева."""
    tree = DecisionTreeClassifier(max_leaf_nodes=max_bins, min_samples_leaf=min_share, random_state=42)
    tree.fit(x.to_frame(), y)
    thresholds = sorted(t for t in tree.tree_.threshold if t != -2)   # -2 = лист без разбиения
    return [-np.inf] + thresholds + [np.inf]


def woe_table(bins, y):
    """WoE и IV по бинам. WoE = ln(доля хороших / доля плохих): чем выше WoE, тем ниже риск."""
    tab = pd.crosstab(bins, y)
    tab.columns = ["good", "bad"]
    good = (tab["good"] + 0.5) / (tab["good"].sum() + 0.5)
    bad = (tab["bad"] + 0.5) / (tab["bad"].sum() + 0.5)
    tab["share"] = (tab["good"] + tab["bad"]) / len(y)
    tab["bad_rate"] = tab["bad"] / (tab["good"] + tab["bad"])
    tab["woe"] = np.log(good / bad)
    tab["iv"] = (good - bad) * tab["woe"]
    return tab


class Scorecard:
    def __init__(self, C=1.0):
        self.C = C
        self.edges = {}       # границы бинов для числовых признаков
        self.woe = {}         # таблица WoE по каждому признаку
        self.model = None
        self.features = []

    # ---------- биннинг и WoE ----------
    def _bin(self, x, feature):
        if feature in self.edges:
            return pd.cut(x, bins=self.edges[feature]).astype(str)
        return x.astype(str)

    def fit_bins(self, X, y):
        for f in X.columns:
            if is_numeric(X[f]):
                self.edges[f] = tree_bins(X[f], y)
            self.woe[f] = woe_table(self._bin(X[f], f), y)
        return self

    def iv(self):
        return pd.Series({f: t["iv"].sum() for f, t in self.woe.items()}).sort_values(ascending=False)

    def transform(self, X):
        """Заменяет значения признаков на WoE их бина. Незнакомая категория -> WoE 0 (средний риск)."""
        out = pd.DataFrame(index=X.index)
        for f in self.features:
            out[f] = self._bin(X[f], f).map(self.woe[f]["woe"]).fillna(0.0)
        return out

    # ---------- модель ----------
    def fit(self, X, y, features):
        self.features = list(features)
        self.model = LogisticRegression(C=self.C, max_iter=1000)
        self.model.fit(self.transform(X), y)
        return self

    def coefficients(self):
        return pd.Series(self.model.coef_[0], index=self.features).sort_values()

    def predict_proba(self, X):
        """Вероятность дефолта (PD)."""
        return self.model.predict_proba(self.transform(X))[:, 1]

    # ---------- баллы ----------
    @property
    def factor(self):
        return PDO / np.log(2)

    @property
    def offset(self):
        return BASE_SCORE - self.factor * np.log(BASE_ODDS)

    def table(self):
        """Скоринговая карта: признак, бин, WoE, баллы."""
        rows = []
        for f, coef in zip(self.features, self.model.coef_[0]):
            t = self.woe[f]
            for b, r in t.iterrows():
                rows.append({"feature": f, "bin": b, "share": r["share"], "bad_rate": r["bad_rate"],
                             "woe": r["woe"], "points": round(-self.factor * coef * r["woe"])})
        return pd.DataFrame(rows)

    def base_points(self):
        return round(self.offset - self.factor * self.model.intercept_[0])

    def score(self, X):
        """Итоговый балл клиента = базовый балл + сумма баллов по признакам."""
        woe = self.transform(X)
        points = -self.factor * woe * self.model.coef_[0]
        return self.base_points() + points.round().sum(axis=1).astype(int)

    def score_to_pd(self, score):
        odds_good = np.exp((np.asarray(score) - self.offset) / self.factor)
        return 1 / (1 + odds_good)


MIN_IV = 0.02
MAX_WOE_CORR = 0.7


def select_woe_features(sc, X, min_iv=MIN_IV, max_corr=MAX_WOE_CORR):
    """Отбор после биннинга: IV >= 0.02, затем из пар с корреляцией WoE > 0.7 оставляем признак с большим IV."""
    iv = sc.iv()
    candidates = iv[iv >= min_iv].index.tolist()
    woe = pd.DataFrame({f: sc._bin(X[f], f).map(sc.woe[f]["woe"]) for f in candidates})
    corr = woe.corr().abs()
    kept, dropped = [], {}
    for f in candidates:
        partner = next((k for k in kept if corr.loc[f, k] > max_corr), None)
        if partner:
            dropped[f] = partner
        else:
            kept.append(f)
    return kept, dropped


def fit_with_sign_check(sc, X, y, features):
    """Обучает модель и по одному убирает признаки с положительным коэффициентом.

    В скор-карте на WoE все коэффициенты должны быть отрицательными (выше WoE -> ниже риск).
    Положительный знак - следствие мультиколлинеарности: баллы такого признака противоречили бы логике.
    """
    features = list(features)
    removed = []
    sc.fit(X, y, features)
    while (sc.coefficients() > 0).any():
        worst = sc.coefficients().idxmax()
        features.remove(worst)
        removed.append(worst)
        sc.fit(X, y, features)
    return sc, removed
