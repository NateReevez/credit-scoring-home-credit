"""Юнит-тесты скор-карты, метрик, экономики, fairness и подготовки входа (src/models)."""
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from src.models import economics, fairness, metrics, preprocess, scorecard


@pytest.fixture
def toy():
    rng = np.random.default_rng(0)
    n = 4000
    x1 = rng.uniform(0, 1, n)
    cat = rng.choice(["a", "b", "c"], n)
    risk = 0.3 * (1 - x1) + np.where(cat == "c", 0.1, 0)
    y = pd.Series((rng.uniform(0, 1, n) < risk).astype(int))
    X = pd.DataFrame({"x1": x1, "x2": rng.uniform(0, 1, n), "cat": cat})
    return X, y


# ---------- скор-карта ----------
def test_tree_bins_and_woe(toy):
    X, y = toy
    edges = scorecard.tree_bins(X["x1"], y)
    assert edges[0] == -np.inf and edges[-1] == np.inf and len(edges) <= scorecard.MAX_BINS + 1
    tab = scorecard.woe_table(pd.cut(X["x1"], edges).astype(str), y)
    assert tab["share"].sum() == pytest.approx(1.0)
    assert tab["iv"].sum() > 0


def test_scorecard_fit_predict_score(toy):
    X, y = toy
    sc = scorecard.Scorecard().fit_bins(X, y)
    feats, _ = scorecard.select_woe_features(sc, X)
    assert "x1" in feats
    sc, removed = scorecard.fit_with_sign_check(sc, X, y, feats)
    assert (sc.coefficients() <= 0).all()
    p = sc.predict_proba(X)
    assert p.min() >= 0 and p.max() <= 1
    assert roc_auc_score(y, p) > 0.6
    score = sc.score(X)
    assert np.corrcoef(score, p)[0, 1] < -0.9              # выше балл -> ниже PD
    assert len(sc.table()) > 0
    assert np.all(np.diff(sc.score_to_pd([500, 600, 700])) < 0)


def test_scorecard_unknown_category(toy):
    X, y = toy
    sc = scorecard.Scorecard().fit_bins(X, y).fit(X, y, ["x1", "cat"])
    new = X.head(2).copy()
    new["cat"] = "zzz"
    assert (sc.transform(new)["cat"] == 0).all()           # незнакомая категория -> WoE 0


# ---------- метрики ----------
def test_metrics_basic():
    y = np.array([0, 0, 1, 1])
    p = np.array([0.1, 0.2, 0.8, 0.9])
    s = metrics.summary(y, p)
    assert s["AUC"] == 1.0 and s["Gini"] == 1.0 and s["KS"] == 1.0


def test_delong_identical_models():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 500)
    p = rng.uniform(0, 1, 500)
    a1, a2, z, pval = metrics.delong_test(y, p, p)
    assert a1 == a2 and pval == 1.0


def test_delong_detects_better_model():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 3000)
    good = y + rng.normal(0, 0.8, 3000)
    bad = y + rng.normal(0, 3, 3000)
    a1, a2, z, pval = metrics.delong_test(y, good, bad)
    assert a1 > a2 and pval < 0.001


def test_bootstrap_ci_and_bands():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 1000)
    p = y * 0.3 + rng.uniform(0, 1, 1000)
    low, high = metrics.bootstrap_auc_ci(y, p, n=100)
    assert low < roc_auc_score(y, p) < high
    bands = metrics.score_bands(y, -p, n_bands=5)
    assert bands["clients"].sum() == 1000


# ---------- экономика ----------
def test_economics_values():
    e = economics.LoanEconomics()
    assert e.profit_good(1) == pytest.approx(0.05)
    assert e.profit_bad(1) < 0
    assert e.p_default_given_bad == pytest.approx(0.48)
    assert 0.1 < e.breakeven_pd() < 0.2


def test_profit_curve():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 2000)
    p = np.clip(y * 0.3 + rng.uniform(0, 0.5, 2000), 0, 1)
    curve = economics.profit_curve(y, p, np.full(2000, 100.0))
    assert curve["approval_rate"].is_monotonic_increasing
    assert curve["profit"].max() > economics.approve_all_profit(y, np.full(2000, 100.0))


# ---------- fairness ----------
def test_group_report():
    groups = ["a"] * 4 + ["b"] * 4
    y = [0, 0, 1, 0, 0, 1, 1, 0]
    p = [0.1, 0.1, 0.9, 0.1, 0.9, 0.9, 0.9, 0.1]
    rep = fairness.group_report(groups, y, p, threshold=0.5)
    assert rep.loc["a", "approval_rate"] == 0.75 and rep.loc["b", "approval_rate"] == 0.25
    assert rep.loc["b", "disparate_impact"] == pytest.approx(1 / 3)
    assert not rep.loc["b", "passes_4_5_rule"]


def test_age_group():
    assert list(fairness.age_group(pd.Series([22, 30, 45, 65]))) == ["<25", "25-39", "40-59", "60+"]


# ---------- подготовка входа ----------
def test_to_model_matrix():
    cols = ["x", "cat__a", "cat__b", "cat__other"]
    df = pd.DataFrame({"x": [1.0, 2.0, 3.0], "cat": ["a", "b", "zzz"]})
    m = preprocess.to_model_matrix(df, ["x", "cat"], cols)
    assert list(m.columns) == cols
    assert m.loc[2, "cat__other"] == 1 and m.loc[0, "cat__a"] == 1
    assert preprocess.categorical_levels(cols) == {"cat": ["a", "b", "other"]}
