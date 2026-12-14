"""Тесты feature store: скрапинг ставки, онлайн-хранилище (fakeredis), offline-функции PostgreSQL, эндпоинты API."""
from datetime import date

import fakeredis
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.feature_store import scraping
from src.feature_store.online import OnlineFeatureStore
from src.models.economics import breakeven_pd_for_key_rate, margin_for_key_rate

HTML = """<html><body><h1>Ключевая ставка</h1>
<table class="data"><tr><th>Дата</th><th>Ставка</th></tr>
<tr><td>27.11.2026</td><td>14,00</td></tr>
<tr><td>26.11.2026</td><td>14,00</td></tr>
<tr><td>23.10.2026</td><td>14,50</td></tr></table></body></html>"""


@pytest.fixture
def store():
    return OnlineFeatureStore(fakeredis.FakeRedis(decode_responses=True))


# ---------- скрапинг ----------
def test_parse_key_rate_table():
    df = scraping.parse_key_rate_table(HTML)
    assert list(df.columns) == ["rate_date", "key_rate"]
    assert df["rate_date"].iloc[0] == date(2026, 10, 23)          # отсортировано по дате
    assert df["key_rate"].tolist() == [14.5, 14.0, 14.0]


def test_fetch_key_rate_uses_period(monkeypatch):
    calls = {}

    class FakeResponse:
        text = HTML
        def raise_for_status(self):
            pass

    class FakeSession:
        def get(self, url, params, headers, timeout):
            calls.update(params)
            return FakeResponse()

    df = scraping.fetch_key_rate(date(2026, 1, 1), date(2026, 11, 30), session=FakeSession())
    assert calls["UniDbQuery.From"] == "01.01.2026" and calls["UniDbQuery.To"] == "30.11.2026"
    assert len(df) == 3


def test_breakeven_depends_on_key_rate():
    assert margin_for_key_rate(14) == pytest.approx(0.025)
    assert breakeven_pd_for_key_rate(14) == pytest.approx(0.1555, abs=1e-3)
    assert breakeven_pd_for_key_rate(10) > breakeven_pd_for_key_rate(14) > breakeven_pd_for_key_rate(16)
    assert breakeven_pd_for_key_rate(18) == 0.0                     # маржа отрицательная


# ---------- онлайн-хранилище ----------
def test_online_write_and_read(store):
    df = pd.DataFrame({"sk_id_curr": [1, 2], "feature_timestamp": ["t", "t"], "feature_version": ["v1", "v1"],
                       "ext_source_mean": [0.5, 0.2], "occupation_type": ["laborers", "managers"], "documents_cnt": [1, 0]})
    assert store.write_frame(df) == 2
    assert store.get(1) == {"ext_source_mean": 0.5, "occupation_type": "laborers", "documents_cnt": 1}
    assert store.get(999) is None
    assert set(store.get_many([1, 2, 999])) == {1, 2}
    assert store.meta()["clients"] == "2"


def test_online_macro(store):
    assert store.get_macro() is None
    store.set_macro(14.0, date(2026, 11, 27))
    assert store.get_macro() == {"key_rate": 14.0, "rate_date": "2026-11-27"}


# ---------- offline (PostgreSQL) + API ----------
@pytest.fixture(scope="module")
def engine():
    from sqlalchemy import text
    from src.db import get_engine
    eng = get_engine()
    try:
        with eng.connect() as conn:
            exists = conn.execute(text("SELECT to_regclass('features.client_features')")).scalar()
    except Exception:
        pytest.skip("PostgreSQL не запущен")
    if exists is None:
        pytest.skip("Слои данных не построены")
    return eng


def test_offline_backfill_and_point_in_time(engine):
    from src.db import read_sql
    from src.feature_store.offline import backfill, create_store, features_as_of
    create_store(engine)
    ids = read_sql(engine, "SELECT sk_id_curr FROM features.client_features WHERE sample = 'test' ORDER BY sk_id_curr LIMIT 3")["sk_id_curr"].tolist()
    res = backfill(engine, as_of="2020-01-01T00:00:00+00:00", ids=ids)
    assert res["application_features"] == 3 and res["bureau_features"] == 3
    assert backfill(engine, as_of="2020-01-01T00:00:00+00:00", ids=ids)["application_features"] == 3   # повтор идемпотентен
    snap = features_as_of(engine, "2020-06-01", ids)
    assert sorted(snap["sk_id_curr"]) == sorted(ids)
    assert features_as_of(engine, "2019-01-01", ids).empty                                            # до среза признаков нет
    with engine.begin() as conn:                                                                       # убираем тестовый срез
        for table in ["application_features", "bureau_features"]:
            conn.exec_driver_sql(f"DELETE FROM feature_store.{table} WHERE feature_timestamp = '2020-01-01T00:00:00+00:00'")


def test_api_client_scoring_and_macro(engine, scoring_model, store):
    from api.main import app, state
    from src.db import read_sql
    df = read_sql(engine, "SELECT * FROM feature_store.latest_features WHERE sk_id_curr IN "
                          "(SELECT sk_id_curr FROM features.client_features WHERE sample = 'test' ORDER BY sk_id_curr LIMIT 2)")
    store.write_frame(df)
    store.set_macro(14.0, date(2026, 11, 27))
    cid = int(df["sk_id_curr"].iloc[0])
    with TestClient(app) as client:
        state["online"] = store
        r = client.get(f"/score/client/{cid}")
        assert r.status_code == 200
        features = store.get(cid)
        assert r.json()["pd"] == client.post("/score", json=features).json()["pd"]
        assert client.get("/score/client/1").status_code == 404
        m = client.get("/macro").json()
        assert m["key_rate"] == 14.0 and abs(m["breakeven_pd"] - m["model_threshold"]) < 0.02
        assert m["threshold_review_needed"] is False
        state["online"] = None
        assert client.get("/macro").status_code == 503
