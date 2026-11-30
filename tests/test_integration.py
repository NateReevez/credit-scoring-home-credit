"""Интеграционные тесты: сохраненная модель, REST API, работа с PostgreSQL."""
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from api.schemas import ClientFeatures
from src.models.predict import pd_to_score

EXAMPLE = ClientFeatures.model_config["json_schema_extra"]["example"]


# ---------- модель ----------
def test_model_self_check(scoring_model):
    check = scoring_model.self_check()
    assert check["status"] == "ok" and check["max_diff"] < 1e-6


def test_model_scores_reference(scoring_model):
    res = scoring_model.score(scoring_model.reference)
    assert set(res.columns) == {"pd", "score", "decision", "reason_codes"}
    assert res["pd"].between(0, 1).all()
    assert set(res["decision"]) <= {"approve", "reject"}
    assert (res.loc[res["pd"] < scoring_model.threshold, "decision"] == "approve").all()


def test_pd_to_score_monotonic():
    scores = pd_to_score([0.01, 0.05, 0.2, 0.5])
    assert np.all(np.diff(scores) < 0)
    assert pd_to_score([1 / 51])[0] == 600                 # шансы 50:1 -> 600 баллов


# ---------- API ----------
@pytest.fixture(scope="module")
def client(scoring_model):
    from api.main import app
    with TestClient(app) as c:
        yield c


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"


def test_score_valid(client):
    r = client.post("/score", json=EXAMPLE)
    assert r.status_code == 200
    body = r.json()
    assert 0 <= body["pd"] <= 1
    assert body["decision"] in {"approve", "reject"}
    assert body["latency_ms"] < 200                        # бизнес-требование по времени инференса


def test_score_normalizes_categories(client):
    raw = {**EXAMPLE, "organization_type": "Business Entity Type 3"}
    assert client.post("/score", json=raw).json()["pd"] == client.post("/score", json=EXAMPLE).json()["pd"]


@pytest.mark.parametrize("field,value", [("ext_source_2", 1.5), ("age_years", 10), ("flag_document_3", 2)])
def test_score_invalid_input(client, field, value):
    assert client.post("/score", json={**EXAMPLE, field: value}).status_code == 422


def test_score_missing_field(client):
    bad = {k: v for k, v in EXAMPLE.items() if k != "ext_source_mean"}
    assert client.post("/score", json=bad).status_code == 422


def test_score_batch(client):
    risky = {**EXAMPLE, "ext_source_mean": 0.1, "ext_source_2": 0.05, "ext_source_3": 0.05, "ext_source_1": 0.1}
    r = client.post("/score/batch", json={"clients": [EXAMPLE, risky]})
    assert r.status_code == 200
    res = r.json()["results"]
    assert len(res) == 2 and res[1]["pd"] > res[0]["pd"]


# ---------- PostgreSQL (пропускается, если база не запущена) ----------
@pytest.fixture(scope="module")
def engine():
    from sqlalchemy import text
    from src.db import get_engine
    eng = get_engine()
    try:
        with eng.connect() as conn:
            conn.execute(text("SELECT 1"))
    except Exception:
        pytest.skip("PostgreSQL не запущен")
    return eng


def test_db_write_read_roundtrip(engine):
    from src.db import read_sql, table_count, write_table
    with engine.begin() as conn:
        conn.exec_driver_sql("CREATE SCHEMA IF NOT EXISTS test_tmp")
    df = pd.DataFrame({"id": [1, 2, 3], "name": ["a", "b", "c"], "flag": [True, False, True], "x": [0.5, np.nan, 2.0]})
    write_table(engine, df, "test_tmp", "roundtrip")
    back = read_sql(engine, "SELECT * FROM test_tmp.roundtrip ORDER BY id")
    assert table_count(engine, "test_tmp", "roundtrip") == 3
    assert back["name"].tolist() == ["a", "b", "c"]
    assert back["flag"].tolist() == [True, False, True]
    assert np.isnan(back["x"].iloc[1])
    with engine.begin() as conn:
        conn.exec_driver_sql("DROP SCHEMA test_tmp CASCADE")


def test_db_layers_exist(engine):
    from src.db import read_sql
    tables = read_sql(engine, "SELECT table_schema, table_name FROM information_schema.tables "
                              "WHERE table_schema IN ('raw', 'cleaned', 'features', 'enriched')")
    if tables.empty:
        pytest.skip("Слои еще не построены (python -m src.etl_pipeline)")
    assert set(tables["table_schema"]) == {"raw", "cleaned", "features", "enriched"}
