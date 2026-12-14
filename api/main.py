"""REST API скоринга: по признакам клиента возвращает PD, балл, решение и причины.

Запуск локально:  uvicorn api.main:app --reload
Документация:     http://localhost:8000/docs
"""
import time
from contextlib import asynccontextmanager

import pandas as pd
from fastapi import FastAPI, HTTPException

from api.schemas import BatchRequest, BatchResponse, ClientFeatures, HealthResponse, MacroResponse, ScoreResponse
from src.feature_store.online import OnlineFeatureStore
from src.models.economics import breakeven_pd_for_key_rate, margin_for_key_rate
from src.models.predict import load_model

state = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    state["model"] = load_model(check=True)   # модель загружается один раз и проверяется на эталонных клиентах
    try:                                      # онлайн-хранилище признаков (Redis) - необязательно
        store = OnlineFeatureStore()
        store.r.ping()
        state["online"] = store
    except Exception:
        state["online"] = None
    yield
    state.clear()


app = FastAPI(title="Credit Scoring API", version="1.0.0", lifespan=lifespan,
              description="Скоринг заявок на потребительский кредит (LightGBM, Home Credit)")


def get_model():
    if "model" not in state:
        raise HTTPException(status_code=503, detail="Модель не загружена")
    return state["model"]


def score_frame(clients):
    model = get_model()
    df = pd.DataFrame([c.model_dump() for c in clients])
    start = time.perf_counter()
    result = model.score(df)
    latency = (time.perf_counter() - start) * 1000 / len(df)
    return [ScoreResponse(pd=round(float(r.pd), 6), score=int(r.score), decision=r.decision,
                          reason_codes=r.reason_codes, model_version=model.version, latency_ms=round(latency, 2))
            for r in result.itertuples()]


@app.get("/health", response_model=HealthResponse)
def health():
    model = get_model()
    return HealthResponse(status="ok", model_version=model.version, threshold=model.threshold)


@app.post("/score", response_model=ScoreResponse)
def score(client: ClientFeatures):
    return score_frame([client])[0]


@app.post("/score/batch", response_model=BatchResponse)
def score_batch(request: BatchRequest):
    return BatchResponse(results=score_frame(request.clients))


def get_online():
    if state.get("online") is None:
        raise HTTPException(status_code=503, detail="Онлайн-хранилище признаков (Redis) недоступно")
    return state["online"]


@app.get("/score/client/{sk_id_curr}", response_model=ScoreResponse)
def score_client(sk_id_curr: int):
    """Скоринг клиента по id: признаки читаются из онлайн feature store (Redis)."""
    features = get_online().get(sk_id_curr)
    if features is None:
        raise HTTPException(status_code=404, detail=f"Клиента {sk_id_curr} нет в онлайн-хранилище")
    return score_frame([ClientFeatures(**features)])[0]


@app.get("/macro", response_model=MacroResponse)
def macro():
    """Текущая ключевая ставка (веб-скрапинг) и точка безубыточности PD при ней."""
    m = get_online().get_macro()
    if m is None:
        raise HTTPException(status_code=404, detail="Ключевая ставка не загружена (python -m src.feature_store.scraping)")
    model = get_model()
    breakeven = breakeven_pd_for_key_rate(m["key_rate"])
    return MacroResponse(key_rate=m["key_rate"], rate_date=m["rate_date"], margin=round(margin_for_key_rate(m["key_rate"]), 4),
                         breakeven_pd=round(breakeven, 4), model_threshold=model.threshold,
                         threshold_review_needed=abs(breakeven - model.threshold) > 0.02)
