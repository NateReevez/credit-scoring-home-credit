"""REST API скоринга: по признакам клиента возвращает PD, балл, решение и причины.

Запуск локально:  uvicorn api.main:app --reload
Документация:     http://localhost:8000/docs
"""
import time
from contextlib import asynccontextmanager

import pandas as pd
from fastapi import FastAPI, HTTPException

from api.schemas import BatchRequest, BatchResponse, ClientFeatures, HealthResponse, ScoreResponse
from src.models.predict import load_model

state = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    state["model"] = load_model(check=True)   # модель загружается один раз и проверяется на эталонных клиентах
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
