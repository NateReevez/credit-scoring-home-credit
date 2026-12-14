"""Схемы запросов и ответов API (валидация входных данных через Pydantic)."""
import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

Prob = Field(ge=0, le=1)
Flag = Field(ge=0, le=1)

CATEGORICAL = ["occupation_type", "organization_type", "name_income_type", "name_education_type",
               "wallsmaterial_mode", "emergencystate_mode", "housetype_mode"]


class ClientFeatures(BaseModel):
    """Признаки клиента: анкета + агрегаты кредитной истории (как в features.client_features)."""
    model_config = ConfigDict(json_schema_extra={"example": {
        "ext_source_mean": 0.52, "ext_source_1": 0.51, "ext_source_2": 0.57, "ext_source_3": 0.54,
        "credit_term": 20.0, "employed_years": 3.3, "amt_goods_price": 450000, "amt_annuity": 24900,
        "age_years": 43.0, "goods_to_credit": 0.89, "occupation_type": "laborers",
        "organization_type": "business_entity_type_3", "name_income_type": "working",
        "name_education_type": "secondary_secondary_special", "region_rating_client_w_city": 2,
        "region_population_relative": 0.019, "reg_city_not_work_city": 0, "reg_city_not_live_city": 0,
        "days_employed_anom": 0, "phone_change_years": 2.1, "id_publish_years": 8.9, "registration_years": 12.3,
        "flag_document_3": 1, "documents_cnt": 1, "totalarea_mode": 0.07, "floorsmax_avg": 0.17,
        "years_beginexpluatation_avg": 0.98, "basementarea_avg": 0.08, "housing_info_missing": 0,
        "wallsmaterial_mode": "panel", "emergencystate_mode": "no", "housetype_mode": "block_of_flats",
        "bureau_closed_share": 0.53, "bureau_days_since_last": 300, "bureau_days_since_first": 1826,
        "bureau_debt_to_credit": 0.28, "bureau_new_loans_1y": 0, "bureau_active_cnt": 1}})

    # внешние скоринговые баллы
    ext_source_mean: float = Prob
    ext_source_1: float = Prob
    ext_source_2: float = Prob
    ext_source_3: float = Prob
    # кредит
    credit_term: float = Field(gt=0, le=120, description="Срок в платежах = сумма / аннуитет")
    amt_goods_price: float = Field(gt=0)
    amt_annuity: float = Field(gt=0)
    goods_to_credit: float = Field(gt=0, le=10)
    # клиент
    age_years: float = Field(ge=18, le=100)
    employed_years: float = Field(ge=0, le=60)
    occupation_type: str
    organization_type: str
    name_income_type: str
    name_education_type: str
    days_employed_anom: int = Field(ge=0, le=1, description="1 - нет стажа (пенсионер/безработный)")
    phone_change_years: float = Field(ge=0)
    id_publish_years: float = Field(ge=0)
    registration_years: float = Field(ge=0)
    flag_document_3: int = Flag
    documents_cnt: int = Field(ge=0, le=20)
    # регион и адрес
    region_rating_client_w_city: int = Field(ge=1, le=3)
    region_population_relative: float = Field(gt=0, le=1)
    reg_city_not_work_city: int = Flag
    reg_city_not_live_city: int = Flag
    # жилье
    totalarea_mode: float = Prob
    floorsmax_avg: float = Prob
    years_beginexpluatation_avg: float = Prob
    basementarea_avg: float = Prob
    housing_info_missing: int = Flag
    wallsmaterial_mode: str
    emergencystate_mode: str
    housetype_mode: str
    # кредитная история (бюро)
    bureau_closed_share: float = Prob
    bureau_days_since_last: float = Field(ge=0)
    bureau_days_since_first: float = Field(ge=0)
    bureau_debt_to_credit: float = Field(ge=0)
    bureau_new_loans_1y: int = Field(ge=0)
    bureau_active_cnt: int = Field(ge=0)

    @field_validator(*CATEGORICAL)
    @classmethod
    def normalize(cls, v):
        """'Business Entity Type 3' -> 'business_entity_type_3' (как при обучении)."""
        return re.sub(r"[^a-z0-9]+", "_", v.lower()).strip("_")


class ScoreResponse(BaseModel):
    pd: float = Field(description="Вероятность дефолта")
    score: int = Field(description="Балл: 600 = шансы 50:1, +20 баллов = шансы x2")
    decision: Literal["approve", "reject"]
    reason_codes: list[str] = Field(description="Признаки, сильнее всего повысившие риск")
    model_version: str
    latency_ms: float


class BatchRequest(BaseModel):
    clients: list[ClientFeatures] = Field(min_length=1, max_length=1000)


class BatchResponse(BaseModel):
    results: list[ScoreResponse]


class HealthResponse(BaseModel):
    status: str
    model_version: str
    threshold: float


class MacroResponse(BaseModel):
    key_rate: float = Field(description="Ключевая ставка ЦБ, % (веб-скрапинг cbr.ru)")
    rate_date: str
    margin: float = Field(description="Маржа после фондирования и расходов при этой ставке, доля в год")
    breakeven_pd: float = Field(description="Точка безубыточности PD при этой ставке")
    model_threshold: float = Field(description="Порог одобрения модели")
    threshold_review_needed: bool = Field(description="Порог модели расходится с безубыточностью больше чем на 0.02")
