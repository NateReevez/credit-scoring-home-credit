"""Общие фикстуры: синтетические заявки (без настоящих данных Kaggle) и загруженная модель."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import MODELS_DIR  # noqa: E402


def make_raw_applications(n=2000, seed=0):
    """Синтетические заявки со всеми столбцами, которые нужны очистке и признакам."""
    rng = np.random.default_rng(seed)
    ext2 = rng.uniform(0, 0.8, n)
    target = (rng.uniform(0, 1, n) < 0.25 - 0.25 * ext2).astype(int)    # чем выше ext_source_2, тем ниже риск
    df = pd.DataFrame({
        "sk_id_curr": np.arange(100000, 100000 + n),
        "target": target,
        "name_contract_type": rng.choice(["Cash loans", "Revolving loans"], n, p=[0.9, 0.1]),
        "code_gender": rng.choice(["F", "M"], n),
        "flag_own_car": rng.choice(["Y", "N"], n),
        "flag_own_realty": rng.choice(["Y", "N"], n),
        "cnt_children": rng.integers(0, 4, n),
        "amt_income_total": rng.uniform(50_000, 400_000, n),
        "amt_credit": rng.uniform(100_000, 1_500_000, n),
        "amt_annuity": rng.uniform(10_000, 60_000, n),
        "amt_goods_price": rng.uniform(90_000, 1_400_000, n),
        "name_income_type": rng.choice(["Working", "Pensioner", "State servant", "Student"], n, p=[0.6, 0.3, 0.095, 0.005]),
        "name_family_status": rng.choice(["Married", "Single / not married"], n),
        "occupation_type": rng.choice(["Laborers", "Managers", None], n),
        "days_birth": -rng.integers(21 * 365, 68 * 365, n),
        "days_employed": np.where(rng.uniform(0, 1, n) < 0.15, 365243, -rng.integers(0, 15000, n)),
        "days_registration": -rng.uniform(0, 15000, n),
        "days_id_publish": -rng.integers(0, 6000, n),
        "days_last_phone_change": -rng.uniform(0, 3500, n),
        "cnt_fam_members": rng.integers(1, 5, n).astype(float),
        "ext_source_1": np.where(rng.uniform(0, 1, n) < 0.5, np.nan, rng.uniform(0, 1, n)),
        "ext_source_2": ext2,
        "ext_source_3": np.where(rng.uniform(0, 1, n) < 0.2, np.nan, rng.uniform(0, 1, n)),
        "totalarea_mode": np.where(rng.uniform(0, 1, n) < 0.5, np.nan, rng.uniform(0, 0.5, n)),
        "apartments_avg": rng.uniform(0, 0.3, n),
        "apartments_mode": rng.uniform(0, 0.3, n),
        "apartments_medi": rng.uniform(0, 0.3, n),
        "commonarea_avg": np.where(rng.uniform(0, 1, n) < 0.7, np.nan, rng.uniform(0, 0.1, n)),
        "amt_req_credit_bureau_year": np.where(rng.uniform(0, 1, n) < 0.13, np.nan, rng.integers(0, 5, n)),
        "obs_30_cnt_social_circle": rng.integers(0, 10, n).astype(float),
        "def_30_cnt_social_circle": rng.integers(0, 2, n).astype(float),
        "flag_emp_phone": rng.integers(0, 2, n),
        "flag_work_phone": rng.integers(0, 2, n),
        "flag_cont_mobile": np.ones(n, dtype=int),
        "flag_phone": rng.integers(0, 2, n),
        "flag_email": rng.integers(0, 2, n),
        "region_rating_client": rng.integers(1, 4, n),
        "reg_city_not_live_city": rng.integers(0, 2, n),
        "reg_city_not_work_city": rng.integers(0, 2, n),
        "flag_document_3": rng.integers(0, 2, n),
        "flag_document_6": rng.integers(0, 2, n),
    })
    df.loc[0, "code_gender"] = "XNA"
    df.loc[1, "amt_income_total"] = 117_000_000      # выброс
    return df


@pytest.fixture
def raw_apps():
    return make_raw_applications()


@pytest.fixture(scope="session")
def scoring_model():
    if not (MODELS_DIR / "final_model.joblib").exists():
        pytest.skip("Нет сохраненной финальной модели (запустите ноутбук 04)")
    from src.models.predict import load_model
    return load_model(check=True)
