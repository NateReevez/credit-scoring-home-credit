"""Вычисляемые признаки и преобразование категорий (cleaned -> features)."""
import re

import numpy as np
import pandas as pd

from src.data.cleaning import categorical_columns

RARE_SHARE = 0.01  # категории реже 1% в train объединяем в 'other'

BINARY_MAP = {
    "flag_own_car": {"Y": 1, "N": 0},
    "flag_own_realty": {"Y": 1, "N": 0},
    "name_contract_type": {"Revolving loans": 1, "Cash loans": 0},
}
BINARY_RENAME = {"name_contract_type": "is_revolving_loan"}
DAYS_COLS = ["days_birth", "days_employed", "days_registration", "days_id_publish", "days_last_phone_change"]


def safe_div(a, b):
    return a / b.replace(0, np.nan)


def add_application_features(df):
    """Признаки, которыми обычно пользуется кредитный аналитик."""
    df = df.copy()
    # Даты в данных - это отрицательное число дней до подачи заявки. Переводим в годы
    df["age_years"] = -df["days_birth"] / 365.25
    df["employed_years"] = -df["days_employed"] / 365.25
    df["registration_years"] = -df["days_registration"] / 365.25
    df["id_publish_years"] = -df["days_id_publish"] / 365.25
    df["phone_change_years"] = -df["days_last_phone_change"] / 365.25
    df["employed_to_age"] = df["employed_years"] / df["age_years"]

    # Кредитная нагрузка
    df["credit_to_income"] = safe_div(df["amt_credit"], df["amt_income_total"])
    df["payment_to_income"] = safe_div(df["amt_annuity"], df["amt_income_total"])   # аналог ПДН
    df["credit_term"] = safe_div(df["amt_credit"], df["amt_annuity"])               # срок в платежах
    df["goods_to_credit"] = safe_div(df["amt_goods_price"], df["amt_credit"])
    df["income_per_person"] = safe_div(df["amt_income_total"], df["cnt_fam_members"])

    # Внешние скоринговые баллы
    ext = df[["ext_source_1", "ext_source_2", "ext_source_3"]]
    df["ext_source_mean"] = ext.mean(axis=1)
    df["ext_source_min"] = ext.min(axis=1)

    # Счетчики флагов
    doc_cols = [c for c in df.columns if c.startswith("flag_document_")]
    df["documents_cnt"] = df[doc_cols].sum(axis=1)
    contact_cols = ["flag_emp_phone", "flag_work_phone", "flag_cont_mobile", "flag_phone", "flag_email"]
    df["contacts_cnt"] = df[contact_cols].sum(axis=1)
    addr_cols = [c for c in df.columns if c.endswith(("_not_live_region", "_not_work_region",
                                                     "_not_live_city", "_not_work_city"))]
    df["address_mismatch_cnt"] = df[addr_cols].sum(axis=1)

    # Дефолты в социальном окружении
    df["social_def_30_share"] = df["def_30_cnt_social_circle"] / (df["obs_30_cnt_social_circle"] + 1)

    # Исходные "дни" заменены понятными "годами" - удаляем, чтобы не было дублей
    df = df.drop(columns=DAYS_COLS)
    return df.replace([np.inf, -np.inf], np.nan)


def encode_binary(df):
    df = df.copy()
    for col, mapping in BINARY_MAP.items():
        df[col] = df[col].map(mapping).astype(int)
    return df.rename(columns=BINARY_RENAME)


def normalize_text(value):
    """'Business Entity Type 3' -> 'business_entity_type_3'"""
    return re.sub(r"[^a-z0-9]+", "_", str(value).lower()).strip("_")


def group_rare_categories(df, train_mask, skip=("sample",)):
    """Нормализует текст категорий и объединяет редкие (<1% в train) в 'other'."""
    df = df.copy()
    grouped = {}
    for col in categorical_columns(df):
        if col in skip:
            continue
        df[col] = df[col].map(normalize_text)
        share = df.loc[train_mask, col].value_counts(normalize=True)
        rare = share[share < RARE_SHARE].index
        if len(rare) > 0:
            df.loc[df[col].isin(rare), col] = "other"
            grouped[col] = list(rare)
    return df, grouped


def build_application_features(cleaned):
    train = cleaned["sample"] == "train"
    df = add_application_features(cleaned)
    df = encode_binary(df)
    df, grouped = group_rare_categories(df, train)
    # После деления могли появиться пропуски (деление на 0) - заполняем медианой train
    num = df.select_dtypes("number").columns
    df[num] = df[num].fillna(df.loc[train, num].median())
    return df, grouped
