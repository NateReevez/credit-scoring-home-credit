"""Юнит-тесты очистки, признаков и отбора (src/data)."""
import numpy as np
import pandas as pd

from src.data import cleaning, features, selection


# ---------- очистка ----------
def test_split_is_stratified(raw_apps):
    df = cleaning.add_sample_split(raw_apps)
    shares = df["sample"].value_counts(normalize=True)
    assert abs(shares["test"] - 0.2) < 0.01
    rates = df.groupby("sample")["target"].mean()
    assert abs(rates["train"] - rates["test"]) < 0.01


def test_bad_rows_and_duplicates_removed(raw_apps):
    dup = pd.concat([raw_apps, raw_apps.iloc[[5]]])
    df = cleaning.drop_duplicates_and_bad_rows(dup)
    assert "XNA" not in df["code_gender"].values
    assert df["sk_id_curr"].is_unique


def test_redundant_and_sparse_columns_dropped(raw_apps):
    df, redundant, sparse = cleaning.drop_redundant_columns(raw_apps)
    assert {"apartments_mode", "apartments_medi"} <= set(redundant)
    assert "commonarea_avg" in sparse
    assert "apartments_avg" in df.columns


def test_days_employed_anomaly(raw_apps):
    df = cleaning.fix_anomalies(raw_apps)
    assert (df["days_employed"] != cleaning.DAYS_EMPLOYED_ANOMALY).all()
    assert df["days_employed_anom"].sum() == (raw_apps["days_employed"] == cleaning.DAYS_EMPLOYED_ANOMALY).sum()


def test_fill_missing_uses_train_median(raw_apps):
    df = cleaning.add_sample_split(raw_apps)
    train = df["sample"] == "train"
    expected = df.loc[train, "ext_source_3"].median()
    filled = cleaning.fill_missing(df, train)
    was_missing = df["ext_source_3"].isna()
    assert np.allclose(filled.loc[was_missing, "ext_source_3"], expected)
    assert (filled.loc[df["occupation_type"].isna(), "occupation_type"] == "Unknown").all()


def test_clip_outliers(raw_apps):
    df = cleaning.add_sample_split(raw_apps)
    clipped, report = cleaning.clip_outliers(df, df["sample"] == "train")
    assert clipped["amt_income_total"].max() < 117_000_000
    assert "amt_income_total" in report.index


def test_clean_application_end_to_end(raw_apps):
    df, report = cleaning.clean_application(raw_apps)
    assert report["rows_removed"] == 1                     # одна строка с полом XNA
    assert report["missing_left"] == 0
    assert set(df["sample"]) == {"train", "test"}
    assert {"ext_source_1_missing", "days_employed_anom"} <= set(df.columns)


# ---------- признаки ----------
def test_application_features(raw_apps):
    cleaned, _ = cleaning.clean_application(raw_apps)
    df = features.add_application_features(cleaned)
    assert df["age_years"].between(20, 70).all()
    assert (df["employed_years"] >= 0).all()
    assert np.allclose(df["credit_to_income"], df["amt_credit"] / df["amt_income_total"])
    assert "days_birth" not in df.columns                  # дни заменены годами


def test_safe_div_zero():
    res = features.safe_div(pd.Series([1.0, 2.0]), pd.Series([0.0, 2.0]))
    assert np.isnan(res.iloc[0]) and res.iloc[1] == 1.0


def test_normalize_text():
    assert features.normalize_text("Business Entity Type 3") == "business_entity_type_3"
    assert features.normalize_text("Secondary / secondary special") == "secondary_secondary_special"


def test_build_application_features(raw_apps):
    cleaned, _ = cleaning.clean_application(raw_apps)
    df, grouped = features.build_application_features(cleaned)
    assert set(df["is_revolving_loan"].unique()) <= {0, 1}
    assert "student" in grouped["name_income_type"]        # редкая категория -> other
    assert df.select_dtypes("number").isna().sum().sum() == 0


# ---------- отбор ----------
def test_information_value_ranks_features():
    rng = np.random.default_rng(1)
    x_good = pd.Series(rng.uniform(0, 1, 5000))
    y = pd.Series((rng.uniform(0, 1, 5000) < 0.3 * (1 - x_good)).astype(int))
    x_noise = pd.Series(rng.uniform(0, 1, 5000))
    assert selection.information_value(x_good, y) > 0.1
    assert selection.information_value(x_noise, y) < 0.02


def test_information_value_many_zeros():
    x = pd.Series([0] * 980 + list(range(1, 21)))
    y = pd.Series([0] * 900 + [1] * 80 + [1] * 20)
    assert selection.information_value(x, y) > 0


def test_select_features_and_enriched(raw_apps):
    cleaned, _ = cleaning.clean_application(raw_apps)
    df, _ = features.build_application_features(cleaned)
    ivs = selection.select_features(df)
    assert (ivs.loc[ivs["feature"] == "code_gender", "reason"] == "protected").all()
    assert ivs.loc[ivs["feature"] == "ext_source_2", "selected"].iloc[0]
    model, audit = selection.build_enriched(df, ivs)
    assert "code_gender" not in model.columns and "code_gender" in audit.columns
    assert len(model) == len(df)
