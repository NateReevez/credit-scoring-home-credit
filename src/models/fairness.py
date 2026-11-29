"""Аудит справедливости (fairness) решений модели по группам клиентов.

- approval_rate        - доля одобренных в группе;
- disparate_impact     - approval_rate группы / approval_rate самой одобряемой группы
                         (правило 4/5: значение < 0.8 - сигнал о возможной дискриминации);
- good_approval_rate   - доля одобренных среди тех, кто реально платит (equal opportunity):
                         насколько одинаково модель «видит» надежных клиентов в разных группах;
- auc                  - качество ранжирования внутри группы.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

AGE_BINS = [0, 25, 40, 60, 200]
AGE_LABELS = ["<25", "25-39", "40-59", "60+"]


def age_group(age_years):
    return pd.cut(age_years, bins=AGE_BINS, labels=AGE_LABELS, right=False).astype(str)


def group_report(groups, y, pd_pred, threshold):
    df = pd.DataFrame({"group": np.asarray(groups), "y": np.asarray(y), "pd": np.asarray(pd_pred)})
    df["approved"] = df["pd"] < threshold
    rows = []
    for g, part in df.groupby("group"):
        good = part[part["y"] == 0]
        rows.append({
            "group": g,
            "clients": len(part),
            "default_rate": part["y"].mean(),
            "approval_rate": part["approved"].mean(),
            "good_approval_rate": good["approved"].mean(),
            "bad_rate_approved": part.loc[part["approved"], "y"].mean(),
            "auc": roc_auc_score(part["y"], part["pd"]) if part["y"].nunique() > 1 else np.nan,
        })
    rep = pd.DataFrame(rows).set_index("group")
    rep["disparate_impact"] = rep["approval_rate"] / rep["approval_rate"].max()
    rep["passes_4_5_rule"] = rep["disparate_impact"] >= 0.8
    return rep
