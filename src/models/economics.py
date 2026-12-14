"""Экономика кредитного решения: прибыль портфеля в зависимости от порога отсечения.

Допущения (согласованы для проекта, см. отчет):
- ставка 18% годовых, маржа после фондирования и операционных расходов 2.5% годовых, срок 24 мес.;
- target = 1 трактуем как выход клиента в просрочку 30+ (бакет 31-60);
- roll rates: 31-60 -> 61-90: 60%, 61-90 -> 90+: 80% => до дефолта 90+ доходит 48% "плохих";
- EAD = 85% суммы кредита, LGD = 65% (взыскание и цессия учтены в LGD);
- затраты на взыскание, % от EAD: 1-30 дней 0.5%, 31-60 дней 1.5%, 61-90 дней 3%;
- "вылечившиеся" плохие клиенты приносят обычную маржу.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class LoanEconomics:
    margin_per_year: float = 0.025
    term_years: float = 2.0
    ead_share: float = 0.85
    lgd: float = 0.65
    roll_31_60_to_61_90: float = 0.60
    roll_61_90_to_90plus: float = 0.80
    cost_1_30: float = 0.005
    cost_31_60: float = 0.015
    cost_61_90: float = 0.03

    @property
    def p_default_given_bad(self):
        return self.roll_31_60_to_61_90 * self.roll_61_90_to_90plus

    def profit_good(self, amount):
        """Доход от выданного кредита, который платится вовремя."""
        return self.margin_per_year * self.term_years * amount

    def profit_bad(self, amount):
        """Результат по кредиту, вышедшему в просрочку 30+ (отрицательный)."""
        ead = self.ead_share * amount
        p_61 = self.roll_31_60_to_61_90
        p_def = self.p_default_given_bad
        income = (1 - p_def) * self.profit_good(amount)
        collection = (self.cost_1_30 + self.cost_31_60) * ead + p_61 * self.cost_61_90 * ead
        loss = p_def * self.lgd * ead
        return income - collection - loss

    def breakeven_pd(self):
        """PD, при которой ожидаемая прибыль кредита = 0 (на единицу суммы)."""
        g, b = self.profit_good(1.0), -self.profit_bad(1.0)
        return g / (g + b)


def margin_for_key_rate(key_rate_pct, loan_rate=0.18, opex=0.015):
    """Маржа после фондирования и расходов при данной ключевой ставке (фондирование ≈ ключевая ставка).
    При ставке 14% -> 18% - 14% - 1.5% = 2.5% годовых."""
    return loan_rate - key_rate_pct / 100 - opex


def breakeven_pd_for_key_rate(key_rate_pct, loan_rate=0.18, opex=0.015):
    """Точка безубыточности PD при текущей ключевой ставке. Маржа <= 0 -> кредитовать невыгодно (0)."""
    margin = margin_for_key_rate(key_rate_pct, loan_rate, opex)
    if margin <= 0:
        return 0.0
    return LoanEconomics(margin_per_year=margin).breakeven_pd()


def profit_curve(y, pd_pred, amount, econ=None, thresholds=None):
    """Фактическая прибыль портфеля при одобрении клиентов с PD < порога."""
    econ = econ or LoanEconomics()
    y, pd_pred, amount = np.asarray(y), np.asarray(pd_pred), np.asarray(amount, dtype=float)
    thresholds = np.arange(0.02, 0.41, 0.005) if thresholds is None else thresholds
    per_loan = np.where(y == 1, econ.profit_bad(amount), econ.profit_good(amount))
    rows = []
    for t in thresholds:
        approved = pd_pred < t
        rows.append({
            "threshold": t,
            "approval_rate": approved.mean(),
            "bad_rate_approved": y[approved].mean() if approved.any() else np.nan,
            "profit": per_loan[approved].sum(),
        })
    return pd.DataFrame(rows)


def approve_all_profit(y, amount, econ=None):
    econ = econ or LoanEconomics()
    y, amount = np.asarray(y), np.asarray(amount, dtype=float)
    return np.where(y == 1, econ.profit_bad(amount), econ.profit_good(amount)).sum()
