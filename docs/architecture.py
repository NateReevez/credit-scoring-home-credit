"""Схема архитектуры системы (docs/architecture.png). Запуск: python docs/architecture.py"""
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

BLUE, GREEN, ORANGE, PURPLE, RED, GRAY = "#4C72B0", "#55A868", "#DD8452", "#8172B3", "#C44E52", "#777777"
FILL = {BLUE: "#EEF3FA", GREEN: "#EEF7EE", ORANGE: "#FBF3EA", PURPLE: "#F4EEF8", RED: "#FBEDED", GRAY: "#F3F3F3"}

fig, ax = plt.subplots(figsize=(16.2, 9.6))
ax.set_xlim(0, 16.2)
ax.set_ylim(0, 9.6)
ax.axis("off")
plt.rcParams["font.family"] = "DejaVu Sans"


def cluster(x0, y0, x1, y1, title, color):
    ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle="round,pad=0.02,rounding_size=0.15",
                                fc=FILL[color], ec=color, lw=1.5))
    ax.text((x0 + x1) / 2, y1 - 0.25, title, ha="center", va="center", fontsize=10.5, weight="bold", color=color)


def box(cx, cy, w, h, text, color, dashed=False, size=9):
    ax.add_patch(FancyBboxPatch((cx - w / 2, cy - h / 2), w, h, boxstyle="round,pad=0.02,rounding_size=0.1",
                                fc="white", ec=color, lw=1.6, ls="--" if dashed else "-"))
    lines = text.split("\n")
    lh = size * 1.3 / 72                       # высота строки в единицах графика (1 единица = 1 дюйм)
    title_y = cy + (len(lines) - 1) * lh / 2
    ax.text(cx, title_y, lines[0], ha="center", va="center", fontsize=size + 0.5, weight="bold")
    if len(lines) > 1:
        ax.text(cx, title_y - lh * 0.6, "\n".join(lines[1:]), ha="center", va="top", fontsize=size,
                color="#333333", linespacing=1.3)


def arrow(points, dashed=False, color="#555555", both=False, label=None, label_xy=None, label_rot=0):
    xs, ys = zip(*points)
    ls = (0, (4, 3)) if dashed else "-"
    ax.plot(xs[:-1], ys[:-1], color=color, lw=1.4, ls=ls, solid_capstyle="butt")
    ax.annotate("", xy=points[-1], xytext=points[-2],
                arrowprops=dict(arrowstyle="-|>", color=color, lw=1.4, ls=ls, mutation_scale=14))
    if both:
        ax.annotate("", xy=points[0], xytext=points[1],
                    arrowprops=dict(arrowstyle="-|>", color=color, lw=1.4, mutation_scale=14))
    if label:
        ax.text(*label_xy, label, fontsize=8.5, color=color, ha="center", va="center", rotation=label_rot,
                bbox=dict(fc="white", ec="none", pad=0.5))


ax.text(8.1, 9.35, "Архитектура системы кредитного скоринга «Банка X»", ha="center", fontsize=15, weight="bold")

# 1. Источники
cluster(0.15, 2.6, 2.75, 8.6, "1. Источники данных", BLUE)
box(1.45, 7.4, 2.4, 1.1, "Кредитный конвейер\nпоток заявок,\nполучение решений", BLUE, dashed=True, size=8.5)
box(1.45, 5.6, 2.4, 1.1, "Kaggle: Home Credit\napplication_train.csv\nbureau.csv", BLUE, size=8.5)
box(1.45, 3.7, 2.4, 0.9, "Бюро кредитных\nисторий (БКИ)", BLUE, dashed=True, size=8.5)

# 2. ETL
cluster(3.05, 2.6, 5.25, 8.6, "2. ETL", GRAY)
box(4.15, 5.6, 2.0, 3.6, "ETL-пайплайн\nPython + SQL\nsrc/etl_pipeline.py\n\n1. загрузка (COPY)\n2. очистка\n3. признаки\n4. отбор:\nIV, корреляции", GRAY, size=8.5)

# 3. Хранилище
cluster(5.6, 2.6, 8.4, 8.6, "3. PostgreSQL 16", GREEN)
for y, text in [(7.6, "raw\nисходные данные"), (6.55, "cleaned\nочистка, train/test"),
                (5.5, "features\nпризнаки + агрегаты бюро"), (4.45, "enriched\nотбор, аудит-атрибуты")]:
    box(7.0, y, 2.4, 0.8, text, GREEN, size=8.5)
for y0, y1 in [(7.2, 6.95), (6.15, 5.9), (5.1, 4.85)]:
    arrow([(7.0, y0), (7.0, y1)], color=GREEN)
ax.text(7.0, 3.35, "sql/schema.sql · layers.sql\nfeatures.sql · queries.sql", ha="center", va="center",
        fontsize=8, color=GREEN, style="italic")

# 4. ML
cluster(8.8, 2.6, 11.6, 8.6, "4. Машинное обучение", ORANGE)
box(10.2, 7.45, 2.5, 1.25, "Обучение\nскор-карта (baseline), RF,\nLightGBM, MLP\nподбор параметров (CV)", ORANGE, size=8.5)
box(10.2, 5.6, 2.5, 1.25, "Оценка\nAUC/Gini/KS, калибровка,\nSHAP, fairness (4/5),\nэкономика порога", ORANGE, size=8.5)
box(10.2, 3.75, 2.5, 1.25, "Реестр моделей\nfinal_model.joblib\nmodel_metadata.json\nreference_sample.csv", ORANGE, size=8.5)
arrow([(10.2, 6.82), (10.2, 6.23)], color=ORANGE)
arrow([(10.2, 4.97), (10.2, 4.38)], color=ORANGE)

# 5. Сервинг
cluster(12.0, 2.6, 15.8, 8.6, "5. Сервинг (Docker)", PURPLE)
box(13.9, 6.95, 3.2, 2.0, "REST API · FastAPI\nPOST /score, /score/batch\nGET /health\nвалидация Pydantic\nPD · балл · решение · причины", PURPLE)
box(13.9, 4.0, 3.0, 1.15, "Логи решений и исходы\nPostgreSQL: decisions / outcomes\n(для A/B и мониторинга)", GREEN, dashed=True, size=8.5)

# 6. Мониторинг
cluster(8.8, 0.15, 15.8, 2.1, "6. Мониторинг", RED)
box(10.2, 1.0, 2.5, 1.2, "Модельный\nPSI (дрейф), fairness,\nAUC на созревших кредитах", RED, dashed=True, size=8)
box(12.6, 1.0, 2.1, 1.2, "A/B-тест\nchampion vs challenger\nтень → 80/20", RED, dashed=True, size=8)
box(14.75, 1.0, 1.9, 1.2, "Технический\nhealthcheck,\nвремя ответа, self-check", RED, size=8)

# потоки
arrow([(1.4, 7.9), (1.4, 8.95), (13.4, 8.95), (13.4, 7.95)], dashed=True, color=PURPLE, both=True,
      label="заявка (JSON)  ⇄  решение", label_xy=(7.0, 8.95))
arrow([(2.65, 5.6), (3.15, 5.6)])
arrow([(2.65, 3.7), (3.15, 4.2)], dashed=True)
arrow([(5.15, 6.9), (5.8, 7.5)])
arrow([(8.2, 4.45), (8.95, 7.2)], label="train / test", label_xy=(8.42, 5.9), label_rot=74)
arrow([(11.45, 3.75), (12.3, 6.3)], label="загрузка +\nself-check", label_xy=(11.85, 4.6))
arrow([(13.9, 5.95), (13.9, 4.58)], dashed=True, color=PURPLE)
arrow([(15.5, 6.4), (15.62, 6.4), (15.62, 1.6)], color=PURPLE)
arrow([(12.9, 3.42), (10.6, 1.6)], dashed=True, color=RED)
arrow([(13.6, 3.42), (12.75, 1.6)], dashed=True, color=RED)
arrow([(9.3, 1.6), (9.3, 2.3), (8.62, 2.3), (8.62, 7.6), (8.95, 7.6)], dashed=True, color=RED,
      label="триггер\nпереобучения", label_xy=(8.25, 1.95))

# легенда
ax.add_patch(FancyBboxPatch((0.4, 1.15), 0.7, 0.4, boxstyle="round,pad=0.02", fc="white", ec="#333333", lw=1.4))
ax.text(1.25, 1.35, "реализовано в проекте", va="center", fontsize=9.5)
ax.add_patch(FancyBboxPatch((0.4, 0.5), 0.7, 0.4, boxstyle="round,pad=0.02", fc="white", ec="#333333", lw=1.4, ls="--"))
ax.text(1.25, 0.7, "целевая архитектура (промышленная эксплуатация)", va="center", fontsize=9.5)

out = Path(__file__).resolve().parent / "architecture.png"
plt.savefig(out, dpi=170, bbox_inches="tight", facecolor="white")
print("saved", out)
