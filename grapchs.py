import subprocess
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

JOBS_FILE = Path("jobs_clean.csv")
SKILLS_FILE = Path("skills_enriched.csv")
PREP_SCRIPT = Path("code.py")

if not JOBS_FILE.exists() or not SKILLS_FILE.exists():
    print("[УВАГА] Підготовлені CSV-файли не знайдено. Пробую спершу запустити code.py...")

    if not PREP_SCRIPT.exists():
        print(
            "[ПОМИЛКА] Файл 'code.py' не знайдено у поточній папці.\n"
            "Схоже, ви ще не створили або не запустили спершу code.py для підготовки даних."
        )
        sys.exit(1)

    try:
        subprocess.run([sys.executable, str(PREP_SCRIPT)], check=True)
    except subprocess.CalledProcessError:
        print(
            "\n[ПОМИЛКА] Не вдалося виконати 'code.py'.\n"
            "Перевірте, чи немає помилок у code.py, та запустіть його вручну перед grapchs.py."
        )
        sys.exit(1)

    if not JOBS_FILE.exists() or not SKILLS_FILE.exists():
        print(
            "[ПОМИЛКА] Скрипт 'code.py' відпрацював, але файли jobs_clean.csv / skills_enriched.csv не створено."
        )
        sys.exit(1)

df = pd.read_csv(JOBS_FILE, parse_dates=["first_seen"])
skills_enriched = pd.read_csv(SKILLS_FILE)

sns.set_theme(style="whitegrid", palette="viridis")
plt.rcParams["figure.dpi"] = 120

total_jobs_with_skills = df.loc[df["skills_count"] > 0, "job_link"].nunique()
top15_skills = skills_enriched["skill"].value_counts().head(15)
top15_names = top15_skills.index.tolist()

skill_matrix = (
    skills_enriched[skills_enriched["skill"].isin(top15_names)]
    .assign(val=1)
    .pivot_table(index="job_link", columns="skill", values="val", fill_value=0)
)
corr_matrix = skill_matrix.corr()

fig, ax = plt.subplots(figsize=(8, 4.5))
country_counts = df["search_country"].value_counts()
bars = ax.bar(
    country_counts.index,
    country_counts.values,
    color=sns.color_palette("Blues_r", len(country_counts)),
)
ax.set_title("Розподіл IT/Data вакансій за країнами", fontsize=13, fontweight="bold")
ax.set_ylabel("Кількість вакансій")
for bar in bars:
    h = bar.get_height()
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        h + 120,
        f"{h:,}\n({h/len(df)*100:.1f}%)",
        ha="center",
        fontsize=9,
    )
ax.set_ylim(0, country_counts.max() * 1.15)
plt.tight_layout()
plt.savefig("fig1_countries.png", dpi=300)
plt.close()

fig, ax = plt.subplots(figsize=(9, 5.5))
top15_pct = (top15_skills / total_jobs_with_skills * 100).sort_values()
bars = ax.barh(top15_pct.index, top15_pct.values, color="#2b5c8f")
ax.set_title("Топ-15 найбільш затребуваних навичок у вакансіях (%)", fontsize=13, fontweight="bold")
ax.set_xlabel("Частка вакансій, де вказана навичка (%)")
for bar in bars:
    w = bar.get_width()
    ax.text(w + 0.5, bar.get_y() + bar.get_height() / 2, f"{w:.1f}%", va="center", fontsize=9)
ax.set_xlim(0, top15_pct.max() * 1.15)
plt.tight_layout()
plt.savefig("fig2_top15_skills.png", dpi=300)
plt.close()

fig, ax = plt.subplots(figsize=(8.5, 4.5))
sns.histplot(df["skills_count"], bins=40, kde=True, color="#3b7a57", ax=ax)
med_val = df["skills_count"].median()
mean_val = df["skills_count"].mean()
ax.axvline(med_val, color="red", linestyle="--", linewidth=1.5, label=f"Медіана: {med_val:.0f}")
ax.axvline(mean_val, color="orange", linestyle=":", linewidth=1.5, label=f"Середнє: {mean_val:.1f}")
ax.set_title("Розподіл кількості вимог (skills_count) на одну вакансію", fontsize=13, fontweight="bold")
ax.set_xlabel("Кількість навичок у вакансії")
ax.set_ylabel("Кількість вакансій")
ax.legend()
plt.tight_layout()
plt.savefig("fig3_skills_hist.png", dpi=300)
plt.close()

fig, ax = plt.subplots(figsize=(10, 5.5))
order_cats = df.groupby("title_category")["skills_count"].median().sort_values(ascending=False).index
sns.boxplot(
    data=df,
    x="skills_count",
    y="title_category",
    order=order_cats,
    hue="title_category",
    showfliers=False,
    palette="Set2",
    legend=False,
    ax=ax,
)
ax.set_title("Розподіл кількості навичок за категоріями посад (без викидів)", fontsize=13, fontweight="bold")
ax.set_xlabel("Кількість навичок (медіана та міжквартильний розмах)")
ax.set_ylabel("")
plt.tight_layout()
plt.savefig("fig4_skills_boxplot.png", dpi=300)
plt.close()

fig, ax = plt.subplots(figsize=(11, 9))
sns.heatmap(
    corr_matrix,
    annot=True,
    fmt=".2f",
    annot_kws={"size": 8},
    cmap="coolwarm",
    center=0,
    vmin=-0.3,
    vmax=0.6,
    linewidths=0.5,
    ax=ax,
)
ax.set_title("Матриця сумісності топ-15 навичок (коефіцієнт кореляції)", fontsize=13, fontweight="bold")
plt.xticks(rotation=45, ha="right")
plt.savefig("fig5_skills_heatmap.png", dpi=300, bbox_inches="tight")
plt.close()

fig, ax = plt.subplots(figsize=(8, 4))
daily_counts = df.groupby(df["first_seen"].dt.strftime("%Y-%m-%d (%a)")).size()
bars = ax.bar(daily_counts.index, daily_counts.values, color="#5c6bc0")
ax.set_title("Кількість зафіксованих вакансій за датами (12–17 січня 2024)", fontsize=12, fontweight="bold")
ax.set_ylabel("Кількість вакансій")
plt.xticks(rotation=25, ha="right")
for bar in bars:
    h = bar.get_height()
    ax.text(bar.get_x() + bar.get_width() / 2, h + 60, f"{h:,}", ha="center", fontsize=9)
ax.set_ylim(0, daily_counts.max() * 1.15)
plt.tight_layout()
plt.savefig("fig6_daily_counts.png", dpi=300)
plt.close()

print("[OK] Усі 6 графіків (fig1_countries.png ... fig6_daily_counts.png) успішно збережено!")
