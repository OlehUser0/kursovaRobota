import kagglehub
import numpy as np
import pandas as pd
from pathlib import Path


path = kagglehub.dataset_download("asaniczka/data-science-job-postings-and-skills")
DATA = Path(path)

postings = pd.read_csv(DATA / "job_postings.csv")
skills = pd.read_csv(DATA / "job_skills.csv")

full = postings.merge(skills, on="job_link", how="left", validate="one_to_one")
full["skills_count"] = full["job_skills"].str.split(",").str.len()


rows_before, cols_before = full.shape
na_before = int(full.isna().sum().sum())
unique_titles_before = full["job_title"].nunique()


const_cols = ["last_status", "got_summary", "got_ner", "is_being_worked"]
df = full.drop(columns=const_cols).copy()


df["first_seen"] = pd.to_datetime(df["first_seen"])
df["last_processed_time"] = pd.to_datetime(df["last_processed_time"])
df["job_title_clean"] = df["job_title"].str.strip().str.lower()
df["company_clean"] = df["company"].str.strip()
df["job_location"] = df["job_location"].fillna("Unknown").str.strip()


df = df.sort_values("first_seen")
dups_removed = int(df.duplicated(subset=["job_title_clean", "company_clean", "job_location"]).sum())
df = df.drop_duplicates(subset=["job_title_clean", "company_clean", "job_location"], keep="first")

df["job_skills"] = df["job_skills"].fillna("")
df["skills_count"] = np.where(df["job_skills"] == "", 0, df["job_skills"].str.split(",").str.len())


non_it_pattern = (
    r"\bnurse\b|registered nurse|therapist|pharmacist|physician|dental|"
    r"truck driver|delivery driver|courier|warehouse worker|forklift|"
    r"cashier|retail|housekeeper|janitor|\bchef\b|\bcook\b|bartender"
)
non_it_mask = df["job_title_clean"].str.contains(non_it_pattern, regex=True)
non_it_removed = int(non_it_mask.sum())
df = df.loc[~non_it_mask].copy()

print("=" * 60)
print("ЕТАП 2.2: ЗВІТ ПРО ПОПЕРЕДНЄ ОПРАЦЮВАННЯ ТА ОЧИЩЕННЯ ДАНИХ")
print("=" * 60)
print(f"{'Показник':<40} | {'До':>7} | {'Після':>7}")
print("-" * 60)
print(f"{'Кількість записів (рядків)':<40} | {rows_before:>7,} | {df.shape[0]:>7,}")
print(f"{'Кількість ознак (колонок)':<40} | {cols_before:>7} | {df.shape[1]:>7}")
print(f"{'Загальна кількість пропусків':<40} | {na_before:>7} | {int(df.isna().sum().sum()):>7}")
print(f"{'Унікальних формулювань job_title':<40} | {unique_titles_before:>7,} | {df['job_title_clean'].nunique():>7,}")
print("-" * 60)
print(f"• Видалено константних колонок: {len(const_cols)} -> {const_cols}")
print(f"• Видалено прихованих дублікатів: {dups_removed}")
print(f"• Відфільтровано не-ІТ вакансій (шум): {non_it_removed}")
print(f"• Діапазон дат first_seen: {df['first_seen'].min().date()} — {df['first_seen'].max().date()}")
print("=" * 60)


df["first_seen_weekday"] = df["first_seen"].dt.day_name()


t = df["job_title_clean"]
cat_conditions = [
    t.str.contains(r"machine learning|\bml\b|mlops|\bmls\b|\bai\b|artificial intelligence|deep learning|nlp|computer vision"),
    t.str.contains(r"data scientist|data science|research scientist|statistician|quantitative"),
    t.str.contains(r"data engineer|etl|big data|data platform|analytics engineer|databricks|snowflake"),
    t.str.contains(r"data analyst|business intelligence|\bbi\b|business analyst|product analyst|reporting|insights"),
    t.str.contains(r"architect|data modeler|data modeling"),
    t.str.contains(r"database|\bdba\b|sql developer|data warehouse|\bdwh\b|cloud|devops|infrastructure|data ?center"),
    t.str.contains(r"software|backend|back-end|full stack|developer|programmer|python"),
    t.str.contains(r"governance|steward|quality|compliance|privacy|security|master data|data management"),
    t.str.contains(r"manager|director|head of|\bvp\b|vice president|chief|lead"),
    t.str.contains(r"consultant|specialist|advisor"),
    t.str.contains(r"data entry|data collector|clerk"),
]
cat_choices = [
    "ML / AI / MLOps Eng.", "Data Scientist", "Data Engineer", "Data / BI Analyst",
    "Data Architect & Modeler", "Database, Cloud & Infra", "Software Engineer",
    "Data Governance & MDM", "Management & Lead", "Data Consultant / Spec.", "Data Entry & Ops",
]
df["title_category"] = np.select(cat_conditions, cat_choices, default="Other")


sen_conditions = [
    t.str.contains(r"\b(?:vp|vice president|director|head of|chief)\b"),
    t.str.contains(r"\b(?:manager|mgr)\b"),
    t.str.contains(r"\b(?:principal|staff|distinguished)\b"),
    t.str.contains(r"\b(?:lead|team lead|tech lead)\b"),
    t.str.contains(r"\b(?:senior|sr\.?|iii)\b"),
    t.str.contains(r"\b(?:junior|jr\.?|intern|internship|entry|graduate|associate|i)\b"),
]
sen_choices = ["Executive / Director", "Manager", "Principal / Staff", "Lead", "Senior", "Junior / Entry"]
df["title_seniority"] = np.select(sen_conditions, sen_choices, default="Middle / Unspecified")


skills_long = (
    df.loc[df["job_skills"] != "", ["job_link", "job_skills"]]
    .assign(skill=lambda x: x["job_skills"].str.split(","))
    .explode("skill")
)
skills_long["skill"] = skills_long["skill"].str.strip().str.lower()
skills_long = skills_long[skills_long["skill"] != ""].drop(columns=["job_skills"])

skills_enriched = skills_long.merge(
    df[["job_link", "search_country", "title_category", "title_seniority"]],
    on="job_link", how="inner", validate="many_to_one"
)

print("\n" + "=" * 62)
print("ЕТАП 2.3: ІНЖЕНЕРІЯ ОЗНАК ТА РЕЗУЛЬТАТИ ДРУГОГО MERGE")
print("=" * 62)

cat_summary = pd.DataFrame({
    "Кількість": df["title_category"].value_counts(),
    "Частка, %": (df["title_category"].value_counts(normalize=True) * 100).round(2)
})
print("\n[1] Розподіл вакансій за категоріями посад (title_category):")
print(cat_summary.to_string())

sen_summary = pd.DataFrame({
    "Кількість": df["title_seniority"].value_counts(),
    "Частка, %": (df["title_seniority"].value_counts(normalize=True) * 100).round(2)
})
print("\n[2] Розподіл вакансій за грейдами (title_seniority):")
print(sen_summary.to_string())

print("\n[3] Підсумки розгортання навичок та 2-го об'єднання (many_to_one):")
print(f"• Розмір збагаченої таблиці skills_enriched: {skills_enriched.shape[0]:,} рядків × {skills_enriched.shape[1]} колонок")
print(f"• Кількість унікальних навичок у базі: {skills_enriched['skill'].nunique():,}")
print(f"• Медіана / Середнє навичок на вакансію: {df['skills_count'].median():.0f} / {df['skills_count'].mean():.1f}")
print("=" * 62)

df.to_csv("jobs_clean.csv", index=False)
skills_enriched.to_csv("skills_enriched.csv", index=False)
print("\n[OK] Файли jobs_clean.csv та skills_enriched.csv успішно збережено!")
