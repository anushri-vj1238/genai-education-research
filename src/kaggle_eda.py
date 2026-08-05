"""
kaggle_eda.py

Pipeline 1 of 3 — Kaggle "AI Impact on Student Performance" dataset.

Cleans the raw Kaggle survey export, computes descriptive statistics,
Pearson correlations between AI usage/dependency and academic outcomes,
an AI-user vs. non-AI-user comparison, and generates the full set of
exploratory figures used in the study.

Source dataset (auto-downloaded, not stored in this repo):
    Kaggle: ankushnarwade/ai-impact-on-student-performance

Run from the repository root:
    python src/kaggle_eda.py

Outputs:
    data/processed/kaggle_eda/*.csv
    figures/kaggle_eda/*.png
"""

import os
from pathlib import Path

import kagglehub
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from scipy.stats import pearsonr, ttest_ind

# --------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------

REPO_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = REPO_ROOT / "data" / "processed" / "kaggle_eda"
FIGURES_DIR = REPO_ROOT / "figures" / "kaggle_eda"

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid")


# --------------------------------------------------------------------------
# 1. Load data
# --------------------------------------------------------------------------

def load_dataset() -> pd.DataFrame:
    dataset_path = kagglehub.dataset_download(
        "ankushnarwade/ai-impact-on-student-performance"
    )
    csv_files = [f for f in os.listdir(dataset_path) if f.lower().endswith(".csv")]
    if not csv_files:
        raise FileNotFoundError("No CSV file found in the downloaded Kaggle dataset.")
    return pd.read_csv(os.path.join(dataset_path, csv_files[0]))


# --------------------------------------------------------------------------
# 2. Clean and engineer features
# --------------------------------------------------------------------------

NUMERIC_COLUMNS = [
    "student_id", "age", "study_hours_per_day", "uses_ai",
    "ai_usage_time_minutes", "ai_dependency_score",
    "ai_generated_content_percentage", "ai_prompts_per_week",
    "ai_ethics_score", "last_exam_score", "assignment_scores_avg",
    "attendance_percentage", "concept_understanding_score",
    "study_consistency_index", "improvement_rate", "sleep_hours",
    "social_media_hours", "tutoring_hours", "class_participation_score",
    "final_score", "passed",
]

VALID_RANGES = {
    "age": (14, 24), "study_hours_per_day": (0, 24), "uses_ai": (0, 1),
    "ai_usage_time_minutes": (0, 1440), "ai_dependency_score": (1, 10),
    "ai_generated_content_percentage": (0, 100), "ai_prompts_per_week": (0, 1000),
    "ai_ethics_score": (1, 10), "last_exam_score": (0, 100),
    "assignment_scores_avg": (0, 100), "attendance_percentage": (0, 100),
    "concept_understanding_score": (1, 10), "study_consistency_index": (1, 10),
    "sleep_hours": (0, 24), "social_media_hours": (0, 24), "tutoring_hours": (0, 24),
    "class_participation_score": (1, 10), "final_score": (0, 100), "passed": (0, 1),
}


def clean_dataset(df: pd.DataFrame) -> pd.DataFrame:
    df.columns = (
        df.columns.str.strip().str.lower()
        .str.replace(" ", "_")
        .str.replace(r"[^a-z0-9_]", "", regex=True)
    )

    df = df.dropna(axis=0, how="all").dropna(axis=1, how="all")
    df = df.drop_duplicates().copy()

    for column in df.select_dtypes(include="object").columns:
        df[column] = df[column].astype("string").str.strip()
    if "ai_tools_used" in df.columns:
        df["ai_tools_used"] = df["ai_tools_used"].fillna("None Reported")
    if "ai_usage_purpose" in df.columns:
        df["ai_usage_purpose"] = df["ai_usage_purpose"].fillna("None Reported")
    for column in df.select_dtypes(include="string").columns:
        df[column] = df[column].fillna("Unknown")

    for column in NUMERIC_COLUMNS:
        if column in df.columns:
            df[column] = pd.to_numeric(df[column], errors="coerce")

    important = [c for c in [
        "ai_dependency_score", "ai_usage_time_minutes",
        "concept_understanding_score", "final_score",
    ] if c in df.columns]
    df = df.dropna(subset=important).copy()

    for column, (lo, hi) in VALID_RANGES.items():
        if column in df.columns:
            df = df[df[column].between(lo, hi)].copy()

    if "ai_dependency_score" in df.columns:
        df["ai_dependency_category"] = pd.cut(
            df["ai_dependency_score"], bins=[0, 3, 7, 10],
            labels=["Low Dependency", "Medium Dependency", "High Dependency"],
            include_lowest=True,
        )
    if "ai_usage_time_minutes" in df.columns:
        df["ai_usage_category"] = pd.cut(
            df["ai_usage_time_minutes"], bins=[-1, 0, 30, 60, 120, np.inf],
            labels=["No AI Use", "1-30 Minutes", "31-60 Minutes",
                    "61-120 Minutes", "More Than 120 Minutes"],
        )
    if "uses_ai" in df.columns:
        df["ai_user_label"] = df["uses_ai"].map({0: "Does Not Use AI", 1: "Uses AI"})
    if "concept_understanding_score" in df.columns:
        df["concept_understanding_category"] = pd.cut(
            df["concept_understanding_score"], bins=[0, 3, 7, 10],
            labels=["Low Understanding", "Moderate Understanding", "High Understanding"],
            include_lowest=True,
        )
    return df


# --------------------------------------------------------------------------
# 3. Statistics
# --------------------------------------------------------------------------

RESEARCH_VARIABLES = [
    "ai_usage_time_minutes", "ai_dependency_score", "ai_generated_content_percentage",
    "ai_prompts_per_week", "study_hours_per_day", "concept_understanding_score",
    "last_exam_score", "assignment_scores_avg", "attendance_percentage", "final_score",
]

CORRELATION_PAIRS = [
    ("ai_dependency_score", "concept_understanding_score"),
    ("ai_dependency_score", "final_score"),
    ("ai_usage_time_minutes", "concept_understanding_score"),
    ("ai_usage_time_minutes", "final_score"),
    ("ai_generated_content_percentage", "concept_understanding_score"),
    ("study_hours_per_day", "final_score"),
    ("attendance_percentage", "final_score"),
]

COMPARISON_VARIABLES = [
    "final_score", "concept_understanding_score",
    "study_hours_per_day", "attendance_percentage",
]


def descriptive_statistics(df: pd.DataFrame) -> pd.DataFrame:
    columns = [c for c in RESEARCH_VARIABLES if c in df.columns]
    stats = df[columns].describe().transpose()
    stats["median"] = df[columns].median()
    stats["missing_values"] = df[columns].isnull().sum()
    return stats


def correlation_results(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for x, y in CORRELATION_PAIRS:
        if x in df.columns and y in df.columns:
            valid = df[[x, y]].dropna()
            r, p = pearsonr(valid[x], valid[y])
            rows.append({"variable_1": x, "variable_2": y, "pearson_correlation": r, "p_value": p})
    return pd.DataFrame(rows)


def ai_user_group_comparison(df: pd.DataFrame) -> pd.DataFrame:
    if "uses_ai" not in df.columns:
        return pd.DataFrame()
    ai_users = df[df["uses_ai"] == 1]
    non_users = df[df["uses_ai"] == 0]
    rows = []
    for variable in COMPARISON_VARIABLES:
        if variable in df.columns:
            a, b = ai_users[variable].dropna(), non_users[variable].dropna()
            t, p = ttest_ind(a, b, equal_var=False)
            rows.append({
                "variable": variable, "ai_user_mean": a.mean(), "non_ai_user_mean": b.mean(),
                "mean_difference": a.mean() - b.mean(), "t_statistic": t, "p_value": p,
            })
    return pd.DataFrame(rows)


def dependency_group_summary(df: pd.DataFrame) -> pd.DataFrame:
    summary = (
        df.groupby("ai_dependency_category", observed=False)
        .agg(
            number_of_students=("student_id", "count"),
            average_ai_usage_minutes=("ai_usage_time_minutes", "mean"),
            average_concept_understanding=("concept_understanding_score", "mean"),
            average_final_score=("final_score", "mean"),
            average_study_hours=("study_hours_per_day", "mean"),
            average_attendance=("attendance_percentage", "mean"),
        )
        .reset_index()
        .round(2)
    )
    return summary


# --------------------------------------------------------------------------
# 4. Figures
# --------------------------------------------------------------------------

def save(name: str) -> None:
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / name, dpi=300)
    plt.close()


def make_figures(df: pd.DataFrame) -> None:
    plt.figure(figsize=(10, 6))
    sns.histplot(data=df, x="ai_usage_time_minutes", bins=30, kde=True)
    plt.title("Distribution of Daily AI Usage Time", fontsize=15)
    plt.xlabel("AI Usage Time per Day (minutes)"); plt.ylabel("Number of Students")
    save("01_ai_usage_time_distribution.png")

    plt.figure(figsize=(10, 6))
    sns.countplot(data=df, x="ai_dependency_score")
    plt.title("Distribution of AI Dependency Scores", fontsize=15)
    plt.xlabel("AI Dependency Score"); plt.ylabel("Number of Students")
    save("02_ai_dependency_distribution.png")

    for i, (x, y, title, xlabel, ylabel) in enumerate([
        ("ai_dependency_score", "concept_understanding_score",
         "AI Dependency and Concept Understanding", "AI Dependency Score", "Concept Understanding Score"),
        ("ai_dependency_score", "final_score",
         "AI Dependency and Final Academic Score", "AI Dependency Score", "Final Score"),
        ("ai_usage_time_minutes", "concept_understanding_score",
         "AI Usage Time and Concept Understanding", "AI Usage Time per Day (minutes)", "Concept Understanding Score"),
        ("ai_usage_time_minutes", "final_score",
         "AI Usage Time and Final Academic Score", "AI Usage Time per Day (minutes)", "Final Score"),
    ], start=3):
        plt.figure(figsize=(10, 6))
        sns.regplot(data=df, x=x, y=y, scatter_kws={"alpha": 0.2, "s": 25}, line_kws={"linewidth": 2})
        plt.title(title, fontsize=15); plt.xlabel(xlabel); plt.ylabel(ylabel)
        save(f"{i:02d}_{x}_vs_{y}.png")

    order = ["Low Dependency", "Medium Dependency", "High Dependency"]
    for i, (y, title, ylabel) in enumerate([
        ("concept_understanding_score", "Average Concept Understanding by AI Dependency Level", "Average Concept Understanding Score"),
        ("final_score", "Average Final Score by AI Dependency Level", "Average Final Score"),
    ], start=7):
        plt.figure(figsize=(10, 6))
        sns.barplot(data=df, x="ai_dependency_category", y=y, order=order, errorbar="ci")
        plt.title(title, fontsize=15); plt.xlabel("AI Dependency Level"); plt.ylabel(ylabel)
        save(f"{i:02d}_{y}_by_dependency.png")

    plt.figure(figsize=(9, 6))
    sns.boxplot(data=df, x="ai_user_label", y="final_score")
    plt.title("Final Scores of AI Users and Non-AI Users", fontsize=15)
    plt.xlabel("AI Usage Group"); plt.ylabel("Final Score")
    save("09_ai_users_vs_non_ai_users.png")

    if "ai_usage_purpose" in df.columns:
        counts = df["ai_usage_purpose"].value_counts().reset_index()
        counts.columns = ["ai_usage_purpose", "student_count"]
        plt.figure(figsize=(11, 7))
        sns.barplot(data=counts, x="student_count", y="ai_usage_purpose")
        plt.title("Most Common Student Purposes for Using AI", fontsize=15)
        plt.xlabel("Number of Students"); plt.ylabel("AI Usage Purpose")
        save("10_ai_usage_purpose.png")

    if "ai_tools_used" in df.columns:
        counts = df["ai_tools_used"].value_counts().reset_index()
        counts.columns = ["ai_tools_used", "student_count"]
        plt.figure(figsize=(11, 7))
        sns.barplot(data=counts, x="student_count", y="ai_tools_used")
        plt.title("AI Tools Used by Students", fontsize=15)
        plt.xlabel("Number of Students"); plt.ylabel("AI Tool")
        save("11_ai_tools_used.png")

    heatmap_columns = [c for c in [
        "ai_usage_time_minutes", "ai_dependency_score", "ai_generated_content_percentage",
        "ai_prompts_per_week", "study_hours_per_day", "concept_understanding_score",
        "study_consistency_index", "attendance_percentage", "last_exam_score",
        "assignment_scores_avg", "class_participation_score", "final_score",
    ] if c in df.columns]
    plt.figure(figsize=(14, 10))
    sns.heatmap(df[heatmap_columns].corr(), annot=True, fmt=".2f", center=0, cmap="coolwarm")
    plt.title("Correlation Matrix of AI Use and Student Performance", fontsize=15)
    save("12_correlation_heatmap.png")


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------

def main() -> None:
    df = clean_dataset(load_dataset())
    df.to_csv(PROCESSED_DIR / "cleaned_dataset.csv", index=False)
    descriptive_statistics(df).to_csv(PROCESSED_DIR / "descriptive_statistics.csv")
    correlation_results(df).to_csv(PROCESSED_DIR / "correlation_results.csv", index=False)
    ai_user_group_comparison(df).to_csv(PROCESSED_DIR / "ai_user_group_comparison.csv", index=False)
    dependency_group_summary(df).to_csv(PROCESSED_DIR / "dependency_group_summary.csv", index=False)
    make_figures(df)
    print(f"Done. Rows: {len(df)}. Outputs written to {PROCESSED_DIR} and {FIGURES_DIR}")


if __name__ == "__main__":
    main()
