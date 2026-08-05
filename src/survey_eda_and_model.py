"""
survey_eda_and_model.py

Pipeline 2 of 3 — Mendeley "Education Process Before and After AI Tools" survey.

Reshapes the raw multi-course survey export into long (student-course) and
participant-level tables, computes descriptive statistics and Spearman
correlations, generates exploratory figures, and trains a Random Forest
classifier that predicts a student's self-reported GPA category from their
AI-use survey responses.

Source dataset:
    Abbad, W. (2023). Education process before and after using AI tools
    [Data set]. Mendeley Data. https://data.mendeley.com/datasets/c348gts9xx/3
    Local copy: data/raw/education_before_after_ai_survey.xlsx

Run from the repository root:
    python src/survey_eda_and_model.py

Outputs:
    data/processed/survey_eda/*.csv, *.txt
    figures/survey_eda/*.png
"""

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, classification_report,
    ConfusionMatrixDisplay,
)

warnings.filterwarnings("ignore")

# --------------------------------------------------------------------------
# Paths and constants
# --------------------------------------------------------------------------

REPO_ROOT = Path(__file__).resolve().parent.parent
RAW_FILE = REPO_ROOT / "data" / "raw" / "education_before_after_ai_survey.xlsx"
PROCESSED_DIR = REPO_ROOT / "data" / "processed" / "survey_eda"
FIGURES_DIR = REPO_ROOT / "figures" / "survey_eda"

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

GPA_ORDER = ["Satisfactory", "Good", "Very Good", "Excellent"]
GPA_MAP = {"Satisfactory": 1, "Good": 2, "Very Good": 3, "Excellent": 4}

COURSE_FIELDS = [
    "course", "reliance", "quality", "copy_paste", "quality_duplicate",
    "stress", "retention", "chat_length", "false_info", "outdated",
    "time_saved", "grade_improve",
]
COURSE_SUFFIXES = {
    "course": "", "reliance": "reliance", "quality": "qualityOfEducation",
    "copy_paste": "copyPaste", "quality_duplicate": "dupQualityOfEducation",
    "stress": "stress", "retention": "infoReecall", "chat_length": "chatLength",
    "false_info": "falseInfo", "outdated": "outdated", "time_saved": "timesaved",
    "grade_improve": "gradeImprove",
}
NUMERIC_SURVEY_COLUMNS = [
    "reliance", "quality", "copy_paste", "quality_duplicate", "stress",
    "retention", "chat_length", "false_info", "time_saved", "grade_improve",
]
SURVEY_VALID_RANGES = {
    "reliance": (0, 100), "time_saved": (0, 100), "grade_improve": (0, 100),
    "quality": (1, 5), "copy_paste": (1, 5), "quality_duplicate": (1, 5),
    "stress": (1, 5), "retention": (1, 5), "chat_length": (1, 5), "false_info": (1, 5),
}


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------

def clean_column_name(column) -> str:
    return " ".join(str(column).strip().split())


def add_regression_line(ax, x, y) -> None:
    valid = x.notna() & y.notna()
    if valid.sum() >= 2:
        slope, intercept = np.polyfit(x[valid], y[valid], 1)
        x_line = np.linspace(x[valid].min(), x[valid].max(), 100)
        ax.plot(x_line, slope * x_line + intercept, linewidth=2)


def save_figure(filename: str) -> None:
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / filename, dpi=300, bbox_inches="tight")
    plt.close()


def spearman_result(data: pd.DataFrame, x: str, y: str):
    pair = data[[x, y]].dropna()
    if len(pair) < 3:
        return np.nan, np.nan
    return spearmanr(pair[x], pair[y])


# --------------------------------------------------------------------------
# 1. Load and reshape
# --------------------------------------------------------------------------

def load_and_clean() -> pd.DataFrame:
    if not RAW_FILE.exists():
        raise FileNotFoundError(f"Could not find {RAW_FILE}.")

    raw = pd.read_excel(RAW_FILE, header=None)
    headers = raw.iloc[1].apply(clean_column_name).tolist()
    df = raw.iloc[2:].copy()
    df.columns = headers
    df = df.reset_index(drop=True)

    df = df.drop(columns=[c for c in ["Email", "Name", "Last modified time", "start", "finish"]
                           if c in df.columns])
    df = df.dropna(how="all").dropna(axis=1, how="all")

    for column in ["School", "year", "GPA"]:
        if column in df.columns:
            df[column] = df[column].astype("string").str.strip()
            df[column] = df[column].replace({"<NA>": pd.NA, "nan": pd.NA, "": pd.NA})

    if "ID" in df.columns:
        df = df.drop_duplicates(subset="ID", keep="first")
    return df


def reshape_to_long(df: pd.DataFrame) -> pd.DataFrame:
    base_columns = [c for c in ["ID", "School", "year", "GPA"] if c in df.columns]
    parts = []

    for course_number in range(1, 5):
        prefix = f"C{course_number}"
        mapping = {field: f"{prefix} {suffix}" if field != "course" else f"course {course_number} ({prefix})"
                   for field, suffix in COURSE_SUFFIXES.items()}
        available = {new: old for new, old in mapping.items() if old in df.columns}

        part = df[base_columns + list(available.values())].copy()
        part = part.rename(columns={old: new for new, old in available.items()})
        part["course_number"] = course_number

        if "course" in part.columns:
            part["course"] = part["course"].astype("string").str.strip().replace(
                {"<NA>": pd.NA, "nan": pd.NA, "": pd.NA})
            part = part[part["course"].notna()]
        parts.append(part)

    course_df = pd.concat(parts, ignore_index=True)

    for column in NUMERIC_SURVEY_COLUMNS:
        if column in course_df.columns:
            course_df[column] = pd.to_numeric(course_df[column], errors="coerce")

    if "outdated" in course_df.columns:
        course_df["outdated"] = (
            course_df["outdated"].astype("string").str.strip().str.title()
            .replace({"<Na>": pd.NA, "Nan": pd.NA, "": pd.NA})
        )
        course_df["outdated_yes"] = course_df["outdated"].map({"Yes": 1, "No": 0})

    course_df["GPA_score"] = course_df["GPA"].map(GPA_MAP)

    for column, (lo, hi) in SURVEY_VALID_RANGES.items():
        if column in course_df.columns:
            invalid = ~course_df[column].between(lo, hi) & course_df[column].notna()
            course_df.loc[invalid, column] = np.nan

    course_df["reliance_group"] = pd.cut(
        course_df["reliance"], bins=[-0.01, 33, 66, 100],
        labels=["Low reliance (0-33)", "Moderate reliance (34-66)", "High reliance (67-100)"],
    )
    # NOTE: for quality, copy/paste, stress, and retention, 1 = Strongly Agree
    # and 5 = Strongly Disagree, so a lower retention score means stronger
    # agreement that information "stuck in my mind better."
    return course_df


def build_participant_table(course_df: pd.DataFrame) -> pd.DataFrame:
    numeric_cols = [c for c in [
        "reliance", "quality", "copy_paste", "stress", "retention", "chat_length",
        "false_info", "time_saved", "grade_improve", "outdated_yes",
    ] if c in course_df.columns]

    return (
        course_df.groupby("ID", as_index=False)
        .agg({**{c: "mean" for c in numeric_cols}, "GPA": "first", "GPA_score": "first", "year": "first"})
    )


# --------------------------------------------------------------------------
# 2. Descriptive stats and correlations
# --------------------------------------------------------------------------

SUMMARY_COLUMNS = ["reliance", "time_saved", "grade_improve", "quality", "retention", "false_info"]
CORRELATION_PAIRS = [
    ("reliance", "time_saved"), ("reliance", "grade_improve"), ("reliance", "retention"),
    ("reliance", "GPA_score"), ("retention", "GPA_score"), ("time_saved", "grade_improve"),
]


def descriptive_and_correlations(participant_df: pd.DataFrame):
    columns = [c for c in SUMMARY_COLUMNS if c in participant_df.columns]
    stats = participant_df[columns].describe().T.rename(columns={"50%": "median"})

    rows = []
    for x, y in CORRELATION_PAIRS:
        if x in participant_df.columns and y in participant_df.columns:
            rho, p = spearman_result(participant_df, x, y)
            rows.append({"variable_1": x, "variable_2": y, "spearman_rho": rho, "p_value": p})
    return stats, pd.DataFrame(rows)


# --------------------------------------------------------------------------
# 3. Figures
# --------------------------------------------------------------------------

def make_figures(course_df: pd.DataFrame, participant_df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    gpa_counts = participant_df["GPA"].value_counts().reindex(GPA_ORDER).fillna(0)
    axes[0].bar(gpa_counts.index, gpa_counts.values)
    axes[0].set_title("Self-Reported GPA Category"); axes[0].set_xlabel("GPA category")
    axes[0].set_ylabel("Number of students"); axes[0].tick_params(axis="x", rotation=20)

    year_order = ["1st", "2nd", "3rd", "4th", "5th"]
    year_counts = participant_df["year"].value_counts().reindex(year_order).fillna(0)
    axes[1].bar(year_counts.index, year_counts.values)
    axes[1].set_title("Participants by Academic Year"); axes[1].set_xlabel("Academic year")
    axes[1].set_ylabel("Number of students")
    save_figure("01_sample_profile.png")

    plt.figure(figsize=(9, 5.5))
    reliance = participant_df["reliance"].dropna()
    plt.hist(reliance, bins=10, edgecolor="black")
    plt.axvline(reliance.median(), linestyle="--", linewidth=2, label=f"Median = {reliance.median():.1f}")
    plt.title("Distribution of Average AI Reliance"); plt.xlabel("AI reliance score (0-100)")
    plt.ylabel("Number of students"); plt.legend()
    save_figure("02_ai_reliance_distribution.png")

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    for ax, y, ylabel in zip(axes, ["time_saved", "grade_improve"],
                              ["Perceived time saved (%)", "Self-reported grade improvement (%)"]):
        ax.scatter(participant_df["reliance"], participant_df[y], alpha=0.7)
        add_regression_line(ax, participant_df["reliance"], participant_df[y])
        rho, _ = spearman_result(participant_df, "reliance", y)
        ax.set_title(f"AI Reliance vs. {ylabel.split(' (')[0]}\nSpearman ρ = {rho:.2f}")
        ax.set_xlabel("Average AI reliance (0-100)"); ax.set_ylabel(ylabel)
    save_figure("03_reliance_benefits_scatterplots.png")

    plot_data = participant_df[["reliance", "retention"]].dropna().copy()
    plot_data["reliance_group"] = pd.cut(plot_data["reliance"], bins=[-0.01, 33, 66, 100],
                                          labels=["Low", "Moderate", "High"])
    groups = [plot_data.loc[plot_data["reliance_group"] == label, "retention"]
              for label in ["Low", "Moderate", "High"]]
    plt.figure(figsize=(9, 5.5))
    plt.boxplot(groups, labels=["Low", "Moderate", "High"], showmeans=True)
    plt.title("Information Retention Response by AI Reliance Group")
    plt.xlabel("AI reliance group")
    plt.ylabel('Retention item score\n1 = strongly agree information "stuck"; 5 = strongly disagree')
    plt.ylim(0.8, 5.2)
    save_figure("04_retention_by_reliance_group.png")

    likert_items = {"Quality enhanced": "quality", "Information stuck better": "retention",
                     "AI provides false information": "false_info"}
    rows = []
    for label, column in likert_items.items():
        if column not in course_df.columns:
            continue
        counts = course_df[column].value_counts(normalize=True).reindex([1, 2, 3, 4, 5]).fillna(0) * 100
        for score, percent in counts.items():
            rows.append({"item": label, "score": score, "percent": percent})
    likert_pivot = pd.DataFrame(rows).pivot(index="item", columns="score", values="percent")
    likert_pivot.to_csv(PROCESSED_DIR / "likert_response_percentages.csv")
    ax = likert_pivot.plot(kind="barh", stacked=True, figsize=(11, 6))
    ax.set_title("Distribution of Survey Responses"); ax.set_xlabel("Percentage of student-course responses")
    ax.set_ylabel(""); ax.legend(title="Response score", labels=["1", "2", "3", "4", "5"],
                                  bbox_to_anchor=(1.02, 1), loc="upper left")
    save_figure("05_likert_response_distributions.png")

    heatmap_columns = [c for c in ["reliance", "time_saved", "grade_improve", "quality",
                                    "retention", "false_info", "GPA_score"] if c in participant_df.columns]
    corr_matrix = participant_df[heatmap_columns].corr(method="spearman")
    fig, ax = plt.subplots(figsize=(9, 7))
    image = ax.imshow(corr_matrix.values, vmin=-1, vmax=1)
    ax.set_xticks(range(len(heatmap_columns))); ax.set_yticks(range(len(heatmap_columns)))
    ax.set_xticklabels(heatmap_columns, rotation=45, ha="right"); ax.set_yticklabels(heatmap_columns)
    for i in range(len(heatmap_columns)):
        for j in range(len(heatmap_columns)):
            ax.text(j, i, f"{corr_matrix.iloc[i, j]:.2f}", ha="center", va="center")
    ax.set_title("Spearman Correlation Matrix"); fig.colorbar(image, ax=ax, label="Spearman correlation")
    save_figure("06_correlation_heatmap.png")


# --------------------------------------------------------------------------
# 4. Random Forest: predict GPA category
# --------------------------------------------------------------------------

def train_random_forest(participant_df: pd.DataFrame) -> dict:
    feature_columns = [c for c in [
        "reliance", "quality", "copy_paste", "stress", "retention", "chat_length",
        "false_info", "time_saved", "grade_improve", "outdated_yes",
    ] if c in participant_df.columns]

    X = participant_df[feature_columns].copy()
    y = participant_df["GPA"].copy()
    valid = y.notna()
    X, y = X.loc[valid], y.loc[valid]

    class_counts = y.value_counts()
    if y.nunique() < 2:
        print("Random Forest skipped: fewer than two GPA categories present.")
        return {}

    use_stratify = class_counts.min() >= 2
    test_size = max(y.nunique(), int(np.ceil(len(X) * 0.25)))
    if test_size >= len(X):
        print("Random Forest skipped: dataset too small for a train/test split.")
        return {}

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42,
        stratify=y if use_stratify else None,
    )

    pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", RandomForestClassifier(
            n_estimators=500, max_depth=5, min_samples_leaf=2,
            class_weight="balanced", random_state=42, n_jobs=-1,
        )),
    ])
    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)
    balanced_accuracy = balanced_accuracy_score(y_test, y_pred)
    report_text = classification_report(y_test, y_pred, zero_division=0)
    (PROCESSED_DIR / "random_forest_classification_report.txt").write_text(report_text, encoding="utf-8")

    pd.DataFrame({
        "actual_GPA": y_test.reset_index(drop=True), "predicted_GPA": pd.Series(y_pred),
    }).to_csv(PROCESSED_DIR / "random_forest_predictions.csv", index=False)

    labels = [c for c in GPA_ORDER if c in y.unique()]
    ConfusionMatrixDisplay.from_predictions(y_test, y_pred, labels=labels, xticks_rotation=30)
    plt.title("Random Forest: Actual vs. Predicted GPA")
    save_figure("07_random_forest_confusion_matrix.png")

    trained_model = pipeline.named_steps["model"]
    importance = pd.DataFrame({
        "feature": feature_columns, "importance": trained_model.feature_importances_,
    }).sort_values("importance", ascending=False).reset_index(drop=True)
    importance.to_csv(PROCESSED_DIR / "random_forest_feature_importance.csv", index=False)

    plt.figure(figsize=(10, 6))
    plt.barh(importance["feature"], importance["importance"])
    plt.gca().invert_yaxis()
    plt.title("Random Forest Feature Importance"); plt.xlabel("Feature importance")
    plt.ylabel("Survey variable")
    save_figure("08_random_forest_feature_importance.png")

    summary = (
        f"RANDOM FOREST MODEL RESULTS\n\n"
        f"Trained on {len(X_train)} students, tested on {len(X_test)}.\n"
        f"Features: {', '.join(feature_columns)}\n\n"
        f"Accuracy: {accuracy:.3f}\nBalanced accuracy: {balanced_accuracy:.3f}\n\n"
        "The model does not establish that AI use caused changes in GPA. The "
        "survey is observational and self-reported, and GPA was recorded as "
        "categories rather than a numeric GPA."
    )
    (PROCESSED_DIR / "random_forest_model_summary.txt").write_text(summary, encoding="utf-8")
    return {"accuracy": accuracy, "balanced_accuracy": balanced_accuracy}


# --------------------------------------------------------------------------
# 5. Findings summary
# --------------------------------------------------------------------------

def write_findings(course_df: pd.DataFrame, participant_df: pd.DataFrame) -> None:
    n_students = participant_df["ID"].nunique()
    n_responses = len(course_df)
    mean_reliance = participant_df["reliance"].mean()
    median_reliance = participant_df["reliance"].median()

    rho_time, p_time = spearman_result(participant_df, "reliance", "time_saved")
    rho_grade, p_grade = spearman_result(participant_df, "reliance", "grade_improve")
    rho_retention, p_retention = spearman_result(participant_df, "reliance", "retention")
    rho_gpa, p_gpa = spearman_result(participant_df, "reliance", "GPA_score")

    findings = f"""DATASET-SUPPORTED FINDINGS

After cleaning, the survey contained {n_students} unique students and
{n_responses} student-course responses. Average AI reliance was
{mean_reliance:.1f} out of 100, with a median of {median_reliance:.1f}.

Students with greater AI reliance also reported greater time savings
(Spearman rho = {rho_time:.2f}, p = {p_time:.4g}) and greater perceived
grade improvement (rho = {rho_grade:.2f}, p = {p_grade:.4g}).

The retention item was reverse-coded: 1 meant strongly agree that
information "stuck in my mind better," while 5 meant strongly disagree.
Reliance was associated with this item at rho = {rho_retention:.2f},
p = {p_retention:.4g}.

AI reliance had an association of rho = {rho_gpa:.2f}, p = {p_gpa:.4g}
with the ordinal GPA category. Because GPA was recorded only as
Satisfactory, Good, Very Good, or Excellent, this should not be described
as a measured change in numeric GPA.

These findings are correlational and self-reported. They do not establish
that AI caused changes in GPA, retention, educational quality, or
critical-thinking ability.
"""
    print(findings)
    (PROCESSED_DIR / "automatic_findings.txt").write_text(findings, encoding="utf-8")


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------

def main() -> None:
    df = load_and_clean()
    course_df = reshape_to_long(df)
    participant_df = build_participant_table(course_df)

    course_df.to_csv(PROCESSED_DIR / "cleaned_course_level_data.csv", index=False)
    participant_df.to_csv(PROCESSED_DIR / "cleaned_participant_level_data.csv", index=False)

    stats, correlations = descriptive_and_correlations(participant_df)
    stats.to_csv(PROCESSED_DIR / "descriptive_statistics.csv")
    correlations.to_csv(PROCESSED_DIR / "spearman_correlations.csv", index=False)

    make_figures(course_df, participant_df)
    train_random_forest(participant_df)
    write_findings(course_df, participant_df)

    print(f"Done. Students: {participant_df['ID'].nunique()}. "
          f"Outputs written to {PROCESSED_DIR} and {FIGURES_DIR}")


if __name__ == "__main__":
    main()
