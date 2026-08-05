"""
burnout_prediction.py

Pipeline 3 of 3 — Kaggle "Impact of AI on Students" dataset (burnout risk).

Trains Logistic Regression and Random Forest classifiers to predict whether
a student falls into the "High Burnout" risk category from their AI-use and
study-habit features, then interprets the Random Forest model with a
partial dependence plot and a SHAP dependence plot on the top predictor
(weekly generative-AI usage hours) — reproducing Figures 5 and 6 of the
accompanying research paper.

Source dataset:
    Sisiro, N. (2026). Impact of AI on students [Data set]. Kaggle.
    https://www.kaggle.com/datasets/laveshjadon/ai-impact-on-students
    Local copy: data/raw/ai_student_impact_dataset.csv

Run from the repository root:
    python src/burnout_prediction.py

Outputs:
    figures/burnout_model/*.png
"""

from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import PartialDependenceDisplay
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, classification_report,
    ConfusionMatrixDisplay, roc_auc_score,
)

# --------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------

REPO_ROOT = Path(__file__).resolve().parent.parent
RAW_FILE = REPO_ROOT / "data" / "raw" / "ai_student_impact_dataset.csv"
FIGURES_DIR = REPO_ROOT / "figures" / "burnout_model"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

FEATURES = [
    "Pre_Semester_GPA", "Weekly_GenAI_Hours", "Prompt_Engineering_Skill",
    "Tool_Diversity", "Paid_Subscription", "Traditional_Study_Hours",
    "Perceived_AI_Dependency", "Anxiety_Level_During_Exams",
]
TOP_FEATURE = "Weekly_GenAI_Hours"  # strongest predictor per feature-importance analysis


# --------------------------------------------------------------------------
# 1. Load and prepare
# --------------------------------------------------------------------------

def load_and_prepare() -> pd.DataFrame:
    df = pd.read_csv(RAW_FILE)
    df["High_Burnout"] = (df["Burnout_Risk_Level"] == "High").astype(int)
    df["Prompt_Engineering_Skill"] = df["Prompt_Engineering_Skill"].map(
        {"Beginner": 1, "Intermediate": 2, "Advanced": 3}
    )
    df["Paid_Subscription"] = df["Paid_Subscription"].astype(int)
    return df


# --------------------------------------------------------------------------
# 2. Train / evaluate
# --------------------------------------------------------------------------

def evaluate(name: str, y_test, y_pred, y_proba) -> None:
    print(f"\n{name}")
    print(f"Accuracy: {accuracy_score(y_test, y_pred):.3f}")
    print(f"Balanced accuracy: {balanced_accuracy_score(y_test, y_pred):.3f}")
    print(f"ROC-AUC: {roc_auc_score(y_test, y_proba):.3f}")
    print(classification_report(y_test, y_pred, target_names=["Not High Burnout", "High Burnout"], zero_division=0))


def save(name: str) -> None:
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / name, dpi=300)
    plt.close()


def main() -> None:
    df = load_and_prepare()
    X, y = df[FEATURES], df["High_Burnout"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    imputer = SimpleImputer(strategy="median")
    X_train_imputed = pd.DataFrame(imputer.fit_transform(X_train), columns=FEATURES)
    X_test_imputed = pd.DataFrame(imputer.transform(X_test), columns=FEATURES)

    # --- Logistic Regression (scaled features) ---
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_imputed)
    X_test_scaled = scaler.transform(X_test_imputed)

    logistic_model = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)
    logistic_model.fit(X_train_scaled, y_train)
    logistic_pred = logistic_model.predict(X_test_scaled)
    logistic_proba = logistic_model.predict_proba(X_test_scaled)[:, 1]
    evaluate("LOGISTIC REGRESSION", y_test, logistic_pred, logistic_proba)

    # --- Random Forest (unscaled features) ---
    forest_model = RandomForestClassifier(n_estimators=100, class_weight="balanced", random_state=42)
    forest_model.fit(X_train_imputed, y_train)
    forest_pred = forest_model.predict(X_test_imputed)
    forest_proba = forest_model.predict_proba(X_test_imputed)[:, 1]
    evaluate("RANDOM FOREST", y_test, forest_pred, forest_proba)

    # --- Confusion matrices ---
    ConfusionMatrixDisplay.from_predictions(y_test, logistic_pred, display_labels=["Not High", "High"])
    plt.title("Logistic Regression Confusion Matrix")
    save("logistic_regression_confusion_matrix.png")

    ConfusionMatrixDisplay.from_predictions(y_test, forest_pred, display_labels=["Not High", "High"])
    plt.title("Random Forest Confusion Matrix")
    save("random_forest_confusion_matrix.png")

    # --- Feature importance ---
    importance = pd.DataFrame({
        "Feature": FEATURES, "Importance": forest_model.feature_importances_,
    }).sort_values("Importance", ascending=False)
    print("\nRANDOM FOREST FEATURE IMPORTANCE")
    print(importance.to_string(index=False))

    plt.figure(figsize=(9, 5))
    plt.barh(importance["Feature"], importance["Importance"])
    plt.gca().invert_yaxis()
    plt.title("Random Forest Feature Importance"); plt.xlabel("Importance")
    save("random_forest_feature_importance.png")

    # --- Partial dependence plot (top feature) ---
    PartialDependenceDisplay.from_estimator(
        forest_model, X_train_imputed, [TOP_FEATURE], kind="average",
    )
    plt.suptitle(f"Effect of {TOP_FEATURE} on Predicted Burnout Risk")
    save("partial_dependence_plot.png")

    # --- SHAP dependence plot (top feature) — optional, requires `shap` ---
    try:
        import shap

        explainer = shap.TreeExplainer(forest_model)
        shap_values = explainer.shap_values(X_test_imputed)
        # shap_values is a list [class 0, class 1] for binary RandomForestClassifier
        values_for_high_burnout = shap_values[1] if isinstance(shap_values, list) else shap_values

        plt.figure(figsize=(8, 5))
        plt.scatter(
            X_test_imputed[TOP_FEATURE],
            values_for_high_burnout[:, FEATURES.index(TOP_FEATURE)],
            alpha=0.6, s=15,
        )
        plt.axhline(0, color="grey", linewidth=1)
        plt.title(f"SHAP Effect of {TOP_FEATURE} on Burnout Risk")
        plt.xlabel(TOP_FEATURE); plt.ylabel(f"SHAP value for {TOP_FEATURE}")
        save("shap_dependence_plot.png")
    except ImportError:
        print(
            "\n'shap' is not installed, so shap_dependence_plot.png was skipped. "
            "Install it with `pip install shap` and re-run to generate this figure."
        )

    print(f"\nDone. Figures written to {FIGURES_DIR}")


if __name__ == "__main__":
    main()
