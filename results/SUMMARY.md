# Results Summary

Headline numbers referenced in `docs/research_paper.pdf`. Full breakdowns and figures are in `figures/` and `data/processed/`.

## Correlations — Mendeley survey (N = 162 course-level responses, 140 students)

Spearman correlation between AI reliance and reported outcomes:

| Outcome | r | Interpretation |
|---|---|---|
| Time saved | 0.61 | Strongest association — AI is primarily perceived as an efficiency tool |
| Grade improvement (self-reported) | 0.57 | Strong positive |
| Learning quality | 0.45 | Moderate positive |
| Information retention | 0.39 | Moderate positive |
| GPA category | -0.19 | Weak negative — perceived benefit does not translate to measured GPA |

## Correlations — Kaggle performance dataset (N = 8,000, after cleaning)

Pearson correlation between AI dependency/usage and outcomes — all weak and not statistically significant at conventional thresholds (p > 0.05 for every pair tested; see `data/processed/kaggle_eda/correlation_results.csv`).

## Machine learning — burnout risk classification (Kaggle, N = 50,000)

| Model | Accuracy | Balanced Accuracy | ROC-AUC |
|---|---|---|---|
| Logistic Regression | 74.6% | 71.0% | 0.785 |
| Random Forest | 80.0% | 65.5% | 0.762 |

Logistic Regression identified more true high-burnout students (1,596 / 2,497) than Random Forest (913 / 2,497) despite Random Forest's higher raw accuracy — a precision/recall trade-off, since the classes are imbalanced.

**Feature importance (Random Forest):** Weekly generative-AI usage hours (34.9%) > Pre-semester GPA (18.9%) ≈ Traditional study hours (18.9%) > Perceived AI dependency (9.8%) > Anxiety during exams (8.0%) > Tool diversity, prompt-engineering skill, paid subscription (each < 5%).

**Interpretation (PDP + SHAP):** burnout probability rises steadily with weekly AI usage and increases sharply between ~10 and 15 hours/week before leveling off. This is the paper's central practical finding: usage intensity, not tool sophistication or subscription status, is the dominant risk signal.

## Machine learning — GPA-category classification (Mendeley survey, N = 140)

| Model | Accuracy | Balanced Accuracy |
|---|---|---|
| Random Forest | 28.6% | 20.2% |

Included for completeness; the small sample (140 students, 4 GPA classes) limits this model's reliability. It is not cited as a core finding in the paper.
