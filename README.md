# How Does Regular Use of Generative AI Tools Affect Critical Thinking in Teenagers?

**DataNova 2026 research project** investigating the relationship between generative-AI reliance and academic outcomes, combining two Kaggle datasets, a Mendeley survey, and a set of machine-learning models trained to detect academic risk.

**Authors:** Vaishnavi Kandan Radhakrishnan, Vishal Kandan Radhakrishnan, David Varghese, Anushri Vijaykumar
**Mentor:** Pooja Maini
**Conference:** DataNova 2026 · [Read the full paper](docs/research_paper.pdf) · [Abstract](docs/abstract.pdf) · [Slides](docs/presentation.pdf)

---

## Summary

Teenagers are rapidly adopting tools like ChatGPT and Gemini for schoolwork, but it's unclear whether that adoption helps or hurts the skills school is supposed to build. This project analyzes ~50,000 Kaggle student records, a 140-student Mendeley survey (162 course-level responses), and trains classification models to answer one question: **does heavier generative-AI use predict worse academic outcomes?**

**Key findings** (see the [paper](docs/research_paper.pdf) for full detail):

- AI reliance correlated positively with perceived time saved (Spearman r = 0.61), grade improvement (r = 0.57), learning quality (r = 0.45), and information retention (r = 0.39) — students *feel* like AI helps.
- AI reliance correlated negatively with actual GPA (r = -0.19). Both GPA and skill retention held steady until a dependency score of ~5/10, then declined as dependency rose further.
- A Random Forest and Logistic Regression model trained to flag "high burnout" risk from AI-use and study-habit features reached 80.0% accuracy and a 0.785 ROC-AUC, respectively.
- Feature-importance analysis identified **weekly generative-AI usage hours** as the strongest predictor of burnout risk (34.9% importance) — more predictive than prompt-engineering skill or paid-subscription status.
- Partial dependence and SHAP analysis show burnout risk rises sharply once weekly AI usage passes ~10-15 hours.

**Bottom line:** generative AI delivers real short-term efficiency and perceived learning benefits, but heavier reliance is consistently associated with worse long-term academic and cognitive outcomes. The paper argues for AI-as-supplement rather than AI-as-substitute in classrooms.

---

## Repository structure

```
genai-education-research/
├── README.md
├── LICENSE
├── CITATION.cff
├── requirements.txt
├── .gitignore
│
├── src/
│   ├── kaggle_eda.py            # Pipeline 1: Kaggle "AI Impact on Student Performance" — cleaning, correlations, 12 figures
│   ├── survey_eda_and_model.py  # Pipeline 2: Mendeley survey — cleaning, correlations, Random Forest GPA-category model
│   └── burnout_prediction.py    # Pipeline 3: Kaggle "Impact of AI on Students" — Logistic Regression + Random Forest burnout model, PDP/SHAP
│
├── data/
│   ├── raw/                     # Source datasets (see "Data" section below)
│   └── processed/
│       ├── kaggle_eda/          # Cleaned data, descriptive stats, correlations, group comparisons
│       └── survey_eda/          # Cleaned course/participant tables, correlations, RF model outputs
│
├── figures/
│   ├── kaggle_eda/               # 12 exploratory figures from Pipeline 1
│   ├── survey_eda/               # 8 exploratory + model figures from Pipeline 2
│   └── burnout_model/            # Confusion matrices, feature importance, PDP, SHAP dependence
│
├── docs/
│   ├── research_paper.pdf        # Full paper (DataNova 2026)
│   ├── abstract.pdf              # Conference abstract
│   ├── presentation.pdf          # Slide deck
│   ├── codebook.pdf              # Variable codebook / data dictionary
│   └── survey_instrument.pdf     # Survey questions (before/after AI tools)
│
└── results/
    └── SUMMARY.md                # Consolidated headline numbers referenced in the paper
```

This repo consolidates three separate analysis pipelines that were originally scattered across ad-hoc scripts. Each pipeline is now a single, documented, runnable file rather than a chain of draft copies.

---

## Data

| Dataset | Rows | Used by | Source |
|---|---|---|---|
| AI Impact on Student Performance (Kaggle) | ~8,000 | `src/kaggle_eda.py` | [Kaggle: ankushnarwade/ai-impact-on-student-performance](https://www.kaggle.com/datasets/ankushnarwade/ai-impact-on-student-performance) — auto-downloaded via `kagglehub`, not stored in this repo |
| Education Process Before and After AI Tools (Mendeley) | 140 students / 162 course responses | `src/survey_eda_and_model.py` | Abbad, W. (2023). [Mendeley Data](https://data.mendeley.com/datasets/c348gts9xx/3) |
| Impact of AI on Students (Kaggle) | 50,000 | `src/burnout_prediction.py` | [Kaggle: laveshjadon/ai-impact-on-students](https://www.kaggle.com/datasets/laveshjadon/ai-impact-on-students) |

The Mendeley survey and burnout datasets are not auto-downloaded — place them at:
- `data/raw/education_before_after_ai_survey.xlsx`
- `data/raw/ai_student_impact_dataset.csv`

before running the corresponding script. Personally identifying fields (name, email) are dropped during cleaning in both pipelines.

---

## Running the pipelines

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python src/kaggle_eda.py             # -> data/processed/kaggle_eda/, figures/kaggle_eda/
python src/survey_eda_and_model.py   # -> data/processed/survey_eda/, figures/survey_eda/
python src/burnout_prediction.py     # -> figures/burnout_model/
```

Each script is self-contained and can be run independently, in any order.

---

## Methods

- **Cleaning:** column standardization, duplicate/PII removal, range validation against each survey's expected scale, missing-value handling.
- **Correlation analysis:** Pearson correlation (Kaggle performance dataset) and Spearman correlation (ordinal survey items) between AI-use variables and academic outcomes.
- **Group comparison:** Welch's t-test between AI users and non-users on final score, concept understanding, study hours, and attendance.
- **Classification models:** Random Forest (GPA category, burnout risk) and Logistic Regression (burnout risk), evaluated with accuracy, balanced accuracy, ROC-AUC, and confusion matrices.
- **Model interpretation:** Random Forest feature importance, partial dependence plots, and SHAP dependence plots on the strongest burnout predictor (weekly generative-AI hours).

## Limitations

All datasets are self-reported and cross-sectional (not a true before/after design), so findings are correlational, not causal. The survey subsample used for Spearman correlations is small (N=162 course-level responses, 140 students), and the Random Forest GPA-category model is not strong (29% accuracy on 4 classes, N=140) — it's included for completeness and interpretability practice, not as a reliable predictive tool. See `docs/research_paper.pdf` for the full discussion of limitations.

## Citation

If referencing this work, see [`CITATION.cff`](CITATION.cff) or cite the paper directly:

> Kandan Radhakrishnan, V., Kandan Radhakrishnan, V., Varghese, D., Vijaykumar, A., & Maini, P. (2026). *How does the regular use of generative AI tools affect the development of critical thinking skills in teenagers?* DataNova 2026.

## License

Released under the [MIT License](LICENSE).
