# Microfinance Loan Default Prediction & Risk Analytics System

A complete, working Streamlit application for exploring loan portfolios, training default-risk
models, explaining predictions and reviewing scored borrowers. It is designed as a portfolio-quality
data science product with a professional fintech UI, reusable modules and local persistence.

**Author:** Sanskriti Gilda · [GitHub](https://github.com/sanskritigilda)

> **Important disclosure:** the bundled dataset is a public credit-risk proxy (UCI Statlog German
> Credit), **not** actual microfinance institution data. No borrower records are fabricated. All
> dashboard statistics, metrics and insights are computed from the active dataset or a model
> trained on it.

---

## 1. Project overview

Microfinance lenders need to identify repayment risk early while keeping decisions transparent and
reviewable. This system combines:

- interactive portfolio and EDA dashboards,
- a leakage-safe scikit-learn training pipeline,
- comparison of multiple classifiers on a stratified hold-out set,
- probability-based borrower scoring with risk bands,
- global and local model explanations,
- automated, data-backed business recommendations,
- SQLite history for scored profiles.

The application is not a loan approval engine. Outputs are estimates for human review.

---

## 2. Problem statement

Loan defaults reduce capital available to other borrowers and can harm lender viability. The core
question is: *can recorded borrower and loan attributes support an early, consistent estimate of
default probability while remaining explainable and auditable?*

### Objectives

1. Identify higher-risk applicants before approval.
2. Estimate default probability with reproducible, leakage-safe pipelines.
3. Compare candidate models using financial-risk-relevant metrics.
4. Explain which recorded factors influence model output.
5. Monitor portfolio health, repayment outcomes and risk distribution.
6. Produce recommendations grounded in observed data.

---

## 3. Features

- **Nine functional pages:** Dashboard, Dataset Explorer, Exploratory Analysis, Model Training &
  Evaluation, Loan Risk Prediction, Explainability, Business Insights, Prediction History, About.
- **CSV upload:** auto-detected target, configurable exclusions, structural validation and clear
  error messages.
- **Data quality reporting:** original/cleaned sizes, duplicates, missing values before/after,
  feature types, target mapping and class distribution.
- **Interactive EDA:** outcome distributions, loan amount/income distributions, default rates by
  employment, purpose, amount bands, income bands, age, repayment history, loan term and region;
  correlation heatmap; monthly trends when date fields exist.
- **Model comparison:** Logistic Regression, Decision Tree, Random Forest, Gradient Boosting and
  optional XGBoost; accuracy, precision, recall, F1, ROC-AUC and confusion matrix.
- **Configurable selection:** best model chosen by ROC-AUC by default, with F1/recall/precision/
  accuracy alternatives and safe fallback.
- **Prediction UI:** dynamic fields generated from the trained feature set, probability gauge,
  risk category, confidence indicator, recommended action and top risk factors.
- **Explainability:** native model importance/coefficients, optional SHAP, and model-agnostic local
  sensitivity explanations.
- **Business insights:** automatically generated findings with evidence, interpretation and
  cautious recommendations.
- **Prediction history:** SQLite storage, filtering by risk/model/borrower/date, inspection of
  stored inputs, deletion and CSV export.
- **Professional UI:** navy/teal fintech theme, KPI cards, rounded charts and custom sidebar
  navigation.

---

## 4. Technologies used

| Layer | Tools |
| --- | --- |
| Frontend | Streamlit, Plotly, custom CSS |
| Data | Pandas, NumPy |
| Modelling | Scikit-learn, optional XGBoost |
| Explainability | Native importance/coefficients, optional SHAP, local sensitivity analysis |
| Persistence | Joblib, JSON, SQLite |
| Optional plotting | Matplotlib, Seaborn |

---

## 5. Dataset information and source

The bundled `data/sample_dataset.csv` is derived from the public
[UCI Statlog German Credit Data](https://archive.ics.uci.edu/dataset/144/statlog+german+credit+data)
dataset (ID 144). It contains 1,000 anonymised credit records and 22 descriptive attributes plus
the outcome.

`scripts/prepare_dataset.py` decodes the original category codes into readable labels. The source
outcome `1 = good, 2 = bad` is mapped to `default = 0` and `default = 1`.

**Proxy status:** this is a general credit-risk dataset, not microfinance institution data. It is
used because it is public, well documented and comparable to microfinance risk features. It should
not be presented as actual customer data from a microfinance provider.

Users can upload their own CSV from the Dataset Explorer page. The target column must be binary;
`1` should mean default/bad credit. Common encodings such as `yes/no`, `default/repaid`, `bad/good`
and `1/0` are recognised.

---

## 6. Data preprocessing methodology

1. Normalise column names and strip string whitespace.
2. Convert missing tokens (`?`, `NA`, `null`, empty strings, etc.) to nulls.
3. Remove exact duplicate rows.
4. Validate target presence, minimum row count and binary class count.
5. Map target values so that `1` always represents default.
6. Drop identifier-like columns selected by the user.
7. Infer numeric versus categorical features.
8. Build a pipeline with:
   - derived affordability ratios when source columns exist,
   - median imputation for numeric features,
   - optional 1st/99th percentile clipping,
   - optional standard scaling,
   - mode imputation and one-hot encoding for categorical features,
   - the classifier.
9. Split data with stratification and a fixed random seed.
10. Fit all preprocessing statistics on the training set only; report metrics on the hold-out set.
11. Handle imbalance with class weights or training-only sample weights.

Missing values intentionally remain in the cleaned analytical frame: imputation is part of the
model pipeline so no test-set information leaks into training. EDA charts tolerate nulls.

---

## 7. Machine learning models

Models are built through `src/model_training.py`:

1. Logistic Regression
2. Decision Tree
3. Random Forest
4. Gradient Boosting
5. XGBoost (only when installed and importable)

The default selection metric is ROC-AUC. If ROC-AUC is unavailable, the app falls back to F1 and
then accuracy. For credit risk, recall on the default class is displayed prominently because missed
risky borrowers can be more costly than additional manual reviews.

---

## 8. Model evaluation metrics

- Accuracy
- Precision
- Recall (default class)
- F1-score (default class)
- ROC-AUC, when probabilities are available
- Confusion matrix with TN/FP/FN/TP
- Majority-class baseline comparison

All metrics are computed on the hold-out set. No scores are hardcoded.

---

## 9. Installation

Requirements: Python 3.10+ (tested on Python 3.13) and pip.

```bash
cd microfinance-default-prediction
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

Optional additions:

```bash
pip install xgboost shap
```

The app detects optional packages at runtime. XGBoost appears in training only if installed;
SHAP is used for global explanations only if installed and compatible.

---

## 10. Running the application

```bash
streamlit run app.py
```

Open the local URL shown in the terminal (usually `http://localhost:8501`).

To regenerate the decoded dataset and default model:

```bash
python scripts/prepare_dataset.py
python scripts/train_default.py
```

To run the core smoke test:

```bash
python tests/smoke_test.py
```

---

## 11. Folder structure

```text
microfinance-default-prediction/
├── app.py                         Dashboard and Streamlit entry point
├── requirements.txt
├── README.md
├── .streamlit/config.toml         Theme and navigation settings
├── data/
│   ├── README.md                  Dataset provenance notes
│   ├── sample_dataset.csv         Public proxy dataset
│   ├── raw/                       Original UCI archive and docs
│   └── predictions.db             Created on first saved prediction
├── models/
│   ├── trained_model.pkl          Saved pipeline and comparison results
│   └── model_metadata.json        Readable training metadata
├── src/
│   ├── common.py                  Session state and dataset switching
│   ├── config.py                  Central configuration
│   ├── data_preprocessing.py      Cleaning and preprocessing pipeline
│   ├── eda.py                     Chart builders and insights
│   ├── model_training.py          Training and evaluation
│   ├── prediction.py              Risk scoring and guidance
│   ├── explainability.py          Global/local explanations
│   ├── business_insights.py       Automated findings
│   ├── database.py                SQLite helpers
│   └── ui.py                      Shared UI components
├── pages/                         Nine functional pages
├── scripts/                       Dataset preparation and default training
├── tests/                         Smoke tests
└── assets/                        Reserved for additional branding assets
```

---

## 12. Risk categories

Demonstration thresholds stored with every trained model:

| Category | Default probability |
| --- | --- |
| Low | below 20% |
| Medium | 20% to below 50% |
| High | 50% or above |

These are **illustrative product settings**, not industry-approved lending rules. Probabilities
near 50% are flagged as lower confidence.

---

## 13. Limitations

- The proxy dataset is small, historical and not representative of microfinance borrowers.
- The source contains sensitive attributes; they are included for analysis but must not be used as
  sole lending criteria.
- No fairness audit, causal analysis, calibration study or out-of-time validation is included.
- Local explanations are one-at-a-time sensitivity estimates unless exact SHAP values are available.
- Model output is uncertain and should never be treated as certainty.
- Thresholds require business validation before any operational use.

---

## 14. Future improvements

- Add fairness and disparate-impact monitoring.
- Add probability calibration and threshold optimisation based on review capacity.
- Add out-of-time validation and drift monitoring.
- Support SMOTE/oversampling inside training-only pipelines.
- Add role-based access and audit logs for production use.
- Expand to real, consented microfinance data with appropriate governance.

---

## 15. Responsible use disclaimer

This project is for demonstration, education and portfolio analysis. It does not approve, reject or
price loans. Statistical associations and model influences are not causal claims, and all lending
decisions should include human review and comply with applicable law and institutional policy.
