"""Project documentation rendered inside the application."""

from __future__ import annotations

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import streamlit as st

from src.common import init_state
from src.config import RISK_THRESHOLDS
from src.ui import hero, inject_css, render_sidebar, section

inject_css()
init_state()
render_sidebar(f"Active: {st.session_state['dataset_source']}")

hero(
    "About the Project",
    " Methodology, dataset provenance, responsible-use notes and technical details.",
)

section("Purpose", "A working analytics product, not a static dashboard.")
st.markdown(
    """
Microfinance Loan Default Prediction & Risk Analytics helps risk teams explore portfolio health,
compare classification models and estimate default probability for individual applicants. Every
statistic shown in the app is computed from the active dataset or a model trained on it.
"""
)

section("Problem statement and objectives")
st.markdown(
    """
Loan default is costly for lenders and borrowers alike. This project investigates whether
readily available borrower and loan attributes can support earlier, more consistent risk review.

Objectives:

1. Identify high-risk applicants before approval.
2. Estimate default probability with a reproducible model pipeline.
3. Explain which recorded factors influence model output.
4. Monitor portfolio distribution and repayment trends.
5. Provide data-backed recommendations without presenting correlation as causation.
"""
)

section("Dataset provenance", "A real public credit-risk dataset used as a proxy.")
st.markdown(
    """
The bundled `sample_dataset.csv` is derived from the **UCI Statlog German Credit Data** dataset
(100 anonymised records, 20 attributes plus outcome). Codes were decoded into readable labels;
no borrower values were invented or altered. The original outcome `1 = good, 2 = bad` was mapped
to `default = 0` and `default = 1` respectively.

**Important:** this is a general credit-risk dataset, **not** data from a microfinance institution.
It is used as a documented proxy because it is public, reproducible and contains comparable
credit-risk attributes. It should not be presented as actual microfinance customer data.

Source: https://archive.ics.uci.edu/dataset/144/statlog+german+credit+data
"""
)
st.page_link("pages/dataset_explorer.py", label="Inspect the active dataset →")

section("Preprocessing and leakage controls")
st.markdown(
    """
- Column names and string values are normalised; missing tokens become nulls.
- Exact duplicate rows are removed and invalid target rows are dropped.
- The target is mapped so that `1` always means default / bad credit.
- Identifier-like columns are excluded from modelling.
- Missing values, categorical encoding, scaling and optional 1st/99th percentile clipping are
  fitted inside a scikit-learn pipeline using training data only.
- Stratified train/test splitting uses a fixed random seed.
- Class imbalance is handled with training-only class or sample weights.
"""

)

section("Models and evaluation")
st.markdown(
    """
The app can train Logistic Regression, Decision Tree, Random Forest, Gradient Boosting and
XGBoost when that optional package is installed. Models are compared on accuracy, precision,
recall, F1-score, ROC-AUC and a confusion matrix using an untouched hold-out set.

For credit risk, recall on the default class and ROC-AUC are emphasised because missing a risky
borrower can be more costly than an extra manual review. The best model is selected by a
configurable metric, defaulting to ROC-AUC with a safe fallback when probabilities are unavailable.
"""
)

section("Risk categories")
st.markdown(
    f"""
Demonstration thresholds stored with every model:

- **Low risk:** default probability below {RISK_THRESHOLDS['low_max']:.0%}
- **Medium risk:** {RISK_THRESHOLDS['low_max']:.0%} to below {RISK_THRESHOLDS['medium_max']:.0%}
- **High risk:** {RISK_THRESHOLDS['medium_max']:.0%} or above

These are illustrative product settings, **not** industry-approved lending rules. A probability
near 50% is explicitly marked as lower confidence.
"""
)

section("Explainability")
st.markdown(
    """
Global explanations use native coefficients or feature importances from the selected model.
Local explanations use a model-agnostic one-at-a-time sensitivity analysis against a
training-derived reference profile. SHAP is used automatically when installed and compatible.

These explanations describe **model influence**, not causation. For example, a feature that raises
the predicted risk is associated with the model's estimate; it does not prove the feature causes
default.
"""
)

section("Technology stack")
st.markdown(
    """
- **Frontend:** Streamlit, Plotly, custom CSS theme
- **Data science:** Python, Pandas, NumPy, Scikit-learn, Matplotlib/Seaborn (optional)
- **Optional:** XGBoost, SHAP
- **Persistence:** Joblib model artefact, JSON metadata, SQLite prediction history
"""
)

section("Folder structure")
st.code(
    """
microfinance-default-prediction/
├── app.py                       Dashboard / entry point
├── requirements.txt
├── README.md
├── data/
│   ├── sample_dataset.csv       Public UCI German Credit proxy data
│   └── predictions.db           Created on first saved prediction
├── models/
│   ├── trained_model.pkl        Saved scikit-learn pipeline
│   └── model_metadata.json      Human-readable training metadata
├── src/                         Reusable preprocessing, EDA, training, explanation, DB
├── pages/                       Nine functional Streamlit pages
├── scripts/                     Dataset preparation and default training
└── tests/                       Smoke tests
""",
    language="text",
)

section("Run locally")
st.code(
    """
pip install -r requirements.txt
streamlit run app.py
""",
    language="bash",
)

section("Limitations")
st.markdown(
    """
- The proxy dataset is small, historical and not representative of microfinance borrowers.
- Protected attributes exist in the source data and must not be used as sole lending criteria.
- No fairness audit, calibrated threshold policy or out-of-time validation is performed.
- Model probabilities are estimates and can be wrong; human review remains essential.
- Local explanations are sensitivity-based approximations, not exact Shapley values when SHAP is absent.
"""
)

st.markdown(
    "<div class='disclaimer'>This application is for demonstration and portfolio analysis only. "
    "It does not approve, reject or price loans.</div>",
    unsafe_allow_html=True,
)
