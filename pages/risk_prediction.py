"""Individual borrower risk scoring with explanation and history capture."""

from __future__ import annotations

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src import eda
from src.common import init_state, model_matches_dataset
from src.config import COLORS, friendly_name
from src.database import save_prediction
from src.explainability import local_explanation
from src.prediction import predict_row, risk_factor_sentences
from src.ui import hero, inject_css, plot, render_sidebar, risk_pill, section

inject_css()
init_state()
render_sidebar(f"Active: {st.session_state['dataset_source']}")

bundle = st.session_state.get("bundle")
matches = model_matches_dataset()

hero(
    "Loan Risk Prediction",
    "Enter a borrower profile to receive a probability-based risk estimate and key influences.",
)

if not bundle or not matches:
    st.warning(
        "A model trained on the current dataset is required before predictions can be made. "
        "Train the models on this dataset first."
    )
    st.page_link("pages/model_evaluation.py", label="Go to Model Training & Evaluation →")
    st.stop()

feature_cols = bundle["feature_columns"]
metadata = bundle.get("feature_metadata", {})
defaults: dict[str, object] = {}
for col in feature_cols:
    info = metadata.get(col, {})
    if info.get("type") == "numeric":
        defaults[col] = float(info.get("median", 0))
    else:
        values = info.get("values", [])
        defaults[col] = values[0] if values else "Unknown"

st.caption(
    f"Form fields are generated from the {len(feature_cols)} features used by "
    f"**{bundle['model_name']}**. Derived affordability ratios, where applicable, are computed "
    "automatically inside the saved pipeline."
)

with st.form("borrower_risk_form"):
    st.markdown("**Borrower details**")
    borrower_id = st.text_input("Borrower reference (optional, stored only in history)", "")
    values: dict[str, object] = {}
    rows = [feature_cols[i : i + 3] for i in range(0, len(feature_cols), 3)]
    for row_cols in rows:
        columns = st.columns(3)
        for slot, col in enumerate(row_cols):
            info = metadata.get(col, {})
            label = friendly_name(col)
            with columns[slot]:
                if info.get("type") == "numeric":
                    lo = float(info.get("min", 0.0))
                    hi = float(info.get("max", max(lo + 1, 1.0)))
                    default = float(info.get("median", lo))
                    if lo == hi:
                        hi = lo + 1
                    values[col] = st.number_input(
                        label,
                        min_value=lo,
                        max_value=hi,
                        value=default,
                        step=max((hi - lo) / 100, 0.01),
                        help=f"Training range: {lo:,.2f} to {hi:,.2f}",
                    )
                else:
                    options = list(info.get("values", [])) or ["Unknown"]
                    current = defaults.get(col, options[0])
                    if current not in options:
                        current = options[0]
                    values[col] = st.selectbox(label, options=options, index=options.index(current))
    save_to_history = st.checkbox("Save this prediction to history", value=True)
    submitted = st.form_submit_button("Predict Loan Risk", type="primary")

if submitted:
    try:
        row = pd.DataFrame([{col: values[col] for col in feature_cols}])
        result = predict_row(bundle, row)
        explanation = local_explanation(bundle, row, top_n=8)
        factors = risk_factor_sentences(explanation, top_n=5)
        st.session_state.last_prediction = {
            "row": row,
            "result": result,
            "factors": factors,
            "explanation": explanation,
            "borrower_id": borrower_id,
        }
        if save_to_history:
            record = dict(result)
            record["borrower_id"] = borrower_id
            record["model_name"] = bundle.get("model_name")
            record["inputs"] = {col: values[col] for col in feature_cols}
            save_prediction(record)
            st.success("Prediction saved to history.")
    except Exception as exc:
        st.error(f"Prediction failed: {exc}")

last = st.session_state.get("last_prediction")
if last:
    result = last["result"]
    probability = result["probability"]
    section("Prediction result", "Model output is an estimate, not a certainty or lending decision.")

    card1, card2, card3 = st.columns(3)
    with card1:
        st.markdown(
            f"<div class='kpi-card'><div class='kpi-label'>Prediction</div>"
            f"<div class='kpi-value'>{result['prediction_label']}</div>"
            f"<div class='kpi-note'>Class threshold: 50% probability</div></div>",
            unsafe_allow_html=True,
        )
    with card2:
        st.markdown(
            f"<div class='kpi-card'><div class='kpi-label'>Default probability</div>"
            f"<div class='kpi-value'>{probability:.1%}</div>"
            f"<div class='kpi-note'>Model: {bundle.get('model_name')}</div></div>",
            unsafe_allow_html=True,
        )
    with card3:
        st.markdown(
            f"<div class='kpi-card'><div class='kpi-label'>Confidence indicator</div>"
            f"<div class='kpi-value'>{result['confidence']}</div>"
            f"<div class='kpi-note'>{result['confidence_note']}</div></div>",
            unsafe_allow_html=True,
        )

    gauge = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=probability * 100,
            number={"suffix": "%", "font": {"size": 34, "color": COLORS["navy"]}},
            title={"text": "Estimated default probability", "font": {"size": 14}},
            gauge={
                "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": COLORS["grey"]},
                "bar": {"color": COLORS["teal"]},
                "steps": [
                    {"range": [0, 20], "color": "#E4F5EC"},
                    {"range": [20, 50], "color": "#FFF2D9"},
                    {"range": [50, 100], "color": "#FCE8E6"},
                ],
                "threshold": {
                    "line": {"color": COLORS["red"], "width": 3},
                    "thickness": 0.75,
                    "value": 50,
                },
            },
        )
    )
    eda.style_figure(gauge, "Risk gauge", 330)
    plot(gauge)

    st.markdown("**Risk category**")
    risk_pill(result["risk_category"])
    st.info(f"**Recommended action.** {result['recommended_action']}")

    section("Risk factors", "One-at-a-time sensitivity of the model around this borrower profile.")
    for sentence in last["factors"]:
        st.markdown(f"- {sentence}")
    st.page_link("pages/explainability.py", label="Open full explanation view →")

    st.markdown(
        "<div class='disclaimer'>Risk bands use demonstration thresholds: Low &lt;20%, "
        "Medium 20% to &lt;50%, High ≥50%. These are not industry-approved lending rules. "
        "Statistical influence does not imply causation.</div>",
        unsafe_allow_html=True,
    )
else:
    st.info("Complete the form and select **Predict Loan Risk** to see results here.")
