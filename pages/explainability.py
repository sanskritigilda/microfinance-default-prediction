"""Global and local model explanation views."""

from __future__ import annotations

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src import eda
from src.common import active_frame, init_state, model_matches_dataset
from src.config import COLORS
from src.explainability import (
    global_feature_importance,
    local_explanation,
    shap_global_importance,
    shap_is_available,
)
from src.prediction import describe_value, risk_factor_sentences
from src.ui import hero, inject_css, plot, render_sidebar, section, table

inject_css()
init_state()
render_sidebar(f"Active: {st.session_state['dataset_source']}")

bundle = st.session_state.get("bundle")
matches = model_matches_dataset()

hero(
    "Model Explainability",
    "Understand which variables drive the model overall and how they affect one prediction.",
)

if not bundle or not matches:
    st.warning("Train a model on the current dataset to generate explanations.")
    st.page_link("pages/model_evaluation.py", label="Go to Model Training & Evaluation →")
    st.stop()

frame = active_frame()
st.caption(f"Explaining **{bundle['model_name']}** trained on {bundle.get('train_rows', 0):,} rows.")

section("Global feature influence", "Native model importance on encoded training features.")
source = st.radio(
    "Explanation source",
    ["Native model importance", "SHAP (if installed)"] if shap_is_available() else ["Native model importance"],
    horizontal=True,
)
if source.startswith("SHAP"):
    importance = shap_global_importance(bundle, frame)
else:
    importance = global_feature_importance(bundle, top_n=15)

if importance is None or importance.empty:
    st.info("No global importance is available for this estimator type.")
else:
    plot_df = importance.sort_values("abs_value")
    colors = [
        COLORS["teal"] if direction == "Lowers risk score" else COLORS["navy"]
        for direction in plot_df["direction"]
    ]
    if plot_df["kind"].iloc[0] == "SHAP":
        colors = [COLORS["navy"]] * len(plot_df)
    fig = go.Figure(
        go.Bar(
            x=plot_df["abs_value"],
            y=plot_df["feature"],
            orientation="h",
            marker_color=colors,
            hovertemplate="%{y}<br>Magnitude: %{x:.4f}<extra></extra>",
        )
    )
    eda.style_figure(fig, f"Top {len(plot_df)} model influences", max(380, len(plot_df) * 28))
    fig.update_xaxes(title_text=str(plot_df["kind"].iloc[0]))
    plot(fig)
    st.caption(
        "For logistic regression, colour indicates the direction of the signed coefficient. "
        "For tree-based models, only magnitude is available from native importance."
    )
if not shap_is_available():
    st.caption("SHAP is not installed; the app automatically uses native model importance.")

section("Local explanation", "How individual values move the estimate away from a reference profile.")
last = st.session_state.get("last_prediction")
local_row = None
if last is not None:
    local_row = last["row"]
    st.caption("Showing the most recent prediction made in this session.")
else:
    st.caption("No prediction yet. Select a record from the active dataset to explain it.")
    max_index = max(len(frame) - 1, 0)
    index = st.number_input("Record position", 0, max_index, 0, step=1)
    if st.button("Explain selected record"):
        try:
            local_row = frame.iloc[[int(index)]][bundle["feature_columns"]].copy()
        except Exception as exc:
            st.error(f"Could not select that record: {exc}")

if local_row is not None:
    try:
        explanation = local_explanation(bundle, local_row, top_n=10)
        probability = bundle["pipeline"].predict_proba(local_row)[
            :, list(bundle["pipeline"].classes_).index(1)
        ][0]
        st.metric("Estimated default probability for this profile", f"{probability:.1%}")
        plot_df = explanation.sort_values("abs_delta")
        colors = [
            COLORS["red"] if delta > 0 else COLORS["green"] for delta in plot_df["delta"]
        ]
        fig = go.Figure(
            go.Bar(
                x=plot_df["abs_delta"] * 100,
                y=[str(f) for f in plot_df["feature"]],
                orientation="h",
                marker_color=colors,
                hovertemplate="%{y}<br>Change: %{x:.2f} pp<extra></extra>",
            )
        )
        eda.style_figure(fig, "Change in default probability when moved to reference", 420)
        fig.update_xaxes(title_text="Percentage-point change")
        plot(fig)

        display = explanation.copy()
        display["current_value"] = display.apply(
            lambda r: describe_value(str(r["feature"]), r["current_value"]), axis=1
        )
        display["reference_value"] = display.apply(
            lambda r: describe_value(str(r["feature"]), r["reference_value"]), axis=1
        )
        display["delta"] = (display["delta"] * 100).round(2)
        display = display.rename(
            columns={
                "feature": "Feature",
                "current_value": "This borrower",
                "reference_value": "Reference",
                "delta": "Probability change (pp)",
                "effect": "Effect",
            }
        )[["Feature", "This borrower", "Reference", "Probability change (pp)", "Effect"]]
        table(display, hide_index=True)
        st.markdown("**Plain-language summary**")
        for sentence in risk_factor_sentences(explanation, top_n=5):
            st.markdown(f"- {sentence}")
    except Exception as exc:
        st.error(f"Explanation failed: {exc}")

st.markdown(
    "<div class='disclaimer'>These values describe statistical model influence and one-at-a-time "
    "sensitivity relative to a training-derived reference. They do not establish causation. "
    "Protected attributes, if present, must not be used as sole lending criteria.</div>",
    unsafe_allow_html=True,
)
