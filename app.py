"""Streamlit entry point: Microfinance Loan Default Prediction & Risk Analytics."""

from __future__ import annotations

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src import eda
from src.business_insights import generate_insights
from src.common import (
    active_frame,
    format_int,
    format_pct,
    init_state,
    model_matches_dataset,
    report,
)
from src.config import COLORS
from src.prediction import risk_category, score_dataframe
from src.ui import hero, inject_css, insight_card, kpi_card, plot, render_sidebar, section

st.set_page_config(
    page_title="RiskLens | Microfinance Default Analytics",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded",
)
inject_css()
init_state()
render_sidebar(f"Active: {st.session_state['dataset_source']}")

frame = active_frame()
meta = report()
target = meta["target"]
bundle = st.session_state.get("bundle")
matches = model_matches_dataset()

hero(
    "Portfolio Risk Overview",
    "Dynamic monitoring of loan outcomes, portfolio exposure and model-based risk bands.",
)

# ---------------------------------------------------------------- KPI cards
amount_col = next((c for c in frame.columns if "loan_amount" in c or "credit_amount" in c), None)
risk_labels = None
if matches and bundle:
    try:
        probabilities = score_dataframe(bundle, frame)
        risk_labels = pd.Series(
            [risk_category(p, bundle.get("risk_thresholds")) for p in probabilities]
        )
    except Exception:
        risk_labels = None

left, mid, right = st.columns(3)
with left:
    a, b = st.columns(2)
    with a:
        kpi_card("Total loans analysed", format_int(len(frame)), "After structural cleaning")
    with b:
        kpi_card("Observed default rate", format_pct(frame[target].mean()), "Actual outcomes in data")
with mid:
    a, b = st.columns(2)
    with a:
        if amount_col:
            kpi_card(
                "Total loan amount",
                f"{pd.to_numeric(frame[amount_col], errors='coerce').sum():,.0f}",
                "Dataset units",
            )
        else:
            kpi_card("Total loan amount", "—", "No amount column")
    with b:
        if amount_col:
            kpi_card(
                "Average loan amount",
                f"{pd.to_numeric(frame[amount_col], errors='coerce').mean():,.0f}",
                "Dataset units",
            )
        else:
            kpi_card("Average loan amount", "—", "No amount column")
with right:
    a, b = st.columns(2)
    with a:
        high = int((risk_labels == "High").sum()) if risk_labels is not None else None
        kpi_card(
            "High-risk borrowers",
            format_int(high) if high is not None else "—",
            "Model estimate" if high is not None else "Train a compatible model",
        )
    with b:
        predicted = int((probabilities >= 0.5).sum()) if risk_labels is not None else None
        kpi_card(
            "Predicted defaults",
            format_int(predicted) if predicted is not None else "—",
            "Probability ≥ 50%" if predicted is not None else "Train a compatible model",
        )

st.caption(
    "KPI values are computed from the active dataset. Model-based KPIs require a model "
    "trained on this exact dataset."
)

# ---------------------------------------------------------------- Main charts
section("Outcome and risk distribution", "Observed outcomes alongside current model estimates.")
col1, col2 = st.columns([1, 1.25])
with col1:
    fig, insight = eda.default_distribution(frame, target)
    plot(fig)
    st.caption(insight)
with col2:
    if risk_labels is not None:
        counts = risk_labels.value_counts().reindex(["Low", "Medium", "High"], fill_value=0)
        fig = go.Figure(
            go.Bar(
                x=counts.index,
                y=counts.values,
                marker_color=[COLORS["green"], COLORS["amber"], COLORS["red"]],
                text=[f"{v:,}" for v in counts.values],
                textposition="outside",
            )
        )
        eda.style_figure(fig, "Risk category distribution (model estimate)", 380)
        fig.update_yaxes(title_text="Borrowers")
        plot(fig)
        share = counts.get("High", 0) / max(len(frame), 1)
        st.caption(
            f"{share:.1%} of records are in the high-risk band using demonstration thresholds "
            "(Low <20%, Medium 20–50%, High ≥50%)."
        )
    else:
        st.info("Train a model on this dataset to see the predicted risk distribution.")

section("Exposure and repayment", "How amount and income relate to observed outcomes.")
col3, col4 = st.columns(2)
with col3:
    fig, insight = eda.loan_amount_vs_default(frame, target)
    if fig:
        plot(fig)
        st.caption(insight)
    else:
        st.info(insight)
with col4:
    fig, insight = eda.income_vs_default(frame, target)
    if fig:
        plot(fig)
        st.caption(insight)
    else:
        st.info(insight)

section("Portfolio and trend views", "Concentration by purpose and time where available.")
col5, col6 = st.columns(2)
with col5:
    fig, insight = eda.portfolio_overview(frame, target)
    if fig:
        plot(fig)
        st.caption(insight)
    else:
        st.info(insight)
with col6:
    fig, insight = eda.monthly_trend(frame, target)
    if fig:
        plot(fig)
        st.caption(insight)
    else:
        st.info(insight)

# ---------------------------------------------------------------- Model performance
section("Model performance overview", "Hold-out metrics from the most recent training run.")
if bundle:
    comparison = pd.DataFrame(bundle.get("results", []))
    if not comparison.empty:
        plot_df = comparison[["Model", "ROC-AUC", "F1-score", "Recall"]].copy()
        fig = go.Figure()
        for metric, color in (
            ("ROC-AUC", COLORS["navy"]),
            ("F1-score", COLORS["teal"]),
            ("Recall", COLORS["amber"]),
        ):
            fig.add_trace(
                go.Bar(
                    x=plot_df["Model"],
                    y=plot_df[metric],
                    name=metric,
                    marker_color=color,
                    hovertemplate=f"{metric}: %{{y:.3f}}<extra>%{{x}}</extra>",
                )
            )
        eda.style_figure(fig, "Comparison of leading models", 360)
        fig.update_layout(barmode="group")
        fig.update_yaxes(title_text="Score", range=[0, 1])
        plot(fig)
        st.caption(
            f"Selected model: **{bundle.get('model_name')}** · "
            f"trained on {bundle.get('train_rows', 0):,} rows · "
            f"tested on {bundle.get('test_rows', 0):,} rows · "
            f"source: {bundle.get('dataset_source')}."
        )
    if not matches:
        st.warning("The saved model was trained on a different dataset. Retrain to use it here.")
else:
    st.info("No trained model found. Visit **Model Training & Evaluation** to train one.")

# ---------------------------------------------------------------- Insights teaser
section("Key insights", "Automatically derived from the active dataset.")
insights = generate_insights(frame, target, bundle if matches else None, matches)
for item in insights[:3]:
    insight_card(
        item["title"], item["evidence"], item["interpretation"], item["recommendation"], item["tag"]
    )
st.page_link("pages/business_insights.py", label="View all business insights →")

st.markdown(
    "<div class='disclaimer'>Demonstration only. Model probabilities are estimates, not certainties. "
    "Risk thresholds are illustrative and are not approved lending rules.</div>",
    unsafe_allow_html=True,
)
