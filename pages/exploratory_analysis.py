"""Interactive exploratory data analysis with data-derived captions."""

from __future__ import annotations

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import streamlit as st

from src import eda
from src.common import active_frame, init_state, report
from src.ui import hero, inject_css, plot, render_sidebar, section

inject_css()
init_state()
render_sidebar(f"Active: {st.session_state['dataset_source']}")

frame = active_frame()
meta = report()
target = meta["target"]


def show(result, columns: int = 1) -> None:
    """Render a (figure, insight) pair or an informational message."""
    fig, insight = result
    if fig is not None:
        plot(fig)
        st.caption(insight)
    else:
        st.info(insight)


hero(
    "Exploratory Data Analysis",
    "Interactive views of outcomes, borrower segments, loan terms and portfolio structure.",
)

section("1. Outcome distribution", "Observed repayment versus default in the active dataset.")
show(eda.default_distribution(frame, target))

section("2. Loan amount and income", "Distributions are overlaid by observed outcome.")
amount_col = next((c for c in frame.columns if "loan_amount" in c or "credit_amount" in c), None)
income_col = next((c for c in frame.columns if "income" in c), None)
col1, col2 = st.columns(2)
with col1:
    show(eda.loan_amount_vs_default(frame, target))
with col2:
    show(eda.income_vs_default(frame, target) if income_col else eda.numeric_distribution(frame, "income", target))

section("3. Default rate by borrower and loan categories", "Groups with fewer than 10 records are suppressed.")
employment_col = next(
    (c for c in frame.columns if "employment" in c or "job_skill" in c or "occupation" in c), None
)
purpose_col = next((c for c in frame.columns if "purpose" in c), None)
col3, col4 = st.columns(2)
with col3:
    show(
        eda.rate_by_category(frame, employment_col, target, "Default rate by employment category")
        if employment_col
        else (None, "No employment field is available in this dataset.")
    )
with col4:
    show(
        eda.rate_by_category(frame, purpose_col, target, "Default rate by loan purpose")
        if purpose_col
        else (None, "No loan purpose field is available in this dataset.")
    )

section("4. Amount and income bands", "Quintile bands keep segment sizes comparable.")
col5, col6 = st.columns(2)
with col5:
    show(
        eda.rate_by_bands(frame, amount_col, target, title="Default rate by loan amount range")
        if amount_col
        else (None, "No loan amount field is available in this dataset.")
    )
with col6:
    show(
        eda.rate_by_bands(frame, income_col, target, title="Default rate by income range")
        if income_col
        else (None, "No income field is available in this dataset.")
    )

section("5. Age, repayment history and loan term")
col7, col8 = st.columns(2)
with col7:
    show(eda.age_group_analysis(frame, target))
with col8:
    show(eda.repayment_history_analysis(frame, target))
col9, col10 = st.columns(2)
with col9:
    show(eda.loan_term_analysis(frame, target))
with col10:
    show(eda.region_analysis(frame, target))

section("6. Correlation structure", "Numeric relationships only; correlation is not causation.")
show(eda.correlation_heatmap(frame, target))

section("7. Portfolio and time trends")
col11, col12 = st.columns(2)
with col11:
    show(eda.portfolio_overview(frame, target))
with col12:
    show(eda.monthly_trend(frame, target))

st.markdown(
    "<div class='disclaimer'>All insights shown here are computed from the active dataset. "
    "Charts are descriptive, not causal evidence.</div>",
    unsafe_allow_html=True,
)
