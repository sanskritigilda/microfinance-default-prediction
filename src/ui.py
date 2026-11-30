"""Shared Streamlit UI components and styling."""

from __future__ import annotations

import html
from typing import Any

import pandas as pd
import streamlit as st

from .config import COLORS

NAV_ITEMS = [
    ("app.py", "Dashboard", "🏠"),
    ("pages/dataset_explorer.py", "Dataset Explorer", "🗂️"),
    ("pages/exploratory_analysis.py", "Exploratory Analysis", "📊"),
    ("pages/model_evaluation.py", "Model Training & Evaluation", "🤖"),
    ("pages/risk_prediction.py", "Loan Risk Prediction", "🎯"),
    ("pages/explainability.py", "Explainability", "🔍"),
    ("pages/business_insights.py", "Business Insights", "💡"),
    ("pages/prediction_history.py", "Prediction History", "🕘"),
    ("pages/about.py", "About Project", "ℹ️"),
]

CSS = f"""
<style>
  .block-container {{ padding-top: 1.6rem; padding-bottom: 3rem; max-width: 1500px; }}
  [data-testid="stSidebar"] {{ background: linear-gradient(180deg, {COLORS['navy_dark']} 0%, {COLORS['navy']} 100%); }}
  [data-testid="stSidebar"] * {{ color: #EAF4F7 !important; }}
  [data-testid="stSidebar"] .stPageLink a {{ color: #EAF4F7 !important; text-decoration: none; }}
  [data-testid="stSidebar"] .stPageLink a:hover {{ background: rgba(255,255,255,0.10); border-radius: 8px; }}
  .brand {{ font-size: 1.18rem; font-weight: 700; letter-spacing: -0.02em; margin-bottom: 0.15rem; }}
  .brand-sub {{ font-size: 0.75rem; color: #B8D7E3 !important; margin-bottom: 1.2rem; }}
  .hero {{
    background: linear-gradient(120deg, {COLORS['navy']} 0%, #155E7A 60%, {COLORS['teal']} 140%);
    color: white; padding: 1.4rem 1.6rem; border-radius: 16px; margin-bottom: 1.4rem;
    box-shadow: 0 10px 26px rgba(11,61,92,0.18);
  }}
  .hero h1 {{ color: white !important; margin: 0 0 .35rem 0; font-size: 1.85rem; }}
  .hero p {{ color: #DCEFF4 !important; margin: 0; font-size: .93rem; }}
  .kpi-card {{
    background: white; border: 1px solid #E5EBF1; border-radius: 14px; padding: 1.05rem 1.1rem;
    box-shadow: 0 4px 14px rgba(15,42,60,0.06); height: 100%;
  }}
  .kpi-label {{ color: {COLORS['grey']}; font-size: .78rem; font-weight: 600; text-transform: uppercase; letter-spacing: .04em; }}
  .kpi-value {{ color: {COLORS['navy']}; font-size: 1.6rem; font-weight: 700; margin-top: .35rem; line-height: 1.15; }}
  .kpi-note {{ color: {COLORS['grey']}; font-size: .75rem; margin-top: .35rem; }}
  .insight-card {{
    background: white; border: 1px solid #E5EBF1; border-left: 4px solid {COLORS['teal']};
    border-radius: 12px; padding: 1rem 1.1rem; margin-bottom: .85rem;
    box-shadow: 0 3px 10px rgba(15,42,60,0.05);
  }}
  .insight-title {{ color: {COLORS['navy']}; font-weight: 700; font-size: 1.02rem; margin-bottom: .45rem; }}
  .insight-body {{ font-size: .88rem; line-height: 1.55; color: #374151; }}
  .insight-body strong {{ color: {COLORS['navy']}; }}
  .tag {{
    display: inline-block; background: {COLORS['teal_light']}; color: #0B6E67; border-radius: 999px;
    padding: .12rem .55rem; font-size: .68rem; font-weight: 700; text-transform: uppercase;
    letter-spacing: .04em; margin-bottom: .55rem;
  }}
  .section-title {{ color: {COLORS['navy']}; font-size: 1.12rem; font-weight: 700; margin: 1.1rem 0 .2rem 0; }}
  .section-sub {{ color: {COLORS['grey']}; font-size: .84rem; margin-bottom: .8rem; }}
  .pill {{ display:inline-block; border-radius:999px; padding:.2rem .7rem; font-size:.78rem; font-weight:700; }}
  .pill-low {{ background:#E4F5EC; color:#1F6B45; }}
  .pill-medium {{ background:#FFF2D9; color:#8A5A00; }}
  .pill-high {{ background:#FCE8E6; color:#A32B20; }}
  .disclaimer {{ font-size:.78rem; color:{COLORS['grey']}; border-top:1px solid #E5EBF1; padding-top:.7rem; }}
</style>
"""


def inject_css() -> None:
    """Inject the application's CSS once per page render."""
    st.markdown(CSS, unsafe_allow_html=True)


def render_sidebar(dataset_note: str = "") -> None:
    """Render the branded custom navigation sidebar."""
    with st.sidebar:
        st.markdown('<div class="brand">RiskLens Microfinance</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="brand-sub">Loan default prediction & risk analytics</div>',
            unsafe_allow_html=True,
        )
        for path, label, icon in NAV_ITEMS:
            st.page_link(path, label=f"{icon}  {label}")
        st.divider()
        st.caption(dataset_note or "Dataset: bundled public proxy sample")
        st.caption("Demonstration tool · not a lending decision system")


def hero(title: str, subtitle: str) -> None:
    """Render the main page header."""
    st.markdown(
        f"<div class='hero'><h1>{html.escape(title)}</h1><p>{html.escape(subtitle)}</p></div>",
        unsafe_allow_html=True,
    )


def section(title: str, subtitle: str = "") -> None:
    """Render a section heading with optional subtitle."""
    st.markdown(f"<div class='section-title'>{html.escape(title)}</div>", unsafe_allow_html=True)
    if subtitle:
        st.markdown(f"<div class='section-sub'>{html.escape(subtitle)}</div>", unsafe_allow_html=True)


def kpi_card(label: str, value: str, note: str = "") -> None:
    """Render a single KPI card."""
    note_html = f"<div class='kpi-note'>{html.escape(note)}</div>" if note else ""
    st.markdown(
        f"<div class='kpi-card'><div class='kpi-label'>{html.escape(label)}</div>"
        f"<div class='kpi-value'>{html.escape(str(value))}</div>{note_html}</div>",
        unsafe_allow_html=True,
    )


def insight_card(
    title: str,
    evidence: str,
    interpretation: str,
    recommendation: str,
    tag: str = "Insight",
) -> None:
    """Render a business insight as a structured card."""
    st.markdown(
        "<div class='insight-card'>"
        f"<span class='tag'>{html.escape(tag)}</span>"
        f"<div class='insight-title'>{html.escape(title)}</div>"
        "<div class='insight-body'>"
        f"<strong>Evidence:</strong> {html.escape(evidence)}<br>"
        f"<strong>Interpretation:</strong> {html.escape(interpretation)}<br>"
        f"<strong>Recommendation:</strong> {html.escape(recommendation)}"
        "</div></div>",
        unsafe_allow_html=True,
    )


def risk_pill(risk: str) -> None:
    """Render a coloured risk category pill."""
    css_class = {"Low": "pill-low", "Medium": "pill-medium", "High": "pill-high"}.get(risk, "pill-low")
    st.markdown(
        f"<span class='pill {css_class}'>{html.escape(risk)} risk</span>", unsafe_allow_html=True
    )


def plot(figure: Any, **kwargs: Any) -> None:
    """Render a Plotly chart with full width across Streamlit versions."""
    try:
        st.plotly_chart(figure, width="stretch", **kwargs)
    except TypeError:
        st.plotly_chart(figure, use_container_width=True, **kwargs)


def table(frame: pd.DataFrame, **kwargs: Any) -> None:
    """Render a dataframe with full width across Streamlit versions."""
    try:
        st.dataframe(frame, width="stretch", **kwargs)
    except TypeError:
        st.dataframe(frame, use_container_width=True, **kwargs)
