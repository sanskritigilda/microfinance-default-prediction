"""Automated, data-backed business insights and recommendations."""

from __future__ import annotations

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
import streamlit as st

from src.business_insights import generate_insights
from src.common import active_frame, init_state, model_matches_dataset, report
from src.ui import hero, inject_css, insight_card, render_sidebar, section

inject_css()
init_state()
render_sidebar(f"Active: {st.session_state['dataset_source']}")

frame = active_frame()
quality = report()
bundle = st.session_state.get("bundle")
matches = model_matches_dataset()

hero(
    "Business Insights",
    "Findings and recommendations generated only from the active dataset and current model.",
)

insights = generate_insights(frame, quality["target"], bundle if matches else None, matches)
if not insights:
    st.info("This dataset does not contain enough fields to generate automated insights.")
    st.stop()

summary_col1, summary_col2, summary_col3 = st.columns(3)
summary_col1.metric("Insights generated", len(insights))
summary_col2.metric("Records analysed", f"{len(frame):,}")
summary_col3.metric("Observed default rate", f"{frame[quality['target']].mean():.1%}")

tag_options = ["All"] + sorted({item["tag"] for item in insights})
tag = st.selectbox("Filter by theme", tag_options)
filtered = insights if tag == "All" else [item for item in insights if item["tag"] == tag]

section("Findings", "Each card separates evidence, interpretation and a cautious recommendation.")
for item in filtered:
    insight_card(
        item["title"], item["evidence"], item["interpretation"], item["recommendation"], item["tag"]
    )

section("Export", "Download all findings for reporting.")
export = pd.DataFrame(insights)
st.download_button(
    "Download insights (CSV)",
    data=export.to_csv(index=False).encode("utf-8"),
    file_name="business_insights.csv",
    mime="text/csv",
)

st.markdown(
    "<div class='disclaimer'>Recommendations are descriptive decision support, not causal claims "
    "or approved credit policy. Validate findings on out-of-time data before changing lending practice.</div>",
    unsafe_allow_html=True,
)
