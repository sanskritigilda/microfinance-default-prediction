"""Search, filter and export stored predictions from SQLite."""

from __future__ import annotations

from datetime import date
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
import streamlit as st

from src.common import init_state
from src.database import delete_prediction, fetch_predictions, history_to_csv, init_db
from src.ui import hero, inject_css, render_sidebar, section, table

inject_css()
init_state()
render_sidebar(f"Active: {st.session_state['dataset_source']}")

hero(
    "Prediction History",
    "Review scored borrower profiles, their model estimates and the inputs used.",
)

init_db()
all_rows = fetch_predictions()

filter_col1, filter_col2, filter_col3 = st.columns(3)
with filter_col1:
    risk = st.selectbox("Risk category", ["All", "Low", "Medium", "High"])
with filter_col2:
    model_options = ["All"] + sorted(all_rows["model_name"].dropna().unique().tolist()) if not all_rows.empty else ["All"]
    model = st.selectbox("Model", model_options)
with filter_col3:
    query = st.text_input("Borrower reference contains", "")

date_col1, date_col2 = st.columns(2)
with date_col1:
    start = st.date_input("From date", value=None)
with date_col2:
    end = st.date_input("To date", value=None)

rows = fetch_predictions(
    risk=risk,
    model=model,
    borrower_query=query,
    start_date=start.isoformat() if isinstance(start, date) else None,
    end_date=end.isoformat() if isinstance(end, date) else None,
)

section("Stored predictions", f"{len(rows)} matching record(s).")
if rows.empty:
    st.info("No predictions match these filters. Make a prediction on the Loan Risk Prediction page.")
else:
    shown = rows.drop(columns=["inputs_json"])
    shown["default_probability"] = shown["default_probability"].map(lambda v: f"{v:.1%}")
    table(shown, hide_index=True, height=420)

    st.download_button(
        "Export filtered history (CSV)",
        data=history_to_csv(rows),
        file_name="prediction_history.csv",
        mime="text/csv",
    )

    with st.expander("Inspect stored inputs"):
        selected_id = st.selectbox("Prediction ID", rows["id"].tolist())
        selected = rows.loc[rows["id"] == selected_id].iloc[0]
        st.json(selected["inputs_json"])
        if st.button("Delete this record"):
            delete_prediction(int(selected_id))
            st.warning("Record deleted.")
            st.rerun()

st.markdown(
    "<div class='disclaimer'>Predictions are demonstration estimates stored locally in SQLite. "
    "No real borrower data is bundled with this project.</div>",
    unsafe_allow_html=True,
)
