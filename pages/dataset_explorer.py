"""Dataset upload, validation, cleaning report and preview."""

from __future__ import annotations

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src import eda
from src.common import (
    active_frame,
    apply_uploaded_dataset,
    init_state,
    report,
    reset_to_sample,
)
from src.config import MIN_ROWS
from src.data_preprocessing import DataValidationError, detect_target, suggest_exclusions
from src.ui import hero, inject_css, plot, render_sidebar, section, table

inject_css()
init_state()
render_sidebar(f"Active: {st.session_state['dataset_source']}")

hero(
    "Dataset Explorer",
    "Load a CSV, choose the target and review exactly how the data is validated and cleaned.",
)

st.info(
    f"Minimum {MIN_ROWS} rows and a binary target are required. Identifier-like columns are "
    "suggested for exclusion and are never used as model inputs."
)

uploaded = st.file_uploader("Upload a CSV dataset", type=["csv"], accept_multiple_files=False)
uploaded_frame: pd.DataFrame | None = None
if uploaded is not None:
    try:
        uploaded.seek(0)
        uploaded_frame = pd.read_csv(uploaded)
        st.success(f"Read {len(uploaded_frame):,} rows × {uploaded_frame.shape[1]} columns from {uploaded.name}.")
    except Exception as exc:
        st.error(f"Invalid CSV: {exc}")
        uploaded_frame = None

if uploaded_frame is not None:
    with st.expander("Configure uploaded dataset", expanded=True):
        guess = detect_target(uploaded_frame)
        target_index = list(uploaded_frame.columns).index(guess) if guess in uploaded_frame.columns else 0
        target_col = st.selectbox(
            "Target column (1 must mean default / bad credit)",
            options=list(uploaded_frame.columns),
            index=target_index,
        )
        excluded = st.multiselect(
            "Columns to exclude (IDs, free text, direct leakage)",
            options=[c for c in uploaded_frame.columns if c != target_col],
            default=[c for c in suggest_exclusions(uploaded_frame) if c != target_col],
        )
        if st.button("Apply uploaded dataset", type="primary"):
            try:
                uploaded.seek(0)
                apply_uploaded_dataset(uploaded, target_col, excluded)
                st.success("Dataset applied. All pages now use this cleaned dataset.")
                st.rerun()
            except DataValidationError as exc:
                st.error(str(exc))
            except Exception as exc:
                st.error(f"Could not process the dataset: {exc}")

st.divider()
frame = active_frame()
quality = report()
target = quality["target"]

action_col1, action_col2 = st.columns([1, 4])
with action_col1:
    if st.button("Reset to bundled sample dataset"):
        reset_to_sample()
        st.success("Restored the bundled public proxy dataset.")
        st.rerun()
with action_col2:
    st.download_button(
        "Download cleaned dataset (CSV)",
        data=frame.to_csv(index=False).encode("utf-8"),
        file_name="cleaned_microfinance_dataset.csv",
        mime="text/csv",
    )

section("Dataset summary", "Figures update from the currently active dataset.")
col1, col2, col3, col4 = st.columns(4)
col1.metric("Original rows", f"{quality['original_rows']:,}")
col2.metric("Cleaned rows", f"{quality['cleaned_rows']:,}")
col3.metric("Duplicate rows removed", f"{quality['duplicate_rows']:,}")
col4.metric("Invalid target rows removed", f"{quality['invalid_target_rows']:,}")

tab1, tab2, tab3, tab4 = st.tabs(
    ["Preview", "Missing values", "Feature types", "Class distribution"]
)
with tab1:
    st.caption("Cleaned data used by the rest of the application.")
    table(frame.head(200), height=420)
    st.caption(f"Showing up to 200 of {len(frame):,} cleaned rows.")
with tab2:
    before = pd.Series(quality["missing_before"], name="Before cleaning")
    after = pd.Series(quality["missing_after"], name="After structural cleaning")
    missing = pd.concat([before, after], axis=1).fillna(0).astype(int)
    if missing.empty:
        st.success("No missing values were detected in the active dataset.")
    else:
        table(missing)
        st.caption(
            "Missing values intentionally remain for the model pipeline: imputation statistics "
            "are learned on training data only."
        )
with tab3:
    types = pd.DataFrame(
        [
            {"Column": col, "Type": kind, "Non-null": int(frame[col].notna().sum())}
            for col, kind in quality["feature_types"].items()
        ]
    )
    table(types, hide_index=True)
with tab4:
    fig, insight = eda.default_distribution(frame, target)
    plot(fig)
    st.caption(insight)
    st.caption(f"Target encoding note: {quality['target_note']}")

section("Data quality notes", "Checks performed during structural cleaning.")
if quality["inconsistent_values"]:
    for note in quality["inconsistent_values"]:
        st.warning(note)
else:
    st.success("No inconsistent numeric values flagged by the automated checks.")
st.caption(
    "Excluded columns: "
    + (", ".join(quality["excluded_columns"]) if quality["excluded_columns"] else "none")
)
