"""Session state bootstrap shared by all Streamlit pages."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from .config import DEFAULT_DATASET, MIN_ROWS
from .data_preprocessing import (
    clean_dataset,
    dataset_signature,
    detect_target,
    suggest_exclusions,
)
from .model_training import load_bundle, save_bundle

DEFAULT_SOURCE_LABEL = "UCI Statlog German Credit (public proxy dataset)"


def ensure_importable() -> None:
    """Make the project root importable when scripts are run directly."""
    root = str(Path(__file__).resolve().parents[1])
    if root not in sys.path:
        sys.path.insert(0, root)


def _prepare(frame: pd.DataFrame, target: str, excluded: list[str], source: str) -> dict[str, Any]:
    cleaned, report = clean_dataset(frame, target, excluded, min_rows=MIN_ROWS)
    return {
        "raw_df": frame,
        "cleaned_df": cleaned,
        "report": report,
        "target_col": report["target"],
        "excluded_cols": list(excluded),
        "dataset_source": source,
        "signature": dataset_signature(cleaned),
    }


def init_state() -> None:
    """Load the bundled dataset and saved model on first use of a session."""
    if "cleaned_df" not in st.session_state:
        frame = pd.read_csv(DEFAULT_DATASET)
        target = detect_target(frame) or "default"
        state = _prepare(frame, target, suggest_exclusions(frame), DEFAULT_SOURCE_LABEL)
        for key, value in state.items():
            st.session_state[key] = value
    if "bundle" not in st.session_state:
        st.session_state.bundle = load_bundle()
    st.session_state.setdefault("training_results", None)
    st.session_state.setdefault("last_prediction", None)


def apply_uploaded_dataset(uploaded: Any, target: str, excluded: list[str]) -> None:
    """Replace active data with a validated user upload."""
    if hasattr(uploaded, "seek"):
        uploaded.seek(0)
    frame = pd.read_csv(uploaded)
    state = _prepare(frame, target, excluded, f"Uploaded CSV: {getattr(uploaded, 'name', 'dataset.csv')}")
    for key, value in state.items():
        st.session_state[key] = value
    st.session_state.last_prediction = None


def reset_to_sample() -> None:
    """Restore the bundled public proxy dataset."""
    frame = pd.read_csv(DEFAULT_DATASET)
    target = detect_target(frame) or "default"
    state = _prepare(frame, target, suggest_exclusions(frame), DEFAULT_SOURCE_LABEL)
    for key, value in state.items():
        st.session_state[key] = value
    st.session_state.last_prediction = None


def register_training(bundle: dict[str, Any]) -> None:
    """Store and persist a freshly trained model bundle."""
    st.session_state.bundle = bundle
    st.session_state.training_results = pd.DataFrame(bundle.get("results", []))
    st.session_state.last_prediction = None
    save_bundle(bundle)


def model_matches_dataset() -> bool:
    """Check whether the current model was trained on the active dataset."""
    bundle = st.session_state.get("bundle")
    return bool(bundle and bundle.get("signature") == st.session_state.get("signature"))


def active_frame() -> pd.DataFrame:
    """Return the cleaned dataset used across the application."""
    return st.session_state["cleaned_df"]


def report() -> dict[str, Any]:
    """Return the cleaning report for the active dataset."""
    return st.session_state["report"]


def format_int(value: float) -> str:
    return f"{int(value):,}"


def format_pct(value: float) -> str:
    return f"{value * 100:.1f}%"
