"""Train, compare and evaluate classification models."""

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
    init_state,
    model_matches_dataset,
    register_training,
    report,
)
from src.config import COLORS, PRIMARY_METRIC_OPTIONS, RANDOM_SEED
from src.data_preprocessing import DataValidationError
from src.model_training import XGBOOST_AVAILABLE, available_models, train_models
from src.ui import hero, inject_css, plot, render_sidebar, section, table

inject_css()
init_state()
render_sidebar(f"Active: {st.session_state['dataset_source']}")

frame = active_frame()
quality = report()
bundle = st.session_state.get("bundle")

hero(
    "Model Training & Evaluation",
    "Compare leakage-safe pipelines on a stratified hold-out set and select the best model.",
)

if not XGBOOST_AVAILABLE:
    st.caption("XGBoost is not installed in this environment, so it is excluded from training.")

with st.expander("Training configuration", expanded=not bool(bundle)):
    defaults = available_models()
    selected = st.multiselect(
        "Models to train",
        options=defaults,
        default=defaults,
        help="At least one model is required.",
    )
    cfg1, cfg2, cfg3 = st.columns(3)
    with cfg1:
        test_size = st.slider("Hold-out test share", 0.10, 0.40, 0.20, 0.05)
        primary_metric = st.selectbox("Select best model by", PRIMARY_METRIC_OPTIONS, index=0)
    with cfg2:
        balance_classes = st.checkbox(
            "Balance classes (class weights / sample weights)", value=True
        )
        cap_outliers = st.checkbox("Clip numeric outliers to 1st–99th percentile", value=False)
    with cfg3:
        seed = st.number_input("Random seed", 0, 9999, RANDOM_SEED, step=1)
        scale_numeric = st.checkbox("Scale all numeric features", value=False)

    train_button = st.button("Train and evaluate models", type="primary")
    if train_button:
        if not selected:
            st.error("Select at least one model.")
        else:
            progress = st.progress(0.0, text="Training models…")
            try:
                new_bundle = train_models(
                    frame=frame,
                    report=quality,
                    selected_models=selected,
                    test_size=float(test_size),
                    random_state=int(seed),
                    primary_metric=primary_metric,
                    balance_classes=balance_classes,
                    cap_outliers=cap_outliers,
                    scale_numeric=scale_numeric,
                    signature=st.session_state["signature"],
                    dataset_source=st.session_state["dataset_source"],
                    progress=lambda value: progress.progress(value, text=f"Trained {value:.0%}"),
                )
                register_training(new_bundle)
                progress.progress(1.0, text="Complete")
                st.success(
                    f"Training complete. Selected model: **{new_bundle['model_name']}** "
                    f"using {primary_metric}."
                )
                st.rerun()
            except DataValidationError as exc:
                st.error(str(exc))
            except Exception as exc:
                st.error(f"Training failed: {exc}")

section("Model comparison", "Metrics are calculated on the untouched hold-out set.")
if bundle:
    results = pd.DataFrame(bundle.get("results", []))
    if not results.empty:
        display = results.copy()
        for col in ["Accuracy", "Precision", "Recall", "F1-score", "ROC-AUC"]:
            if col in display.columns:
                display[col] = display[col].map(lambda v: "—" if pd.isna(v) else f"{v:.3f}")
        table(display, hide_index=True)
        st.download_button(
            "Download comparison CSV",
            data=results.to_csv(index=False).encode("utf-8"),
            file_name="model_comparison.csv",
            mime="text/csv",
        )

        fig = go.Figure()
        for metric, color in (
            ("ROC-AUC", COLORS["navy"]),
            ("F1-score", COLORS["teal"]),
            ("Recall", COLORS["amber"]),
            ("Accuracy", "#7C6BB7"),
        ):
            if metric in results.columns:
                fig.add_trace(
                    go.Bar(
                        x=results["Model"],
                        y=results[metric],
                        name=metric,
                        marker_color=color,
                        hovertemplate=f"{metric}: %{{y:.3f}}<extra>%{{x}}</extra>",
                    )
                )
        eda.style_figure(fig, "Hold-out metric comparison", 420)
        fig.update_layout(barmode="group")
        fig.update_yaxes(title_text="Score", range=[0, 1])
        plot(fig)

        st.caption(
            "For financial risk, recall on the default class and ROC-AUC matter more than raw "
            "accuracy when missing a risky borrower is costly."
        )

        col_a, col_b = st.columns([1, 1.3])
        with col_a:
            chosen = st.selectbox(
                "Inspect confusion matrix for", results["Model"].tolist(), index=0
            )
            row = results.loc[results["Model"] == chosen].iloc[0]
            matrix = [[int(row["TN"]), int(row["FP"])], [int(row["FN"]), int(row["TP"])]]
            heat = go.Figure(
                go.Heatmap(
                    z=matrix,
                    x=["Predicted Repaid", "Predicted Default"],
                    y=["Actual Repaid", "Actual Default"],
                    colorscale="Blues",
                    text=[[str(v) for v in line] for line in matrix],
                    texttemplate="%{text}",
                    showscale=False,
                )
            )
            eda.style_figure(heat, f"Confusion matrix · {chosen}", 360)
            plot(heat)
        with col_b:
            st.markdown("**Selected model details**")
            st.write(
                {
                    "Selected by": bundle.get("primary_metric"),
                    "Best model": bundle.get("model_name"),
                    "Train rows": bundle.get("train_rows"),
                    "Test rows": bundle.get("test_rows"),
                    "Class balancing": bundle.get("balance_classes"),
                    "Outlier clipping": bundle.get("cap_outliers"),
                    "Seed": bundle.get("random_state"),
                }
            )
            baseline = bundle.get("baseline_metrics", {})
            st.caption(
                "Majority-class baseline — accuracy "
                f"{baseline.get('accuracy', float('nan')):.3f}, ROC-AUC "
                f"{baseline.get('roc_auc', float('nan')):.3f}."
            )
            st.markdown("**Classification report (selected model)**")
            report_df = pd.DataFrame(bundle.get("classification_report", {})).T
            table(report_df.round(3))

    if not model_matches_dataset():
        st.warning(
            "This model was trained on a different dataset. Retrain on the current dataset "
            "before using it for portfolio scoring or individual predictions."
        )
else:
    st.info("No model has been trained yet. Configure the options above and train the models.")

section("Leakage controls", "What the pipeline guarantees.")
st.markdown(
    """
- Identifier-like columns are excluded before training.
- Train/test split is stratified and uses a fixed seed for reproducibility.
- Imputation, encoding, scaling and outlier clipping are fitted on training data only.
- The hold-out set is used only for reported metrics.
- Class balancing is applied through training-only weights, never by duplicating test rows.
"""
)
