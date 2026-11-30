"""Reusable model training, evaluation and artefact persistence."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any, Callable

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.class_weight import compute_sample_weight

from .config import (
    METRIC_KEYS,
    MODEL_METADATA_PATH,
    MODEL_PATH,
    PRIMARY_METRIC_OPTIONS,
    RANDOM_SEED,
    RISK_THRESHOLDS,
)
from .data_preprocessing import (
    DataValidationError,
    DerivedFeatureAdder,
    build_preprocessor,
    get_derived_columns,
)

try:  # Optional dependency - the app works without XGBoost.
    from xgboost import XGBClassifier

    XGBOOST_AVAILABLE = True
except Exception:  # pragma: no cover - depends on local environment
    XGBClassifier = None  # type: ignore[assignment]
    XGBOOST_AVAILABLE = False


def available_models() -> list[str]:
    names = ["Logistic Regression", "Decision Tree", "Random Forest", "Gradient Boosting"]
    if XGBOOST_AVAILABLE:
        names.append("XGBoost")
    return names


def build_estimator(
    name: str, balance_classes: bool, random_state: int, y_train: pd.Series | None = None
) -> Any:
    """Create an estimator with settings appropriate for imbalanced credit data."""
    weight = "balanced" if balance_classes else None
    if name == "Logistic Regression":
        return LogisticRegression(
            max_iter=2000, random_state=random_state, class_weight=weight, solver="lbfgs"
        )
    if name == "Decision Tree":
        return DecisionTreeClassifier(
            max_depth=6, min_samples_leaf=20, random_state=random_state, class_weight=weight
        )
    if name == "Random Forest":
        return RandomForestClassifier(
            n_estimators=250,
            max_depth=8,
            min_samples_leaf=8,
            random_state=random_state,
            class_weight=weight,
            n_jobs=-1,
        )
    if name == "Gradient Boosting":
        return GradientBoostingClassifier(
            n_estimators=150, learning_rate=0.08, max_depth=3, random_state=random_state
        )
    if name == "XGBoost" and XGBOOST_AVAILABLE:
        ratio = float((y_train == 0).sum() / max((y_train == 1).sum(), 1)) if balance_classes else 1.0
        return XGBClassifier(
            n_estimators=200,
            max_depth=4,
            learning_rate=0.08,
            subsample=0.9,
            colsample_bytree=0.9,
            scale_pos_weight=ratio,
            random_state=random_state,
            eval_metric="logloss",
            n_jobs=-1,
        )
    raise DataValidationError(f"Unknown or unavailable model: {name}")


def build_pipeline(
    estimator: Any,
    numeric_cols: list[str],
    categorical_cols: list[str],
    scale_numeric: bool,
    cap_outliers: bool,
) -> Pipeline:
    """Assemble derived features, preprocessing and the classifier in one pipeline."""
    return Pipeline(
        [
            ("derived", DerivedFeatureAdder()),
            (
                "prep",
                build_preprocessor(numeric_cols, categorical_cols, scale_numeric, cap_outliers),
            ),
            ("clf", estimator),
        ]
    )


def evaluate_model(pipeline: Pipeline, X_test: pd.DataFrame, y_test: pd.Series) -> dict[str, Any]:
    """Compute classification metrics without touching training data."""
    y_pred = pipeline.predict(X_test)
    probability = None
    if hasattr(pipeline, "predict_proba"):
        probabilities = pipeline.predict_proba(X_test)
        classes = list(pipeline.classes_)
        if 1 in classes:
            probability = probabilities[:, classes.index(1)]

    metrics: dict[str, Any] = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, zero_division=0)),
        "f1": float(f1_score(y_test, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, probability)) if probability is not None else None,
    }
    matrix = confusion_matrix(y_test, y_pred, labels=[0, 1])
    metrics["confusion_matrix"] = matrix.tolist()
    metrics["tn"], metrics["fp"], metrics["fn"], metrics["tp"] = (
        int(matrix[0, 0]), int(matrix[0, 1]), int(matrix[1, 0]), int(matrix[1, 1])
    )
    metrics["classification_report"] = classification_report(
        y_test, y_pred, target_names=["Repaid", "Default"], zero_division=0, output_dict=True
    )
    metrics["y_true"] = np.asarray(y_test)
    metrics["y_pred"] = np.asarray(y_pred)
    metrics["y_probability"] = probability
    return metrics


def feature_metadata(X_train: pd.DataFrame, target: str | None = None) -> dict[str, dict[str, Any]]:
    """Store training-only ranges/categories for prediction form defaults."""
    metadata: dict[str, dict[str, Any]] = {}
    for col in X_train.columns:
        series = X_train[col]
        numeric = pd.to_numeric(series, errors="coerce")
        if numeric.notna().mean() >= 0.9:
            metadata[col] = {
                "type": "numeric",
                "min": float(np.nanmin(numeric)),
                "max": float(np.nanmax(numeric)),
                "median": float(np.nanmedian(numeric)),
            }
        else:
            values = series.dropna().astype(str).unique().tolist()
            metadata[col] = {"type": "categorical", "values": sorted(values)[:100]}
    return metadata


def select_best(results: pd.DataFrame, primary_metric: str) -> str:
    """Select the leading model, falling back when ROC-AUC is unavailable."""
    display_columns = {
        "accuracy": "Accuracy",
        "precision": "Precision",
        "recall": "Recall",
        "f1": "F1-score",
        "roc_auc": "ROC-AUC",
    }
    wanted = METRIC_KEYS.get(primary_metric, "roc_auc")
    preferred = [wanted] + [key for key in ("roc_auc", "f1", "accuracy") if key != wanted]
    for key in preferred:
        column = display_columns.get(key, key)
        if column in results.columns and results[column].notna().any():
            return str(results.loc[results[column].idxmax(), "Model"])
    raise DataValidationError("No usable evaluation metric was produced.")


def train_models(
    frame: pd.DataFrame,
    report: dict[str, Any],
    selected_models: list[str],
    test_size: float = 0.20,
    random_state: int = RANDOM_SEED,
    primary_metric: str = "ROC-AUC",
    balance_classes: bool = True,
    cap_outliers: bool = False,
    scale_numeric: bool = False,
    signature: str = "",
    dataset_source: str = "sample",
    progress: Callable[[float], None] | None = None,
) -> dict[str, Any]:
    """Train selected models on a stratified split and return a complete bundle."""
    if primary_metric not in PRIMARY_METRIC_OPTIONS:
        raise DataValidationError(f"Unsupported primary metric: {primary_metric}")
    if not selected_models:
        raise DataValidationError("Select at least one model to train.")
    unknown = [m for m in selected_models if m not in available_models()]
    if unknown:
        raise DataValidationError(f"Unavailable models selected: {', '.join(unknown)}")
    if not 0.05 <= test_size <= 0.5:
        raise DataValidationError("Test size must be between 5% and 50%.")

    target = report["target"]
    numeric_cols = list(report["numeric_columns"])
    categorical_cols = list(report["categorical_columns"])
    derived_cols = get_derived_columns(list(frame.columns))
    all_numeric = numeric_cols + [c for c in derived_cols if c not in numeric_cols]
    # feature_columns are the values a user must supply; derived columns are
    # created inside the pipeline and are therefore not part of the input form.
    feature_cols = numeric_cols + categorical_cols
    if not feature_cols:
        raise DataValidationError("No usable feature columns remain after exclusions.")

    X = frame[feature_cols].copy()
    y = frame[target].astype(int).copy()
    if y.value_counts().min() < 2:
        raise DataValidationError("Each target class needs at least two rows for a stratified split.")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    rows: list[dict[str, Any]] = []
    fitted: dict[str, Pipeline] = {}
    total = len(selected_models)
    for index, name in enumerate(selected_models, start=1):
        estimator = build_estimator(name, balance_classes, random_state, y_train)
        scale = scale_numeric or name == "Logistic Regression"
        pipeline = build_pipeline(estimator, all_numeric, categorical_cols, scale, cap_outliers)
        if balance_classes and name == "Gradient Boosting":
            weights = compute_sample_weight("balanced", y_train)
            pipeline.fit(X_train, y_train, clf__sample_weight=weights)
        else:
            pipeline.fit(X_train, y_train)
        metrics = evaluate_model(pipeline, X_test, y_test)
        fitted[name] = pipeline
        rows.append(
            {
                "Model": name,
                "Accuracy": metrics["accuracy"],
                "Precision": metrics["precision"],
                "Recall": metrics["recall"],
                "F1-score": metrics["f1"],
                "ROC-AUC": metrics["roc_auc"],
                "TN": metrics["tn"],
                "FP": metrics["fp"],
                "FN": metrics["fn"],
                "TP": metrics["tp"],
            }
        )
        if progress:
            progress(index / total)

    results = pd.DataFrame(rows).sort_values("ROC-AUC", ascending=False, na_position="last")
    best_name = select_best(results, primary_metric)
    baseline = build_pipeline(
        DummyClassifier(strategy="prior"), all_numeric, categorical_cols, False, False
    )
    baseline.fit(X_train, y_train)
    baseline_metrics = evaluate_model(baseline, X_test, y_test)
    best_eval = evaluate_model(fitted[best_name], X_test, y_test)
    best_scaled = scale_numeric or best_name == "Logistic Regression"

    bundle: dict[str, Any] = {
        "pipeline": fitted[best_name],
        "all_pipelines": fitted,
        "model_name": best_name,
        "primary_metric": primary_metric,
        "target": target,
        "feature_columns": feature_cols,
        "derived_columns": derived_cols,
        "numeric_columns": all_numeric,
        "categorical_columns": categorical_cols,
        "feature_metadata": feature_metadata(X_train),
        "results": results.to_dict(orient="records"),
        "best_metrics": {
            k: v for k, v in best_eval.items()
            if k in ("accuracy", "precision", "recall", "f1", "roc_auc", "tn", "fp", "fn", "tp")
        },
        "baseline_metrics": {
            k: v for k, v in baseline_metrics.items()
            if k in ("accuracy", "precision", "recall", "f1", "roc_auc")
        },
        "confusion_matrix": best_eval["confusion_matrix"],
        "classification_report": best_eval["classification_report"],
        "risk_thresholds": dict(RISK_THRESHOLDS),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "random_state": random_state,
        "test_size": test_size,
        "balance_classes": balance_classes,
        "cap_outliers": cap_outliers,
        "scale_numeric": best_scaled,
        "signature": signature,
        "dataset_source": dataset_source,
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "target_mapping": report.get("target_mapping", {}),
    }
    return bundle


def save_bundle(bundle: dict[str, Any], path: str | None = None) -> tuple[Any, Any]:
    """Persist the full pipeline and a JSON-readable metadata summary."""
    from pathlib import Path

    model_path = MODEL_PATH if path is None else Path(path)
    metadata_path = MODEL_METADATA_PATH if path is None else model_path.with_name("bundle_metadata.json")
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, model_path)
    summary = {k: v for k, v in bundle.items() if k not in ("pipeline", "all_pipelines")}
    with metadata_path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, default=str)
    return model_path, metadata_path


def load_bundle(path: str | None = None) -> dict[str, Any] | None:
    """Load a saved bundle, returning None when no valid artefact exists."""
    from pathlib import Path

    model_path = MODEL_PATH if path is None else Path(path)
    if not model_path.exists():
        return None
    try:
        bundle = joblib.load(model_path)
    except Exception:
        return None
    return bundle if isinstance(bundle, dict) and "pipeline" in bundle else None


def results_to_dataframe(bundle: dict[str, Any]) -> pd.DataFrame:
    """Return the model comparison table from a bundle."""
    return pd.DataFrame(bundle.get("results", []))
