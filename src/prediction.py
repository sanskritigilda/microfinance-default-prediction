"""Probability-based borrower risk scoring and consumer-facing guidance."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import RISK_THRESHOLDS, friendly_name


def risk_category(probability: float, thresholds: dict[str, float] | None = None) -> str:
    """Map a default probability to a demonstration risk band."""
    limits = thresholds or RISK_THRESHOLDS
    if not 0 <= probability <= 1:
        raise ValueError("Default probability must be between 0 and 1.")
    if probability < limits["low_max"]:
        return "Low"
    if probability < limits["medium_max"]:
        return "Medium"
    return "High"


def confidence_indicator(probability: float) -> tuple[str, str]:
    """Heuristic confidence label based on distance from the decision boundary."""
    distance = abs(probability - 0.5)
    if distance >= 0.30:
        return "High", "Prediction is well away from the 50% decision boundary."
    if distance >= 0.15:
        return "Moderate", "Prediction is somewhat close to the decision boundary."
    return "Low", "Prediction is close to the decision boundary; treat it as uncertain."


def recommended_action(risk: str, probability: float) -> str:
    """Return a non-binding, demonstration-only action statement."""
    prob_text = f"{probability:.1%}"
    if risk == "Low":
        return (
            f"Estimated default risk is {prob_text}. Standard due diligence may be sufficient; "
            "confirm income and identity before approval."
        )
    if risk == "Medium":
        return (
            f"Estimated default risk is {prob_text}. Consider manual review, a smaller initial "
            "limit, or additional verification of repayment capacity."
        )
    return (
        f"Estimated default risk is {prob_text}. Recommend enhanced due diligence and human "
        "review before any lending decision; do not auto-reject on model output alone."
    )


def validate_input(row: pd.DataFrame, bundle: dict) -> None:
    """Ensure one input row contains every feature used during training."""
    missing = [c for c in bundle.get("feature_columns", []) if c not in row.columns]
    if missing:
        raise ValueError(f"Missing prediction features: {', '.join(missing)}")
    if len(row) != 1:
        raise ValueError("Exactly one borrower row is required for a prediction.")


def predict_row(bundle: dict, row: pd.DataFrame) -> dict:
    """Score one borrower and return probability, class, risk and guidance."""
    validate_input(row, bundle)
    pipeline = bundle["pipeline"]
    columns = bundle["feature_columns"]
    values = row[columns].copy()
    if hasattr(pipeline, "predict_proba"):
        probabilities = pipeline.predict_proba(values)
        classes = list(pipeline.classes_)
        if 1 not in classes:
            raise ValueError("The saved model does not provide a default class probability.")
        probability = float(probabilities[0, classes.index(1)])
    else:
        probability = float(pipeline.predict(values)[0])
    probability = float(np.clip(probability, 0.0, 1.0))
    thresholds = bundle.get("risk_thresholds", RISK_THRESHOLDS)
    risk = risk_category(probability, thresholds)
    confidence, confidence_note = confidence_indicator(probability)
    return {
        "probability": probability,
        "predicted_class": int(probability >= 0.5),
        "prediction_label": "Potential Default" if probability >= 0.5 else "Likely to Repay",
        "risk_category": risk,
        "confidence": confidence,
        "confidence_note": confidence_note,
        "recommended_action": recommended_action(risk, probability),
    }


def score_dataframe(bundle: dict, frame: pd.DataFrame) -> np.ndarray:
    """Score every row of a dataset with the saved pipeline."""
    columns = bundle.get("feature_columns", [])
    missing = [c for c in columns if c not in frame.columns]
    if missing:
        raise ValueError(f"Cannot score dataset; missing columns: {', '.join(missing)}")
    values = frame[columns].copy()
    if hasattr(bundle["pipeline"], "predict_proba"):
        probabilities = bundle["pipeline"].predict_proba(values)
        classes = list(bundle["pipeline"].classes_)
        if 1 not in classes:
            raise ValueError("Saved model does not expose the default class.")
        return np.asarray(probabilities[:, classes.index(1)], dtype=float)
    return np.asarray(bundle["pipeline"].predict(values), dtype=float)


def input_defaults(bundle: dict) -> dict[str, object]:
    """Build sensible default values for the prediction form from training data."""
    defaults: dict[str, object] = {}
    for col in bundle.get("feature_columns", []):
        info = bundle.get("feature_metadata", {}).get(col, {})
        if info.get("type") == "numeric":
            defaults[col] = float(info.get("median", 0))
        else:
            values = info.get("values", [])
            defaults[col] = values[0] if values else "Unknown"
    return defaults


def describe_value(column: str, value: object) -> str:
    """Format a feature value for display in explanation text."""
    if isinstance(value, float):
        return f"{value:,.2f}" if abs(value) < 100 else f"{value:,.0f}"
    if isinstance(value, (int, np.integer)):
        return f"{value:,}"
    return str(value)


def risk_factor_sentences(explanation: pd.DataFrame, top_n: int = 5) -> list[str]:
    """Turn a local explanation table into plain-language risk factor statements."""
    sentences: list[str] = []
    for _, row in explanation.head(top_n).iterrows():
        feature = friendly_name(str(row["feature"]))
        current = describe_value(str(row["feature"]), row["current_value"])
        reference = describe_value(str(row["feature"]), row["reference_value"])
        effect = "raises" if row["delta"] > 0 else "lowers"
        magnitude = abs(float(row["delta"])) * 100
        sentences.append(
            f"{feature} ({current}) {effect} the estimated default probability by about "
            f"{magnitude:.1f} percentage points versus a reference value of {reference}."
        )
    return sentences
