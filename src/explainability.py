"""Model explanation helpers.

Global explanations use native model coefficients/importances. Local
explanations use a model-agnostic one-at-a-time sensitivity analysis: each
input is moved to a training-derived reference value and the change in
estimated default probability is measured. These describe model influence,
not causal effects.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import friendly_name


def shap_is_available() -> bool:
    """Report whether SHAP is installed without importing it eagerly."""
    try:
        import shap  # noqa: F401

        return True
    except Exception:
        return False


def transformed_feature_names(bundle: dict) -> list[str]:
    """Return names of columns after the preprocessing step."""
    try:
        names = bundle["pipeline"].named_steps["prep"].get_feature_names_out()
        return [str(n) for n in names]
    except Exception:
        return [f"feature_{i}" for i in range(len(bundle.get("numeric_columns", [])))]


def global_feature_importance(bundle: dict, top_n: int = 15) -> pd.DataFrame:
    """Return signed coefficients or absolute feature importances for the best model."""
    estimator = bundle["pipeline"].named_steps["clf"]
    names = transformed_feature_names(bundle)

    if hasattr(estimator, "coef_"):
        values = np.asarray(estimator.coef_).ravel()
        kind = "Signed coefficient"
    elif hasattr(estimator, "feature_importances_"):
        values = np.asarray(estimator.feature_importances_).ravel()
        kind = "Importance (magnitude)"
    else:
        return pd.DataFrame(columns=["feature", "value", "abs_value", "direction", "kind"])

    if len(values) != len(names):
        names = [f"feature_{i}" for i in range(len(values))]
    frame = pd.DataFrame(
        {
            "feature": [friendly_name(name) for name in names],
            "raw_feature": names,
            "value": values,
            "abs_value": np.abs(values),
            "direction": np.where(values > 0, "Raises risk score", "Lowers risk score"),
            "kind": kind,
        }
    )
    return frame.sort_values("abs_value", ascending=False).head(top_n).reset_index(drop=True)


def reference_values(bundle: dict, row: pd.DataFrame | None = None) -> dict[str, object]:
    """Training-derived reference values used for local perturbation.

    When a field already equals the usual reference (median or first category),
    a contrasting training-derived value is selected so the sensitivity result
    is informative instead of a trivial zero change.
    """
    references: dict[str, object] = {}
    current = row.iloc[0].to_dict() if row is not None and len(row) else {}
    for col in bundle.get("feature_columns", []):
        info = bundle.get("feature_metadata", {}).get(col, {})
        if info.get("type") == "numeric":
            median = float(info.get("median", 0))
            observed = current.get(col)
            if observed is not None and np.isclose(float(observed), median, rtol=0, atol=1e-9):
                lo = float(info.get("min", median))
                hi = float(info.get("max", median))
                if hi > lo:
                    if observed <= median:
                        candidate = lo + 0.25 * (hi - lo)
                        if np.isclose(candidate, float(observed)):
                            candidate = hi
                    else:
                        candidate = lo + 0.75 * (hi - lo)
                        if np.isclose(candidate, float(observed)):
                            candidate = lo
                    median = float(candidate)
            references[col] = median
        else:
            values = info.get("values", [])
            reference = values[0] if values else "Unknown"
            observed = current.get(col)
            if observed is not None and observed == reference and len(values) > 1:
                reference = values[1]
            references[col] = reference
    return references


def local_explanation(bundle: dict, row: pd.DataFrame, top_n: int = 10) -> pd.DataFrame:
    """Measure how much each feature moves the probability away from this row."""
    pipeline = bundle["pipeline"]
    columns = list(bundle.get("feature_columns", []))
    if len(row) != 1:
        raise ValueError("Local explanations require exactly one borrower row.")
    base_input = row[columns].copy()
    probability = pipeline.predict_proba(base_input)[:, list(pipeline.classes_).index(1)][0]
    references = reference_values(bundle, base_input)

    records = []
    for col in columns:
        altered = base_input.copy()
        reference = references.get(col, altered.iloc[0][col])
        if isinstance(reference, float) and pd.api.types.is_integer_dtype(altered[col]):
            altered[col] = altered[col].astype(float)
        altered[col] = reference
        try:
            altered_probability = pipeline.predict_proba(altered)[:, list(pipeline.classes_).index(1)][0]
        except Exception:
            continue
        delta = float(altered_probability - probability)
        records.append(
            {
                "feature": col,
                "current_value": base_input.iloc[0][col],
                "reference_value": references.get(col, base_input.iloc[0][col]),
                "delta": delta,
                "abs_delta": abs(delta),
                "effect": "Increases risk" if delta > 0 else "Decreases risk",
            }
        )

    result = pd.DataFrame(records).sort_values("abs_delta", ascending=False)
    return result.head(top_n).reset_index(drop=True)


def shap_global_importance(bundle: dict, frame: pd.DataFrame, sample_size: int = 200) -> pd.DataFrame | None:
    """Optional SHAP path; returns None when SHAP is unavailable or incompatible."""
    if not shap_is_available():
        return None
    try:
        import shap

        pipeline = bundle["pipeline"]
        columns = bundle.get("feature_columns", [])
        sample = frame[columns].dropna().head(sample_size)
        prepared = pipeline.named_steps["derived"].transform(sample)
        transformed = pipeline.named_steps["prep"].transform(prepared)
        estimator = pipeline.named_steps["clf"]
        try:
            explainer = shap.TreeExplainer(estimator)
            values = explainer.shap_values(transformed)
        except Exception:
            explainer = shap.LinearExplainer(estimator, transformed)
            values = explainer.shap_values(transformed)
        if isinstance(values, list):
            values = values[1] if len(values) > 1 else values[0]
        mean_abs = np.abs(np.asarray(values)).mean(axis=0)
        names = transformed_feature_names(bundle)
        if len(names) != len(mean_abs):
            return None
        return (
            pd.DataFrame(
                {
                    "feature": [friendly_name(n) for n in names],
                    "value": mean_abs,
                    "abs_value": mean_abs,
                    "direction": "SHAP mean |value|",
                    "kind": "SHAP",
                }
            )
            .sort_values("abs_value", ascending=False)
            .head(15)
            .reset_index(drop=True)
        )
    except Exception:
        return None
