"""Data loading, validation, cleaning and leakage-safe preprocessing utilities.

The cleaning step performed here is structural only (duplicate removal, target
normalisation, whitespace/missing-token standardisation). Missing-value
imputation, encoding, scaling and outlier clipping are fitted *inside* the
scikit-learn pipeline on training data only, so no test-set information leaks
into model fitting.
"""

from __future__ import annotations

import hashlib
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .config import (
    ID_LIKE_PATTERNS,
    NEGATIVE_LABELS,
    POSITIVE_LABELS,
    TARGET_CANDIDATES,
)

NA_TOKENS = {"", "?", "na", "n/a", "nan", "none", "null", "nil", "-", "--"}


class DataValidationError(ValueError):
    """Raised when an uploaded dataset cannot be used for modelling."""


def normalise_columns(frame: pd.DataFrame) -> pd.DataFrame:
    """Standardise column names and strip whitespace from string values."""
    df = frame.copy()
    df.columns = [str(c).strip().lower().replace(" ", "_").replace("-", "_") for c in df.columns]
    for col in df.select_dtypes(include=["object", "string"]).columns:
        cleaned = df[col].astype("string").str.strip()
        cleaned = cleaned.mask(cleaned.str.lower().isin(NA_TOKENS), pd.NA)
        # Convert to plain object with np.nan so scikit-learn imputers do not
        # encounter pandas.NA, whose truth value is ambiguous.
        df[col] = cleaned.astype(object).where(cleaned.notna(), np.nan)
    return df


def detect_target(frame: pd.DataFrame) -> str | None:
    """Guess a suitable binary target column from common naming conventions."""
    for candidate in TARGET_CANDIDATES:
        if candidate in frame.columns:
            return candidate
    for col in frame.columns:
        if any(token in col for token in ("default", "charge_off", "bad_credit")):
            return col
    return None


def suggest_exclusions(frame: pd.DataFrame) -> list[str]:
    """Suggest identifier-like columns to exclude from modelling."""
    return [
        col for col in frame.columns
        if any(token in col for token in ID_LIKE_PATTERNS)
        and col not in ("existing_credits", "credit_history")
    ]


def validate_dataset(frame: pd.DataFrame, target: str, min_rows: int) -> None:
    """Validate basic structural requirements before cleaning."""
    if frame.empty:
        raise DataValidationError("The dataset contains no rows.")
    if target not in frame.columns:
        raise DataValidationError(f"Target column '{target}' is not present in the dataset.")
    if len(frame) < min_rows:
        raise DataValidationError(
            f"Dataset is too small: {len(frame)} rows found, at least {min_rows} required."
        )
    if frame[target].nunique(dropna=True) != 2:
        raise DataValidationError(
            "Binary classification requires exactly two distinct target classes. "
            f"Found {frame[target].nunique(dropna=True)} in '{target}'."
        )


def normalise_target(series: pd.Series) -> tuple[pd.Series, dict[str, str], str]:
    """Map a binary target to 0/1, where 1 always means default/bad credit."""
    original = series.copy()
    as_text = original.astype("string").str.strip().str.lower()
    unique = sorted(as_text.dropna().unique().tolist(), key=str)

    if len(unique) == 2:
        positive = [v for v in unique if v in POSITIVE_LABELS]
        negative = [v for v in unique if v in NEGATIVE_LABELS]
        if len(positive) == 1 and len(negative) == 1:
            mapping = {negative[0]: "0", positive[0]: "1"}
            mapped = as_text.map({"0": 0, "1": 1, **{negative[0]: 0, positive[0]: 1}})
            note = f"Mapped '{positive[0]}' to default=1 and '{negative[0]}' to default=0."
            return pd.to_numeric(mapped, errors="coerce"), mapping, note

    numeric = pd.to_numeric(original, errors="coerce")
    values = sorted(numeric.dropna().unique().tolist())
    if len(values) == 2:
        low, high = values
        mapping = {str(low): "0", str(high): "1"}
        note = f"Numeric target mapped {low} to default=0 and {high} to default=1."
        return numeric.map({low: 0, high: 1}), mapping, note

    raise DataValidationError(
        "Could not determine which target value means 'default'. "
        "Use labels such as default/repaid, bad/good, 1/0, yes/no, or true/false."
    )


def infer_column_types(
    frame: pd.DataFrame, target: str, excluded: list[str]
) -> tuple[list[str], list[str]]:
    """Infer numeric and categorical feature columns from a cleaned frame."""
    candidates = [c for c in frame.columns if c != target and c not in excluded]
    numeric: list[str] = []
    categorical: list[str] = []
    for col in candidates:
        series = frame[col]
        converted = pd.to_numeric(series, errors="coerce")
        parseable = converted.notna().sum() / max(len(series), 1)
        if pd.api.types.is_numeric_dtype(series) or parseable >= 0.9:
            numeric.append(col)
        else:
            categorical.append(col)
    return numeric, categorical


def clean_dataset(
    frame: pd.DataFrame,
    target: str,
    excluded: list[str] | None = None,
    min_rows: int = 50,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Apply structural cleaning and return the frame plus a detailed report."""
    original_rows, original_cols = frame.shape
    excluded = list(excluded or [])
    df = normalise_columns(frame)
    target = target.strip().lower().replace(" ", "_").replace("-", "_")
    excluded = [c.strip().lower().replace(" ", "_").replace("-", "_") for c in excluded]
    validate_dataset(df, target, min_rows)

    missing_before = {c: int(df[c].isna().sum()) for c in df.columns if df[c].isna().any()}
    duplicate_rows = int(df.duplicated().sum())
    df = df.drop_duplicates().reset_index(drop=True)

    numeric_target, mapping, target_note = normalise_target(df[target])
    invalid_target = int(numeric_target.isna().sum())
    df = df.loc[numeric_target.notna()].copy()
    df[target] = numeric_target.loc[numeric_target.notna()].astype(int)

    drop_cols = [c for c in excluded if c in df.columns and c != target]
    df = df.drop(columns=drop_cols)

    if len(df) < min_rows:
        raise DataValidationError(
            f"After cleaning only {len(df)} usable rows remain; at least {min_rows} are required."
        )
    if df[target].nunique() != 2:
        raise DataValidationError("The target still has fewer than two classes after cleaning.")

    numeric_cols, categorical_cols = infer_column_types(df, target, [])
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    missing_after = {c: int(df[c].isna().sum()) for c in df.columns if df[c].isna().any()}
    class_counts = df[target].value_counts().sort_index().to_dict()

    suspicious = []
    for col in numeric_cols:
        if (df[col] < 0).any() and col not in ("credit_score",):
            suspicious.append(f"{col}: negative values present (review units and coding).")
    if len(df) == 0:
        suspicious.append("No rows remain after cleaning.")

    report = {
        "original_rows": original_rows,
        "original_cols": original_cols,
        "cleaned_rows": int(len(df)),
        "cleaned_cols": int(df.shape[1]),
        "duplicate_rows": duplicate_rows,
        "invalid_target_rows": invalid_target,
        "missing_before": missing_before,
        "missing_after": missing_after,
        "target": target,
        "target_mapping": mapping,
        "target_note": target_note,
        "class_distribution": {str(k): int(v) for k, v in class_counts.items()},
        "numeric_columns": numeric_cols,
        "categorical_columns": categorical_cols,
        "excluded_columns": drop_cols,
        "feature_types": {
            col: ("Numeric" if col in numeric_cols else "Categorical") for col in df.columns if col != target
        },
        "inconsistent_values": suspicious,
    }
    return df, report


def dataset_signature(frame: pd.DataFrame) -> str:
    """Create a deterministic fingerprint for the active dataset."""
    values = pd.util.hash_pandas_object(frame, index=True).values
    digest = hashlib.sha1(np.asarray(values, dtype=np.uint64).tobytes())
    return digest.hexdigest()


DERIVED_RULES = {
    "loan_to_annual_income": (("loan_amount",), ("monthly_income",)),
    "debt_to_annual_income": (("existing_debt",), ("monthly_income",)),
    "savings_to_loan": (("savings_amount",), ("loan_amount",)),
    "monthly_loan_burden": (("loan_amount",), ("loan_term_months",)),
}


def find_column(columns: list[str], options: tuple[str, ...]) -> str | None:
    lookup = {c.lower(): c for c in columns}
    for option in options:
        if option in lookup:
            return lookup[option]
    return None


def get_derived_columns(columns: list[str]) -> list[str]:
    """Return derived feature names that can be built from available columns."""
    lower = [str(c).lower() for c in columns]
    result = []
    for name, (numerators, denominators) in DERIVED_RULES.items():
        if find_column(lower, numerators) and find_column(lower, denominators):
            result.append(name)
    return result


class DerivedFeatureAdder(BaseEstimator, TransformerMixin):
    """Add affordability-style ratios only when source columns are present."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "DerivedFeatureAdder":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = pd.DataFrame(X).copy()
        lower = {c.lower(): c for c in df.columns}

        def get(options: tuple[str, ...]) -> str | None:
            for option in options:
                if option in lower:
                    return lower[option]
            return None

        def ratio(num: str | None, den: str | None, scale: float = 1.0) -> pd.Series | None:
            if num is None or den is None:
                return None
            numerator = pd.to_numeric(df[num], errors="coerce")
            denominator = pd.to_numeric(df[den], errors="coerce") * scale
            return numerator / denominator.where(denominator > 0)

        loan = get(("loan_amount", "credit_amount", "loan_amt"))
        income = get(("monthly_income", "income", "applicant_income"))
        debt = get(("existing_debt", "other_debt", "debt_amount"))
        savings = get(("savings_amount", "savings", "savings_balance"))
        term = get(("loan_term_months", "loan_term", "term_months"))

        values = {
            "loan_to_annual_income": ratio(loan, income, 12.0),
            "debt_to_annual_income": ratio(debt, income, 12.0),
            "savings_to_loan": ratio(savings, loan),
            "monthly_loan_burden": ratio(loan, term),
        }
        for name, series in values.items():
            if series is not None:
                df[name] = series.replace([np.inf, -np.inf], np.nan)
        return df

    def get_feature_names_out(self, input_features: Any = None) -> list[str]:
        return list(input_features) if input_features is not None else []


class ClipTransformer(BaseEstimator, TransformerMixin):
    """Winsorise numeric values using quantiles learned from training data only."""

    def __init__(self, lower_q: float = 0.01, upper_q: float = 0.99):
        self.lower_q = lower_q
        self.upper_q = upper_q

    def fit(self, X: Any, y: Any = None) -> "ClipTransformer":
        array = np.asarray(X, dtype=float)
        self.lower_ = np.nanquantile(array, self.lower_q, axis=0)
        self.upper_ = np.nanquantile(array, self.upper_q, axis=0)
        return self

    def transform(self, X: Any) -> np.ndarray:
        array = np.asarray(X, dtype=float)
        return np.clip(array, self.lower_, self.upper_)

    def get_feature_names_out(self, input_features: Any = None) -> list[str]:
        return list(input_features) if input_features is not None else []


def build_preprocessor(
    numeric_cols: list[str],
    categorical_cols: list[str],
    scale_numeric: bool = False,
    cap_outliers: bool = False,
) -> ColumnTransformer:
    """Create a ColumnTransformer whose statistics are fitted on training data."""
    numeric_steps: list[tuple[str, Any]] = [("imputer", SimpleImputer(strategy="median"))]
    if cap_outliers:
        numeric_steps.append(("clip", ClipTransformer()))
    if scale_numeric:
        numeric_steps.append(("scale", StandardScaler()))
    transformers: list[tuple[str, Any, list[str]]] = [
        ("numeric", Pipeline(numeric_steps), numeric_cols)
    ]
    if categorical_cols:
        transformers.append(
            (
                "categorical",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                categorical_cols,
            )
        )
    return ColumnTransformer(transformers, remainder="drop", verbose_feature_names_out=False)


def prepare_display_data(
    frame: pd.DataFrame, numeric_cols: list[str], categorical_cols: list[str]
) -> pd.DataFrame:
    """Impute a copy for EDA/visualisation only (never used for model fitting)."""
    df = frame.copy()
    for col in numeric_cols:
        if col in df.columns and df[col].isna().any():
            df[col] = df[col].fillna(df[col].median())
    for col in categorical_cols:
        if col in df.columns and df[col].isna().any():
            mode = df[col].mode(dropna=True)
            df[col] = df[col].fillna(mode.iloc[0] if not mode.empty else "Unknown")
    return df
