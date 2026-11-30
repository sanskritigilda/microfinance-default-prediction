"""Central configuration for the Microfinance Risk Analytics application."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"
DB_PATH = DATA_DIR / "predictions.db"
DEFAULT_DATASET = DATA_DIR / "sample_dataset.csv"
MODEL_PATH = MODEL_DIR / "trained_model.pkl"
MODEL_METADATA_PATH = MODEL_DIR / "model_metadata.json"

RANDOM_SEED = 42
MIN_ROWS = 50
MIN_CLASSES = 2
TEST_SIZE_DEFAULT = 0.20

# Demonstration thresholds only. These are not industry-approved lending rules.
RISK_THRESHOLDS = {"low_max": 0.20, "medium_max": 0.50}

PRIMARY_METRIC_OPTIONS = ["ROC-AUC", "F1-score", "Recall", "Precision", "Accuracy"]
METRIC_KEYS = {
    "Accuracy": "accuracy",
    "Precision": "precision",
    "Recall": "recall",
    "F1-score": "f1",
    "ROC-AUC": "roc_auc",
}

COLORS = {
    "navy": "#0B3D5C",
    "navy_dark": "#062B42",
    "teal": "#12A89D",
    "teal_light": "#D9F4F1",
    "green": "#2E7D5B",
    "amber": "#D98A00",
    "red": "#C0392B",
    "grey": "#6B7280",
    "light": "#F4F7FA",
    "white": "#FFFFFF",
}

TARGET_CANDIDATES = [
    "default",
    "is_default",
    "loan_default",
    "default_status",
    "loan_status",
    "bad_credit",
    "charge_off",
    "target",
    "class",
    "status",
]

POSITIVE_LABELS = {
    "1", "true", "yes", "y", "default", "defaulted", "bad", "bad credit",
    "charged off", "charge_off", "non-repaid", "nonrepaid", "risk", "high risk",
}
NEGATIVE_LABELS = {
    "0", "false", "no", "n", "repaid", "good", "good credit", "fully paid",
    "paid", "low risk",
}

ID_LIKE_PATTERNS = ("id", "uuid", "reference", "ref_no", "borrower_no", "customer_no")

PROTECTED_COLUMNS = {
    "gender", "sex", "marital_status", "personal_status_sex", "foreign_worker",
    "ethnicity", "race", "religion",
}

DATE_PATTERNS = (
    "date",
    "timestamp",
    "disbursed",
    "disbursement_date",
    "origination_date",
    "application_date",
    "funding_date",
)

FEATURE_LABELS = {
    "checking_account_status": "Checking account status",
    "loan_term_months": "Loan term",
    "credit_history": "Previous repayment history",
    "loan_purpose": "Loan purpose",
    "loan_amount": "Loan amount",
    "savings_account_balance": "Savings balance",
    "employment_since": "Employment tenure",
    "installment_rate_pct": "Installment burden (% of income)",
    "gender": "Gender",
    "marital_status": "Marital status",
    "personal_status_sex": "Personal status / sex (source encoding)",
    "guarantor": "Guarantor / co-applicant",
    "residence_since_years": "Years at current residence",
    "property_ownership": "Property ownership",
    "age": "Age",
    "other_installment_plans": "Other installment plans",
    "housing_type": "Housing type",
    "existing_credits": "Existing credits at this bank",
    "job_skill_level": "Employment / skill category",
    "dependents": "Dependents",
    "telephone_registered": "Telephone registered",
    "foreign_worker": "Foreign worker (source encoding)",
    "previous_missed_payments": "Previous missed payments",
    "monthly_income": "Monthly income",
    "existing_debt": "Existing debt",
    "savings_amount": "Savings amount",
    "credit_score": "Credit score",
    "education": "Education",
    "region": "Region",
    "loan_to_annual_income": "Loan-to-income ratio",
    "debt_to_annual_income": "Debt-to-income ratio",
    "savings_to_loan": "Savings-to-loan ratio",
    "monthly_loan_burden": "Monthly loan burden per unit of term",
}

MODEL_DISPLAY_NAMES = {
    "Logistic Regression": "Logistic Regression",
    "Decision Tree": "Decision Tree",
    "Random Forest": "Random Forest",
    "Gradient Boosting": "Gradient Boosting",
    "XGBoost": "XGBoost",
}


def friendly_name(column: str) -> str:
    """Return a human-readable label for a known feature column."""
    return FEATURE_LABELS.get(column, column.replace("_", " ").strip().capitalize())
