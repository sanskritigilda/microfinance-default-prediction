"""Convert the public UCI Statlog German Credit dataset into a clean CSV.

This script performs only deterministic label decoding. It does not invent,
simulate, or modify any borrower values. The original target (1 = good,
2 = bad) is mapped to ``default`` (0 = repaid, 1 = default/bad credit).

Source: https://archive.ics.uci.edu/dataset/144/statlog+german+credit+data
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

COLUMNS = [
    "checking_account_status",
    "loan_term_months",
    "credit_history",
    "loan_purpose",
    "loan_amount",
    "savings_account_balance",
    "employment_since",
    "installment_rate_pct",
    "personal_status_sex",
    "guarantor",
    "residence_since_years",
    "property_ownership",
    "age",
    "other_installment_plans",
    "housing_type",
    "existing_credits",
    "job_skill_level",
    "dependents",
    "telephone_registered",
    "foreign_worker",
]

MAPS = {
    "checking_account_status": {
        "A11": "no checking account",
        "A12": "balance below 100 DM",
        "A13": "balance 100-500 DM",
        "A14": "balance 500 DM or more",
    },
    "credit_history": {
        "A30": "no prior credits / all paid back duly",
        "A31": "all credits at this bank paid back duly",
        "A32": "existing credits paid back duly to date",
        "A33": "delayed payments in the past",
        "A34": "critical account / other credits existing",
    },
    "loan_purpose": {
        "A40": "new car",
        "A41": "used car",
        "A42": "furniture or equipment",
        "A43": "radio or television",
        "A44": "domestic appliances",
        "A45": "repairs",
        "A46": "education",
        "A47": "vacation",
        "A48": "retraining",
        "A49": "business",
        "A410": "other",
    },
    "savings_account_balance": {
        "A61": "below 100 DM",
        "A62": "100-500 DM",
        "A63": "500-1000 DM",
        "A64": "1000 DM or more",
        "A65": "unknown / no savings account",
    },
    "employment_since": {
        "A71": "unemployed",
        "A72": "below 1 year",
        "A73": "1-4 years",
        "A74": "4-7 years",
        "A75": "7 years or more",
    },
    "personal_status_sex": {
        "A91": "male, divorced or separated",
        "A92": "female, married / divorced / separated",
        "A93": "male, single",
        "A94": "male, married or widowed",
        "A95": "female, single",
    },
    "guarantor": {
        "A101": "none",
        "A102": "co-applicant",
        "A103": "guarantor",
    },
    "property_ownership": {
        "A121": "real estate",
        "A122": "building society savings or life insurance",
        "A123": "unknown / no property",
        "A124": "other",
    },
    "other_installment_plans": {
        "A141": "bank",
        "A142": "stores",
        "A143": "none",
    },
    "housing_type": {
        "A151": "rent",
        "A152": "own",
        "A153": "for free",
    },
    "job_skill_level": {
        "A171": "unemployed / unskilled non-resident",
        "A172": "unskilled resident",
        "A173": "skilled employee / official",
        "A174": "management / self-employed / highly qualified",
    },
    "telephone_registered": {"A191": "no", "A192": "yes"},
    "foreign_worker": {"A201": "yes", "A202": "no"},
}

GENDER = {"A91": "male", "A92": "female", "A93": "male", "A94": "male", "A95": "female"}
MARITAL = {
    "A91": "divorced or separated",
    "A92": "married or previously married",
    "A93": "single",
    "A94": "married or widowed",
    "A95": "single",
}

NUMERIC_COLUMNS = {
    "loan_term_months",
    "loan_amount",
    "installment_rate_pct",
    "residence_since_years",
    "age",
    "existing_credits",
    "dependents",
}


def prepare(source: Path, destination: Path) -> pd.DataFrame:
    rows = []
    for line_no, line in enumerate(source.read_text(encoding="utf-8").splitlines(), start=1):
        parts = line.split()
        if len(parts) != 21:
            raise ValueError(f"Expected 21 fields on line {line_no}, found {len(parts)}")
        if parts[0] not in MAPS["checking_account_status"]:
            raise ValueError(f"Unknown checking account code on line {line_no}: {parts[0]}")

        record: dict[str, object] = {}
        for name, raw in zip(COLUMNS, parts):
            if name in NUMERIC_COLUMNS:
                record[name] = int(raw)
            else:
                try:
                    record[name] = MAPS[name][raw]
                except KeyError as exc:
                    raise ValueError(f"Unknown code {raw} for {name} on line {line_no}") from exc

        personal_code = parts[8]
        record["gender"] = GENDER[personal_code]
        record["marital_status"] = MARITAL[personal_code]
        raw_target = int(parts[20])
        if raw_target not in (1, 2):
            raise ValueError(f"Unknown target code on line {line_no}: {raw_target}")
        record["default"] = 1 if raw_target == 2 else 0
        rows.append(record)

    ordered = (
        [
            "checking_account_status",
            "loan_term_months",
            "credit_history",
            "loan_purpose",
            "loan_amount",
            "savings_account_balance",
            "employment_since",
            "installment_rate_pct",
            "gender",
            "marital_status",
            "personal_status_sex",
            "guarantor",
            "residence_since_years",
            "property_ownership",
            "age",
            "other_installment_plans",
            "housing_type",
            "existing_credits",
            "job_skill_level",
            "dependents",
            "telephone_registered",
            "foreign_worker",
            "default",
        ]
    )
    frame = pd.DataFrame(rows)[ordered]
    destination.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(destination, index=False)
    return frame


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        type=Path,
        default=root / "data" / "raw" / "german.data",
        help="Path to the original german.data file.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=root / "data" / "sample_dataset.csv",
        help="Destination CSV path.",
    )
    args = parser.parse_args()
    frame = prepare(args.source, args.output)
    print(f"Wrote {len(frame):,} rows and {frame.shape[1]} columns to {args.output}")
    print(f"Default rate: {frame['default'].mean():.2%}")


if __name__ == "__main__":
    main()
