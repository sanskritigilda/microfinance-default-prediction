"""Automatically generate insights grounded only in the analysed dataset."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from .config import PROTECTED_COLUMNS, friendly_name
from .prediction import risk_category, score_dataframe


def _categorical_columns(frame: pd.DataFrame, target: str) -> list[str]:
    result = []
    for col in frame.select_dtypes(include=["object", "string", "category"]).columns:
        if col == target or col in PROTECTED_COLUMNS:
            continue
        if 1 < frame[col].nunique(dropna=True) <= 20:
            result.append(col)
    return result


def _rate_table(frame: pd.DataFrame, column: str, target: str, min_count: int = 20) -> pd.DataFrame:
    work = frame.copy()
    work["_group"] = work[column].astype("string").fillna("Unknown").astype(str)
    table = work.groupby("_group")[target].agg(rate="mean", count="count").reset_index()
    return table[table["count"] >= min_count].sort_values("rate", ascending=False)


def generate_insights(
    frame: pd.DataFrame,
    target: str,
    bundle: dict[str, Any] | None = None,
    model_matches: bool = False,
) -> list[dict[str, str]]:
    """Return data-backed findings and cautiously worded recommendations."""
    insights: list[dict[str, str]] = []
    overall = float(frame[target].mean())

    # 1. Highest-risk borrower segment among non-protected categorical fields.
    segment_candidates = []
    for col in _categorical_columns(frame, target):
        table = _rate_table(frame, col, target)
        if not table.empty:
            row = table.iloc[0]
            segment_candidates.append((float(row["rate"]), col, str(row["_group"]), int(row["count"])))
    if segment_candidates:
        rate, col, group, count = max(segment_candidates)
        insights.append(
            {
                "tag": "Borrower segment",
                "title": f"Highest observed default-rate segment: {group}",
                "evidence": (
                    f"{friendly_name(col)} = '{group}' shows a {rate:.1%} default rate across "
                    f"{count:,} records, versus {overall:.1%} overall."
                ),
                "interpretation": (
                    "This segment is over-represented among defaults in the analysed sample. "
                    "It is an association, not proof that the attribute causes default."
                ),
                "recommendation": (
                    "Prioritise manual review and portfolio monitoring for this segment rather "
                    "than applying an automatic exclusion rule."
                ),
            }
        )

    # 2. Loan amount bands.
    amount_col = next((c for c in frame.columns if "loan_amount" in c or "credit_amount" in c), None)
    if amount_col:
        values = pd.to_numeric(frame[amount_col], errors="coerce")
        work = frame.loc[values.notna()].copy()
        work["_value"] = values.loc[values.notna()]
        work["_band"] = pd.qcut(work["_value"], q=5, duplicates="drop")
        table = work.groupby("_band", observed=True)[target].agg(rate="mean", count="count").reset_index()
        table = table[table["count"] >= 10]
        if not table.empty:
            row = table.loc[table["rate"].idxmax()]
            insights.append(
                {
                    "tag": "Loan sizing",
                    "title": "Loan amount band with elevated default rate",
                    "evidence": (
                        f"Loans in the {row['_band']} band defaulted at {row['rate']:.1%} "
                        f"(n={int(row['count']):,}), compared with {overall:.1%} overall."
                    ),
                    "interpretation": "Larger exposures in this band are associated with weaker repayment outcomes.",
                    "recommendation": (
                        "Review affordability checks and consider staged disbursement or tighter "
                        "limits for requests in this band."
                    ),
                }
            )

    # 3. Repayment history evidence.
    history_col = next((c for c in frame.columns if "credit_history" in c or "repayment_history" in c), None)
    if history_col:
        table = _rate_table(frame, history_col, target, min_count=20)
        if len(table) >= 2:
            worst, best = table.iloc[0], table.iloc[-1]
            gap = (worst["rate"] - best["rate"]) * 100
            insights.append(
                {
                    "tag": "Repayment history",
                    "title": "Prior repayment behaviour separates risk strongly",
                    "evidence": (
                        f"'{worst['_group']}' defaults at {worst['rate']:.1%} versus "
                        f"{best['rate']:.1%} for '{best['_group']}' — a {gap:.1f} percentage-point gap."
                    ),
                    "interpretation": "Recorded repayment history is informative in this dataset.",
                    "recommendation": (
                        "Verify prior repayment records during underwriting and design closer "
                        "follow-up for borrowers with delayed or critical histories."
                    ),
                }
            )
    else:
        missed_col = next((c for c in frame.columns if "missed" in c or "late_payment" in c), None)
        if missed_col:
            values = pd.to_numeric(frame[missed_col], errors="coerce")
            if values.notna().sum() > 30:
                correlation = values.corr(frame[target])
                insights.append(
                    {
                        "tag": "Repayment history",
                        "title": "Missed payments and default move together",
                        "evidence": (
                            f"Correlation between '{friendly_name(missed_col)}' and default is "
                            f"{correlation:+.2f} across {int(values.notna().sum()):,} records."
                        ),
                        "interpretation": "A positive association indicates that prior missed payments accompany higher risk.",
                        "recommendation": "Treat recent missed payments as a trigger for enhanced review.",
                    }
                )

    # 4. Employment category risk.
    employment_col = next(
        (c for c in frame.columns if "employment" in c or "job_skill" in c or "occupation" in c), None
    )
    if employment_col:
        table = _rate_table(frame, employment_col, target)
        if not table.empty:
            row = table.iloc[0]
            insights.append(
                {
                    "tag": "Employment",
                    "title": "Employment category with highest observed default rate",
                    "evidence": (
                        f"'{row['_group']}' records a {row['rate']:.1%} default rate "
                        f"(n={int(row['count']):,}) against {overall:.1%} overall."
                    ),
                    "interpretation": "Employment stability variables help differentiate risk in this sample.",
                    "recommendation": (
                        "Confirm current employment and income stability during manual review; "
                        "avoid using employment category as a sole rejection criterion."
                    ),
                }
            )

    # 5. Model-based high-risk share (only when the model matches this dataset).
    if bundle and model_matches:
        try:
            probabilities = score_dataframe(bundle, frame)
            categories = pd.Series([risk_category(p, bundle.get("risk_thresholds")) for p in probabilities])
            shares = categories.value_counts(normalize=True)
            high_share = float(shares.get("High", 0))
            insights.append(
                {
                    "tag": "Model portfolio view",
                    "title": f"{high_share:.1%} of records fall into the high-risk band",
                    "evidence": (
                        f"Using the current {bundle.get('model_name')} model and demonstration "
                        f"thresholds (Low <20%, Medium 20-50%, High ≥50%), "
                        f"{int((categories == 'High').sum()):,} of {len(frame):,} records are high risk."
                    ),
                    "interpretation": "This is a model estimate, not an observed outcome or a lending decision.",
                    "recommendation": (
                        "Size manual-review capacity around this share and recalibrate thresholds "
                        "after field validation."
                    ),
                }
            )
        except Exception:
            pass

    # 6. Portfolio composition.
    if amount_col:
        amounts = pd.to_numeric(frame[amount_col], errors="coerce").dropna()
        if not amounts.empty:
            details = [f"Total analysed amount is {amounts.sum():,.0f} dataset units"]
            details.append(f"average {amounts.mean():,.0f}")
            details.append(f"median {amounts.median():,.0f}")
            purpose = next((c for c in frame.columns if "purpose" in c), None)
            if purpose:
                top = frame[purpose].astype("string").value_counts(normalize=True)
                if not top.empty:
                    details.append(
                        f"{top.index[0]} accounts for {top.iloc[0]:.1%} of records"
                    )
            insights.append(
                {
                    "tag": "Portfolio",
                    "title": "Loan portfolio composition",
                    "evidence": "; ".join(details) + ".",
                    "interpretation": "Concentration in a few purposes or amount bands can amplify correlated losses.",
                    "recommendation": (
                        "Monitor concentration by purpose and amount band as part of routine "
                        "portfolio health reporting."
                    ),
                }
            )

    return insights
