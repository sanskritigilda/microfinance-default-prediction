"""Interactive EDA chart builders with data-derived insight text."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from .config import COLORS, DATE_PATTERNS, friendly_name

PAL = [COLORS["navy"], COLORS["teal"], COLORS["amber"], COLORS["red"], "#7C6BB7", "#4B8DA6"]


def style_figure(fig: go.Figure, title: str, height: int = 380) -> go.Figure:
    """Apply the app's visual language to a Plotly figure."""
    fig.update_layout(
        title=dict(text=title, x=0.02, xanchor="left", font=dict(size=15, color=COLORS["navy"])),
        height=height,
        margin=dict(l=55, r=25, t=65, b=55),
        paper_bgcolor="white",
        plot_bgcolor="white",
        font=dict(family="Arial, sans-serif", size=12, color="#374151"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
        hovermode="closest",
    )
    fig.update_xaxes(gridcolor="#EEF2F6", zeroline=False)
    fig.update_yaxes(gridcolor="#EEF2F6", zeroline=False)
    return fig


def _clean_labels(series: pd.Series) -> pd.Series:
    return series.astype("string").fillna("Unknown").astype(str)


def default_distribution(frame: pd.DataFrame, target: str) -> tuple[go.Figure, str]:
    counts = frame[target].value_counts().sort_index()
    labels = ["Repaid (0)", "Default (1)"]
    values = [int(counts.get(0, 0)), int(counts.get(1, 0))]
    total = sum(values)
    rate = values[1] / total if total else 0
    fig = go.Figure(
        go.Pie(
            labels=labels,
            values=values,
            hole=0.55,
            marker=dict(colors=[COLORS["teal"], COLORS["red"]]),
            textinfo="label+percent",
            hovertemplate="%{label}: %{value:,} (%{percent})<extra></extra>",
        )
    )
    fig = style_figure(fig, "Repayment outcome distribution", 380)
    return fig, f"{values[1]:,} of {total:,} records are defaults ({rate:.1%})."


def numeric_distribution(
    frame: pd.DataFrame, column: str, target: str, label: str | None = None
) -> tuple[go.Figure | None, str]:
    if column not in frame.columns:
        return None, f"'{column}' is not available in this dataset."
    title_label = label or friendly_name(column)
    fig = go.Figure()
    for value, name, color in ((0, "Repaid", COLORS["teal"]), (1, "Default", COLORS["red"])):
        series = pd.to_numeric(frame.loc[frame[target] == value, column], errors="coerce").dropna()
        if series.empty:
            continue
        fig.add_trace(
            go.Histogram(
                x=series,
                name=name,
                marker_color=color,
                opacity=0.62,
                nbinsx=40,
                hovertemplate=f"{name}: %{{x}} (count %{{y}})<extra></extra>",
            )
        )
    fig = style_figure(fig, f"{title_label} distribution by outcome", 380)
    fig.update_layout(barmode="overlay")
    repaid = pd.to_numeric(frame.loc[frame[target] == 0, column], errors="coerce").median()
    default = pd.to_numeric(frame.loc[frame[target] == 1, column], errors="coerce").median()
    insight = (
        f"Median {title_label.lower()}: {default:,.0f} for defaults vs {repaid:,.0f} for repaid loans."
        if pd.notna(repaid) and pd.notna(default)
        else f"No enough numeric values to compare {title_label.lower()}."
    )
    return fig, insight


def _group_rates(
    frame: pd.DataFrame, column: str, target: str, min_count: int = 10
) -> pd.DataFrame:
    work = frame.copy()
    work["_group"] = _clean_labels(work[column])
    grouped = work.groupby("_group")[target].agg(rate="mean", count="count").reset_index()
    grouped = grouped[grouped["count"] >= min_count].sort_values("rate", ascending=False)
    return grouped


def rate_by_category(
    frame: pd.DataFrame,
    column: str,
    target: str,
    title: str | None = None,
    min_count: int = 10,
) -> tuple[go.Figure | None, str]:
    if column not in frame.columns:
        return None, f"'{column}' is not available in this dataset."
    grouped = _group_rates(frame, column, target, min_count)
    if grouped.empty:
        return None, f"No category in '{column}' has at least {min_count} records."
    fig = go.Figure(
        go.Bar(
            x=grouped["_group"],
            y=grouped["rate"] * 100,
            marker_color=COLORS["navy"],
            text=[f"{r:.1%}<br>n={n:,}" for r, n in zip(grouped["rate"], grouped["count"])],
            textposition="outside",
            hovertemplate="%{x}<br>Default rate: %{y:.1f}%<extra></extra>",
        )
    )
    fig = style_figure(fig, title or f"Default rate by {friendly_name(column)}", 420)
    fig.update_yaxes(title_text="Default rate (%)", range=[0, min(100, float(grouped["rate"].max() * 100) + 12)])
    fig.update_xaxes(title_text=friendly_name(column), tickangle=-25)
    top = grouped.iloc[0]
    bottom = grouped.iloc[-1]
    insight = (
        f"Highest default rate: {top['_group']} at {top['rate']:.1%} (n={int(top['count']):,}). "
        f"Lowest: {bottom['_group']} at {bottom['rate']:.1%}."
    )
    return fig, insight


def rate_by_bands(
    frame: pd.DataFrame,
    column: str,
    target: str,
    bands: int = 5,
    title: str | None = None,
    custom_edges: list[float] | None = None,
) -> tuple[go.Figure | None, str]:
    if column not in frame.columns:
        return None, f"'{column}' is not available in this dataset."
    values = pd.to_numeric(frame[column], errors="coerce")
    work = frame.loc[values.notna()].copy()
    work["_value"] = values.loc[values.notna()]
    if custom_edges:
        work["_band"] = pd.cut(work["_value"], bins=custom_edges, duplicates="drop")
    else:
        work["_band"] = pd.qcut(work["_value"], q=bands, duplicates="drop")
    grouped = work.groupby("_band", observed=True)[target].agg(rate="mean", count="count").reset_index()
    grouped = grouped[grouped["count"] >= 5]
    if grouped.empty:
        return None, f"Not enough variation in '{column}' to form risk bands."
    labels = [str(interval) for interval in grouped["_band"]]
    fig = go.Figure(
        go.Bar(
            x=labels,
            y=grouped["rate"] * 100,
            marker_color=COLORS["teal"],
            text=[f"{r:.1%}<br>n={n:,}" for r, n in zip(grouped["rate"], grouped["count"])],
            textposition="outside",
            hovertemplate="%{x}<br>Default rate: %{y:.1f}%<extra></extra>",
        )
    )
    fig = style_figure(fig, title or f"Default rate by {friendly_name(column)} range", 420)
    fig.update_yaxes(title_text="Default rate (%)", range=[0, min(100, float(grouped["rate"].max() * 100) + 12)])
    fig.update_xaxes(title_text=friendly_name(column), tickangle=-20)
    top = grouped.loc[grouped["rate"].idxmax()]
    insight = (
        f"Risk is highest in the {top['_band']} band at {top['rate']:.1%} "
        f"(n={int(top['count']):,}). Overall default rate is {frame[target].mean():.1%}."
    )
    return fig, insight


def age_group_analysis(frame: pd.DataFrame, target: str) -> tuple[go.Figure | None, str]:
    column = "age" if "age" in frame.columns else None
    if column is None:
        return None, "Age is not available in this dataset."
    edges = [0, 25, 35, 50, 60, 200]
    return rate_by_bands(
        frame,
        column,
        target,
        title="Default rate by age group",
        custom_edges=edges,
    )


def repayment_history_analysis(frame: pd.DataFrame, target: str) -> tuple[go.Figure | None, str]:
    history_col = next(
        (c for c in frame.columns if "credit_history" in c or "repayment_history" in c), None
    )
    if history_col:
        return rate_by_category(
            frame, history_col, target, title="Default rate by previous repayment history"
        )
    missed_col = next(
        (c for c in frame.columns if "missed" in c or "late_payment" in c), None
    )
    if missed_col:
        return rate_by_bands(
            frame, missed_col, target, title="Default rate by number of missed payments"
        )
    return None, "No repayment-history field is available in this dataset."


def correlation_heatmap(frame: pd.DataFrame, target: str) -> tuple[go.Figure | None, str]:
    numeric = frame.select_dtypes(include=[np.number]).copy()
    if target in numeric.columns:
        numeric = numeric.drop(columns=[target])
    if numeric.shape[1] < 2:
        return None, "Fewer than two numeric features are available for a correlation heatmap."
    correlations = numeric.corr()
    target_corr = frame.select_dtypes(include=[np.number]).corr()[target].drop(target)
    target_corr = target_corr.reindex(correlations.columns).dropna()
    fig = go.Figure(
        go.Heatmap(
            z=correlations.values,
            x=[friendly_name(c) for c in correlations.columns],
            y=[friendly_name(c) for c in correlations.index],
            colorscale="RdBu",
            zmin=-1,
            zmax=1,
            colorbar=dict(title="Corr."),
            hovertemplate="%{y} vs %{x}: %{z:.2f}<extra></extra>",
        )
    )
    fig = style_figure(fig, "Numeric feature correlation heatmap", 520)
    if not target_corr.empty:
        strongest = target_corr.abs().idxmax()
        insight = (
            f"Feature most correlated with default (linear): {friendly_name(strongest)} "
            f"(r={target_corr[strongest]:+.2f}). Correlation does not imply causation."
        )
    else:
        insight = "Correlation matrix shown; no target correlation could be computed."
    return fig, insight


def loan_term_analysis(frame: pd.DataFrame, target: str) -> tuple[go.Figure | None, str]:
    column = next((c for c in frame.columns if "term" in c or "duration" in c or "months" in c), None)
    if column is None:
        return None, "No loan-term field is available in this dataset."
    return rate_by_bands(frame, column, target, title="Default rate by loan term")


def region_analysis(frame: pd.DataFrame, target: str) -> tuple[go.Figure | None, str]:
    column = next((c for c in frame.columns if "region" in c or "area" in c or "province" in c), None)
    if column is None:
        return None, "No region field is available in this dataset."
    return rate_by_category(frame, column, target, title="Default rate by region")


def monthly_trend(frame: pd.DataFrame, target: str) -> tuple[go.Figure | None, str]:
    date_col = next(
        (
            c for c in frame.columns
            if "term" not in c and "months" not in c
            and any(token in c for token in DATE_PATTERNS)
        ),
        None,
    )
    if date_col is None:
        return None, "No date field is available, so monthly trends are not shown."
    parsed = pd.to_datetime(frame[date_col], errors="coerce")
    work = frame.loc[parsed.notna()].copy()
    work["_month"] = parsed.loc[parsed.notna()].dt.to_period("M").astype(str)
    grouped = work.groupby("_month").agg(
        loans=("target" if "target" in work.columns else target, "size"),
        defaults=(target, "sum"),
    ).reset_index()
    grouped["rate"] = grouped["defaults"] / grouped["loans"]
    if grouped.empty:
        return None, f"'{date_col}' could not be parsed as dates."
    fig = go.Figure()
    fig.add_trace(
        go.Bar(x=grouped["_month"], y=grouped["loans"], name="Loans", marker_color=COLORS["navy"])
    )
    fig.add_trace(
        go.Scatter(
            x=grouped["_month"],
            y=grouped["rate"] * 100,
            name="Default rate (%)",
            yaxis="y2",
            mode="lines+markers",
            line=dict(color=COLORS["red"], width=3),
        )
    )
    fig = style_figure(fig, "Monthly loan volume and default rate", 400)
    fig.update_layout(
        yaxis=dict(title="Loans"),
        yaxis2=dict(title="Default rate (%)", overlaying="y", side="right"),
    )
    peak = grouped.loc[grouped["rate"].idxmax()]
    insight = (
        f"Highest monthly default rate: {peak['_month']} at {peak['rate']:.1%} "
        f"across {int(peak['loans']):,} loans."
    )
    return fig, insight


def loan_amount_vs_default(frame: pd.DataFrame, target: str) -> tuple[go.Figure | None, str]:
    column = next((c for c in frame.columns if "loan_amount" in c or "credit_amount" in c), None)
    if column is None:
        return None, "No loan amount field is available in this dataset."
    return numeric_distribution(frame, column, target, "Loan amount")


def income_vs_default(frame: pd.DataFrame, target: str) -> tuple[go.Figure | None, str]:
    column = next((c for c in frame.columns if "income" in c), None)
    if column is None:
        return None, "No income field is available in this dataset."
    return numeric_distribution(frame, column, target, "Income")


def portfolio_overview(frame: pd.DataFrame, target: str) -> tuple[go.Figure | None, str]:
    purpose = next((c for c in frame.columns if "purpose" in c), None)
    amount = next((c for c in frame.columns if "loan_amount" in c or "credit_amount" in c), None)
    if purpose is None or amount is None:
        return None, "Loan purpose and amount are needed for the portfolio breakdown."
    work = frame.copy()
    work["_amount"] = pd.to_numeric(work[amount], errors="coerce")
    grouped = (
        work.groupby(_clean_labels(work[purpose]))["_amount"]
        .agg(total="sum", count="size")
        .sort_values("total", ascending=False)
        .reset_index()
    )
    fig = go.Figure(
        go.Bar(
            x=grouped[purpose],
            y=grouped["total"],
            marker_color=COLORS["navy"],
            text=[f"{v:,.0f}" for v in grouped["total"]],
            textposition="outside",
            hovertemplate="%{x}<br>Total amount: %{y:,.0f}<extra></extra>",
        )
    )
    fig = style_figure(fig, "Loan portfolio by stated purpose", 420)
    fig.update_yaxes(title_text="Total loan amount (dataset units)")
    fig.update_xaxes(title_text="Purpose", tickangle=-25)
    top = grouped.iloc[0]
    share = top["total"] / grouped["total"].sum() if grouped["total"].sum() else 0
    insight = (
        f"{top[purpose]} accounts for {share:.1%} of total analysed loan amount "
        f"({top['count']:,} loans)."
    )
    return fig, insight
