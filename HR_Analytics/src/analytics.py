"""Pandas-based KPI computation and attrition pattern detection.

All outputs here are aggregate statistics - never raw per-employee rows - so they are
safe to hand to the AI/LLM layer for grounded, non-hallucinated answers.
"""
from typing import Any

import pandas as pd

from src.config import ATTRITION_COLUMN_CANDIDATES

NUMERIC_DRIVER_COLUMNS = [
    "Age",
    "DistanceFromHome",
    "YearsAtCompany",
    "MonthlyIncome",
    "JobSatisfaction",
    "WorkLifeBalance",
    "PerformanceRating",
]
CATEGORICAL_DRIVER_COLUMNS = ["Department", "JobRole", "OverTime", "Gender", "MaritalStatus", "BusinessTravel"]


def find_attrition_column(df: pd.DataFrame) -> str | None:
    for col in ATTRITION_COLUMN_CANDIDATES:
        if col in df.columns:
            return col
    return None


def _positive_values(series: pd.Series) -> set[str]:
    """Best-effort detection of which value in a binary attrition column means 'left'."""
    lowered = {str(v).strip().lower() for v in series.dropna().unique()}
    for candidate in ("yes", "true", "1", "left", "churned"):
        if candidate in lowered:
            return {candidate}
    return {"yes"}


def compute_kpis(df: pd.DataFrame) -> dict[str, Any]:
    kpis: dict[str, Any] = {"headcount": int(len(df))}

    attrition_col = find_attrition_column(df)
    if attrition_col:
        positives = _positive_values(df[attrition_col])
        left_mask = df[attrition_col].astype(str).str.strip().str.lower().isin(positives)
        kpis["attrition_count"] = int(left_mask.sum())
        kpis["attrition_rate"] = round(float(left_mask.mean()) * 100, 1)
    else:
        kpis["attrition_count"] = None
        kpis["attrition_rate"] = None

    if "YearsAtCompany" in df.columns:
        kpis["avg_tenure_years"] = round(float(df["YearsAtCompany"].mean()), 1)
    if "MonthlyIncome" in df.columns:
        kpis["avg_monthly_income"] = round(float(df["MonthlyIncome"].mean()), 0)
    if "JobSatisfaction" in df.columns:
        kpis["avg_job_satisfaction"] = round(float(df["JobSatisfaction"].mean()), 2)

    return kpis


def attrition_by_dimension(df: pd.DataFrame, column: str) -> pd.DataFrame:
    """Attrition rate (%) grouped by a categorical column, e.g. Department or JobRole."""
    attrition_col = find_attrition_column(df)
    if attrition_col is None or column not in df.columns:
        return pd.DataFrame(columns=[column, "attrition_rate", "headcount"])

    positives = _positive_values(df[attrition_col])
    left_mask = df[attrition_col].astype(str).str.strip().str.lower().isin(positives)

    grouped = (
        df.assign(_left=left_mask)
        .groupby(column, dropna=False)
        .agg(attrition_rate=("_left", "mean"), headcount=("_left", "size"))
        .reset_index()
    )
    grouped["attrition_rate"] = (grouped["attrition_rate"] * 100).round(1)
    return grouped.sort_values("attrition_rate", ascending=False)


def identify_attrition_drivers(df: pd.DataFrame, top_n: int = 5) -> list[dict[str, Any]]:
    """Rank likely attrition factors by comparing the 'left' vs 'stayed' groups.

    This is the grounding data passed to the LLM for recommendations - every number
    here is directly computed from the dataset, nothing is inferred by the model.
    """
    attrition_col = find_attrition_column(df)
    if attrition_col is None:
        return []

    positives = _positive_values(df[attrition_col])
    left_mask = df[attrition_col].astype(str).str.strip().str.lower().isin(positives)
    left_df, stay_df = df[left_mask], df[~left_mask]
    if left_df.empty or stay_df.empty:
        return []

    drivers: list[dict[str, Any]] = []

    for col in NUMERIC_DRIVER_COLUMNS:
        if col not in df.columns:
            continue
        left_mean, stay_mean = left_df[col].mean(), stay_df[col].mean()
        if stay_mean == 0:
            continue
        pct_diff = round((left_mean - stay_mean) / abs(stay_mean) * 100, 1)
        drivers.append(
            {
                "factor": col,
                "type": "numeric",
                "left_avg": round(float(left_mean), 2),
                "stayed_avg": round(float(stay_mean), 2),
                "pct_difference": pct_diff,
            }
        )

    for col in CATEGORICAL_DRIVER_COLUMNS:
        if col not in df.columns:
            continue
        rates = attrition_by_dimension(df, col)
        if rates.empty:
            continue
        top_row = rates.iloc[0]
        drivers.append(
            {
                "factor": col,
                "type": "categorical",
                "highest_risk_group": str(top_row[col]),
                "attrition_rate_pct": float(top_row["attrition_rate"]),
                "headcount": int(top_row["headcount"]),
            }
        )

    drivers.sort(key=lambda d: abs(d.get("pct_difference", d.get("attrition_rate_pct", 0))), reverse=True)
    return drivers[:top_n]
