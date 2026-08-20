"""Shared state schema for the analysis pipeline graph."""
from typing import Any, TypedDict

import pandas as pd


class AgentState(TypedDict, total=False):
    df: pd.DataFrame
    cleaning_report: dict[str, Any]
    kpis: dict[str, Any]
    anomalies: dict[str, Any]
    figures: list[dict[str, Any]]
    insights: str
