"""Summary statistics, trends, and key business metrics."""
import numpy as np
import pandas as pd


def compute_kpis(state: dict) -> dict:
    df = state["df"]
    numeric_cols = df.select_dtypes(include="number").columns.tolist()
    categorical_cols = df.select_dtypes(include=["object", "string", "category"]).columns.tolist()
    datetime_cols = df.select_dtypes(include="datetime").columns.tolist()

    kpis: dict = {
        "row_count": len(df),
        "column_count": df.shape[1],
        "missing_by_column": df.isna().sum()[df.isna().sum() > 0].to_dict(),
        "numeric_summary": {},
        "top_categories": {},
        "trends": {},
    }

    if numeric_cols:
        kpis["numeric_summary"] = df[numeric_cols].describe().to_dict()

    for col in categorical_cols:
        if df[col].nunique() <= 20:
            kpis["top_categories"][col] = df[col].value_counts().head(5).to_dict()

    if datetime_cols and numeric_cols:
        date_col = datetime_cols[0]
        ordered = df[[date_col] + numeric_cols].dropna(subset=[date_col]).sort_values(date_col)
        for num_col in numeric_cols:
            series = ordered[num_col].dropna()
            if len(series) < 2:
                continue
            first, last = series.iloc[0], series.iloc[-1]
            pct_change = ((last - first) / first * 100) if first != 0 else np.nan
            kpis["trends"][num_col] = {
                "first": float(first),
                "last": float(last),
                "pct_change": None if pd.isna(pct_change) else round(float(pct_change), 2),
            }

    return {"kpis": kpis}
