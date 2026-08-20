"""Outlier detection using Z-score (univariate) and IsolationForest (multivariate)."""
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler


def detect_anomalies(state: dict) -> dict:
    df = state["df"]
    numeric_cols = df.select_dtypes(include="number").columns.tolist()

    result: dict = {"zscore_flags": {}, "isolation_forest_rows": [], "summary": {}}

    if not numeric_cols:
        return {"anomalies": result}

    numeric_df = df[numeric_cols].dropna()

    for col in numeric_cols:
        series = df[col].dropna()
        if series.std(ddof=0) == 0 or len(series) < 3:
            continue
        z = (series - series.mean()) / series.std(ddof=0)
        flagged = series.index[np.abs(z) > 3].tolist()
        if flagged:
            result["zscore_flags"][col] = flagged
            result["summary"][col] = len(flagged)

    if len(numeric_df) >= 10 and len(numeric_cols) >= 1:
        scaled = StandardScaler().fit_transform(numeric_df)
        model = IsolationForest(contamination=0.05, random_state=42)
        preds = model.fit_predict(scaled)
        outlier_rows = numeric_df.index[preds == -1].tolist()
        result["isolation_forest_rows"] = outlier_rows
        result["summary"]["multivariate_outliers"] = len(outlier_rows)

    return {"anomalies": result}
