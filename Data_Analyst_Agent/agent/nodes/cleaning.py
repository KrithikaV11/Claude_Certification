"""Detects and fixes missing values, incorrect dtypes, and duplicates."""
import warnings

import pandas as pd


def _is_textual(series: pd.Series) -> bool:
    # pandas >=3.0 defaults CSV string columns to a dedicated "str" dtype rather
    # than legacy `object`, so check for string-like dtypes generically.
    return pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series)


def _try_coerce_datetime(series: pd.Series) -> pd.Series | None:
    if not _is_textual(series):
        return None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        parsed = pd.to_datetime(series, errors="coerce")
    if parsed.notna().mean() >= 0.9:
        return parsed
    return None


def _try_coerce_numeric(series: pd.Series) -> pd.Series | None:
    if not _is_textual(series):
        return None
    parsed = pd.to_numeric(series, errors="coerce")
    if parsed.notna().mean() >= 0.9:
        return parsed
    return None


def clean_data(state: dict) -> dict:
    df = state["df"].copy()
    report: dict = {"duplicates_removed": 0, "dtype_coercions": {}, "imputations": {}}

    before = len(df)
    df = df.drop_duplicates()
    report["duplicates_removed"] = before - len(df)

    for col in df.columns:
        dt_series = _try_coerce_datetime(df[col])
        if dt_series is not None:
            df[col] = dt_series
            report["dtype_coercions"][col] = "datetime"
            continue
        num_series = _try_coerce_numeric(df[col])
        if num_series is not None:
            df[col] = num_series
            report["dtype_coercions"][col] = "numeric"

    for col in df.columns:
        missing = df[col].isna().sum()
        if missing == 0:
            continue
        if pd.api.types.is_numeric_dtype(df[col]):
            fill_value = df[col].median()
            df[col] = df[col].fillna(fill_value)
            report["imputations"][col] = {"strategy": "median", "count": int(missing)}
        elif pd.api.types.is_datetime64_any_dtype(df[col]):
            continue
        else:
            mode = df[col].mode(dropna=True)
            if not mode.empty:
                df[col] = df[col].fillna(mode.iloc[0])
                report["imputations"][col] = {"strategy": "mode", "count": int(missing)}

    return {"df": df, "cleaning_report": report}
