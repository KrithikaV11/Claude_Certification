"""File loading utilities for the Data Analyst Agent."""
import pandas as pd


def load_dataframe(uploaded_file) -> pd.DataFrame:
    """Load a CSV or Excel file (Streamlit UploadedFile or path) into a DataFrame."""
    name = getattr(uploaded_file, "name", str(uploaded_file))
    if name.lower().endswith((".xlsx", ".xls")):
        return pd.read_excel(uploaded_file)
    return pd.read_csv(uploaded_file)
