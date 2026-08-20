"""Validates user-uploaded employee data before it reaches the analytics engine."""
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from src.config import ALLOWED_EXTENSIONS, ATTRITION_COLUMN_CANDIDATES, MAX_UPLOAD_MB


@dataclass
class ValidationResult:
    is_valid: bool
    dataframe: pd.DataFrame | None = None
    error_message: str | None = None
    warning_message: str | None = None


def _read_dataframe(file, extension: str) -> pd.DataFrame:
    if extension == ".csv":
        return pd.read_csv(file)
    return pd.read_excel(file)


def validate_upload(file) -> ValidationResult:
    """Validate an uploaded file object (Streamlit UploadedFile or file path).

    Checks extension, parseability, size, and emptiness. Returns a ValidationResult
    with either a usable dataframe or a human-readable error message - never raises.
    """
    name = getattr(file, "name", str(file))
    extension = Path(name).suffix.lower()

    if extension not in ALLOWED_EXTENSIONS:
        return ValidationResult(
            is_valid=False,
            error_message=f"Unsupported file type '{extension or 'unknown'}'. Please upload a CSV or Excel (.xlsx) file.",
        )

    size_bytes = getattr(file, "size", None)
    if size_bytes is not None and size_bytes > MAX_UPLOAD_MB * 1024 * 1024:
        return ValidationResult(
            is_valid=False,
            error_message=f"File exceeds the {MAX_UPLOAD_MB} MB upload limit.",
        )

    try:
        df = _read_dataframe(file, extension)
    except Exception as exc:
        return ValidationResult(
            is_valid=False,
            error_message=f"Could not read the file - it may be corrupted or not a valid {extension} file. ({exc})",
        )

    if df.shape[0] == 0 or df.shape[1] == 0:
        return ValidationResult(is_valid=False, error_message="The uploaded dataset is empty.")

    df.columns = [str(c).strip() for c in df.columns]

    warning = None
    if not any(col in df.columns for col in ATTRITION_COLUMN_CANDIDATES):
        warning = (
            "No attrition/churn column detected (expected one of: "
            f"{', '.join(ATTRITION_COLUMN_CANDIDATES)}). Attrition-specific KPIs and "
            "recommendations will be limited to general workforce metrics."
        )

    return ValidationResult(is_valid=True, dataframe=df, warning_message=warning)
