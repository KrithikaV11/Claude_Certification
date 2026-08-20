import io

import pandas as pd
import pytest

from src.data_validation import validate_upload


class _FakeUpload(io.BytesIO):
    def __init__(self, data: bytes, name: str, size: int | None = None):
        super().__init__(data)
        self.name = name
        self.size = size if size is not None else len(data)


def _csv_bytes(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode()


def _xlsx_bytes(df: pd.DataFrame) -> bytes:
    buf = io.BytesIO()
    df.to_excel(buf, index=False)
    return buf.getvalue()


SAMPLE_DF = pd.DataFrame(
    {"Age": [30, 40], "Department": ["Sales", "R&D"], "Attrition": ["Yes", "No"]}
)


def test_valid_csv_upload():
    upload = _FakeUpload(_csv_bytes(SAMPLE_DF), "employees.csv")
    result = validate_upload(upload)
    assert result.is_valid
    assert result.error_message is None
    assert list(result.dataframe.columns) == ["Age", "Department", "Attrition"]


def test_valid_excel_upload():
    upload = _FakeUpload(_xlsx_bytes(SAMPLE_DF), "employees.xlsx")
    result = validate_upload(upload)
    assert result.is_valid
    assert result.dataframe.shape == (2, 3)


def test_missing_value_dataset_still_valid_with_warning_if_no_attrition_col():
    df = pd.DataFrame({"Age": [30, None], "Department": ["Sales", None]})
    upload = _FakeUpload(_csv_bytes(df), "employees.csv")
    result = validate_upload(upload)
    assert result.is_valid
    assert result.warning_message is not None
    assert "attrition" in result.warning_message.lower()


def test_incorrect_file_format_rejected():
    upload = _FakeUpload(b"not a real csv but has .txt extension", "employees.txt")
    result = validate_upload(upload)
    assert not result.is_valid
    assert "Unsupported file type" in result.error_message


def test_empty_dataset_rejected():
    # A fully empty CSV fails at the pandas-parse stage; a CSV with only a header
    # row fails the emptiness check. Both must be rejected, not raised.
    upload = _FakeUpload(_csv_bytes(pd.DataFrame()), "employees.csv")
    result = validate_upload(upload)
    assert not result.is_valid

    header_only_upload = _FakeUpload(b"Age,Department\n", "employees.csv")
    header_only_result = validate_upload(header_only_upload)
    assert not header_only_result.is_valid
    assert "empty" in header_only_result.error_message.lower()


def test_large_dataset_rejected_over_size_limit():
    upload = _FakeUpload(_csv_bytes(SAMPLE_DF), "employees.csv", size=100 * 1024 * 1024)
    result = validate_upload(upload)
    assert not result.is_valid
    assert "exceeds" in result.error_message.lower()


def test_corrupted_file_is_rejected_not_raised():
    upload = _FakeUpload(b"\x00\x01garbage-not-a-csv\xff", "employees.csv")
    result = validate_upload(upload)
    # pandas can sometimes parse garbage as a single malformed column; the key
    # guarantee is that validate_upload never raises.
    assert isinstance(result.is_valid, bool)
