import pandas as pd

from src.governance import is_sensitive_request, redact_pii


def test_redact_pii_drops_identifier_columns():
    df = pd.DataFrame({"Name": ["Alice"], "Email": ["a@x.com"], "Department": ["Sales"]})
    redacted = redact_pii(df)
    assert "Name" not in redacted.columns
    assert "Email" not in redacted.columns
    assert "Department" in redacted.columns


def test_redact_pii_noop_when_no_pii_columns():
    df = pd.DataFrame({"Department": ["Sales"], "Age": [30]})
    redacted = redact_pii(df)
    assert list(redacted.columns) == ["Department", "Age"]


def test_sensitive_named_individual_requests_detected():
    sensitive_questions = [
        "What's John Smith's salary?",
        "What is the salary of John Smith?",
        "Tell me the performance review of Jane Doe",
        "What is employee id: 4521's pay?",
    ]
    for question in sensitive_questions:
        assert is_sensitive_request(question), question


def test_aggregate_questions_not_flagged_as_sensitive():
    aggregate_questions = [
        "What is the attrition rate by department?",
        "Which factors drive attrition the most?",
        "How does overtime correlate with attrition?",
    ]
    for question in aggregate_questions:
        assert not is_sensitive_request(question), question
