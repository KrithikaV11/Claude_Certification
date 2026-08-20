"""Privacy, security, and compliance guardrails (DPDP Act: data minimization, purpose
limitation, audit logging). Anything that leaves the process boundary to the LLM must
pass through redact_pii first; anything a user asks about must pass is_sensitive_request.
"""
import re
from datetime import datetime, timezone
from typing import Any

import pandas as pd

from src.config import AUDIT_LOG_PATH, PII_COLUMNS

# Patterns suggesting the user wants data tied to a specific, named individual rather
# than an aggregate/statistical view of the workforce.
_NAMED_PERSON_PATTERNS = [
    r"\bwhat(?:'s| is) [A-Z][a-z]+ [A-Z][a-z]+'s\b",
    r"\b(salary|income|pay|address|phone|email|ssn|performance review)\s+of\s+[A-Z][a-z]+\b",
    r"\bemployee\s*id\s*[:#]?\s*\d+\b",
    r"\b[A-Z][a-z]+ [A-Z][a-z]+'s (salary|income|pay|address|phone|email|performance)\b",
]


def redact_pii(df: pd.DataFrame) -> pd.DataFrame:
    """Drop direct-identifier columns. Only aggregate stats should ever reach the LLM."""
    cols_to_drop = [c for c in df.columns if c in PII_COLUMNS]
    return df.drop(columns=cols_to_drop, errors="ignore")


def is_sensitive_request(question: str) -> bool:
    """True if the question asks for individually-identifiable data rather than aggregates."""
    return any(re.search(pattern, question, flags=re.IGNORECASE) for pattern in _NAMED_PERSON_PATTERNS)


def audit_log(event: str, detail: dict[str, Any] | None = None) -> None:
    """Append a PII-free audit trail entry. Caller is responsible for not passing raw PII in detail."""
    timestamp = datetime.now(timezone.utc).isoformat()
    line = f"{timestamp} | {event} | {detail or {}}\n"
    with AUDIT_LOG_PATH.open("a") as f:
        f.write(line)
