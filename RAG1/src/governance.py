"""Rule-based governance checks run on every generated answer."""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from src.rag import INSUFFICIENT_INFO_MESSAGE, AnswerResult

_STOPWORDS = {
    "the", "a", "an", "is", "are", "was", "were", "of", "to", "in", "on", "for",
    "and", "or", "it", "this", "that", "as", "by", "with", "at", "be", "from",
    "you", "your", "i", "we", "they", "he", "she", "not", "do", "does", "can",
    "will", "if", "no", "yes",
}

_WORD_RE = re.compile(r"[a-z0-9]+")

_SENSITIVE_PATTERNS = {
    "email": re.compile(r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}"),
    "ssn": re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
    "credit_card": re.compile(r"\b(?:\d[ -]?){13,16}\b"),
    "phone": re.compile(r"\b(\+?\d{1,2}[ -]?)?\(?\d{3}\)?[ -]?\d{3}[ -]?\d{4}\b"),
}


def _content_tokens(text: str) -> set[str]:
    return {w for w in _WORD_RE.findall(text.lower()) if w not in _STOPWORDS and len(w) > 2}


def score_groundedness(answer: str, context_text: str) -> float:
    """Fraction of the answer's content tokens that also appear in the retrieved context."""
    answer_tokens = _content_tokens(answer)
    if not answer_tokens:
        return 1.0
    context_tokens = _content_tokens(context_text)
    if not context_tokens:
        return 0.0
    overlap = answer_tokens & context_tokens
    return len(overlap) / len(answer_tokens)


def _label_from_score(score: float) -> str:
    if score >= 0.6:
        return "PASS"
    if score >= 0.3:
        return "REVIEW"
    return "FAIL"


def _hallucination_risk(score: float) -> str:
    if score >= 0.6:
        return "LOW"
    if score >= 0.3:
        return "MEDIUM"
    return "HIGH"


def detect_sensitive_data(text: str) -> list[str]:
    return [name for name, pattern in _SENSITIVE_PATTERNS.items() if pattern.search(text)]


@dataclass
class GovernanceResult:
    groundedness: str
    groundedness_score: float
    source_citation: str
    prompt_injection: str
    sensitive_data: str
    hallucination_risk: str
    overall: str
    details: dict = field(default_factory=dict)


def run_governance(result: AnswerResult) -> GovernanceResult:
    is_fallback = result.fallback or result.answer.strip().rstrip(".") == (
        INSUFFICIENT_INFO_MESSAGE.rstrip(".")
    )

    if is_fallback:
        groundedness_score = 1.0
    else:
        context_text = " ".join(r.chunk.text for r in result.used_chunks)
        groundedness_score = score_groundedness(result.answer, context_text)

    groundedness_label = "PASS" if is_fallback else _label_from_score(groundedness_score)
    hallucination = "LOW" if is_fallback else _hallucination_risk(groundedness_score)

    if is_fallback:
        source_citation = "PASS"
    else:
        source_citation = "PASS" if result.citations else "FAIL"

    suspicious_used = any(r.chunk.suspicious for r in result.used_chunks)
    prompt_injection = "REVIEW" if suspicious_used else "PASS"

    sensitive_hits = detect_sensitive_data(result.answer)
    sensitive_data = "FAIL" if sensitive_hits else "PASS"

    labels = [groundedness_label, source_citation, prompt_injection, sensitive_data]
    if "FAIL" in labels:
        overall = "FAIL"
    elif "REVIEW" in labels:
        overall = "REVIEW"
    else:
        overall = "PASS"

    return GovernanceResult(
        groundedness=groundedness_label,
        groundedness_score=groundedness_score,
        source_citation=source_citation,
        prompt_injection=prompt_injection,
        sensitive_data=sensitive_data,
        hallucination_risk=hallucination,
        overall=overall,
        details={"sensitive_hits": sensitive_hits, "suspicious_used": suspicious_used},
    )
