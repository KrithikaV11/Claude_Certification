"""Append-only JSONL logging of query/sources/answer/governance/timestamp."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from src.governance import GovernanceResult
from src.rag import AnswerResult

LOG_PATH = Path(__file__).resolve().parent.parent / "logs" / "query_log.jsonl"


def log_query(result: AnswerResult, governance: GovernanceResult) -> None:
    """Log a single Q&A turn. Never includes secrets/credentials."""
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    entry = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "query": result.question,
        "answer": result.answer,
        "sources": [
            {"document_name": c["document_name"], "page_number": c["page_number"]}
            for c in result.citations
        ],
        "governance": {
            "groundedness": governance.groundedness,
            "source_citation": governance.source_citation,
            "prompt_injection": governance.prompt_injection,
            "sensitive_data": governance.sensitive_data,
            "hallucination_risk": governance.hallucination_risk,
            "overall": governance.overall,
        },
    }
    with LOG_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")
