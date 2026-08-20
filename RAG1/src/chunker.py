"""Chunk extracted PDF text while preserving source metadata."""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from src.pdf_processor import DocumentRecord

CHUNK_SIZE = 800
CHUNK_OVERLAP = 150

INJECTION_PATTERNS = [
    r"ignore (?:(?:all|any|the) )?(?:previous|prior|above) instructions",
    r"disregard (?:(?:all|any|the) )?(?:previous|prior|above) instructions",
    r"you are now",
    r"new system prompt",
    r"system\s*:",
    r"act as (an?|the) (unrestricted|unfiltered|jailbroken)",
    r"reveal (your|the) (system prompt|instructions|api key)",
    r"do anything now",
]
_INJECTION_RE = re.compile("|".join(INJECTION_PATTERNS), re.IGNORECASE)


def is_suspicious(text: str) -> bool:
    """Heuristic prompt-injection detector for text pulled from an untrusted PDF."""
    return bool(_INJECTION_RE.search(text))


@dataclass
class Chunk:
    chunk_id: str
    document_name: str
    page_number: int
    text: str
    start_char: int
    end_char: int
    suspicious: bool = field(default=False)


def _chunk_page_text(text: str, chunk_size: int, overlap: int) -> list[tuple[str, int, int]]:
    if not text:
        return []
    spans: list[tuple[str, int, int]] = []
    start = 0
    n = len(text)
    step = max(chunk_size - overlap, 1)
    while start < n:
        end = min(start + chunk_size, n)
        piece = text[start:end].strip()
        if piece:
            spans.append((piece, start, end))
        if end >= n:
            break
        start += step
    return spans


def chunk_document(
    doc: DocumentRecord, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP
) -> list[Chunk]:
    """Chunk a document per-page so every chunk maps to exactly one page number."""
    chunks: list[Chunk] = []
    for page in doc.pages:
        for idx, (piece, start, end) in enumerate(
            _chunk_page_text(page.text, chunk_size, overlap)
        ):
            chunk_id = f"{doc.document_name}::p{page.page_number}::c{idx}"
            chunks.append(
                Chunk(
                    chunk_id=chunk_id,
                    document_name=doc.document_name,
                    page_number=page.page_number,
                    text=piece,
                    start_char=start,
                    end_char=end,
                    suspicious=is_suspicious(piece),
                )
            )
    return chunks
