"""PDF validation and text/metadata extraction (PyMuPDF)."""
from __future__ import annotations

from dataclasses import dataclass, field

import fitz  # PyMuPDF

MAX_PDF_SIZE_BYTES = 50 * 1024 * 1024  # 50 MB


@dataclass
class PageRecord:
    page_number: int  # 1-indexed
    text: str


@dataclass
class DocumentRecord:
    document_name: str
    pages: list[PageRecord] = field(default_factory=list)
    status: str = "invalid"  # "indexed" | "empty" | "invalid"
    reason: str = ""

    @property
    def num_pages(self) -> int:
        return len(self.pages)


def validate_pdf(file_bytes: bytes, filename: str) -> tuple[bool, str]:
    """Validate file type and size before attempting extraction."""
    if not filename.lower().endswith(".pdf"):
        return False, "Unsupported file type (expected .pdf)."
    if not file_bytes:
        return False, "File is empty."
    if len(file_bytes) > MAX_PDF_SIZE_BYTES:
        return False, f"File exceeds the {MAX_PDF_SIZE_BYTES // (1024 * 1024)}MB size limit."
    if not file_bytes.lstrip()[:5].startswith(b"%PDF-"):
        return False, "File is not a valid PDF (missing %PDF header)."
    try:
        doc = fitz.open(stream=file_bytes, filetype="pdf")
        doc.close()
    except Exception as exc:  # noqa: BLE001 - surface any parse failure as invalid
        return False, f"Corrupted or unreadable PDF: {exc}"
    return True, ""


def extract_pdf(file_bytes: bytes, filename: str) -> DocumentRecord:
    """Validate and extract per-page text/metadata from a PDF."""
    ok, reason = validate_pdf(file_bytes, filename)
    if not ok:
        return DocumentRecord(document_name=filename, status="invalid", reason=reason)

    doc = fitz.open(stream=file_bytes, filetype="pdf")
    pages: list[PageRecord] = []
    try:
        for i, page in enumerate(doc):
            text = page.get_text("text").strip()
            pages.append(PageRecord(page_number=i + 1, text=text))
    finally:
        doc.close()

    has_text = any(p.text for p in pages)
    if not has_text:
        return DocumentRecord(
            document_name=filename,
            pages=pages,
            status="empty",
            reason="No extractable text found (scanned/image-only PDF?).",
        )

    return DocumentRecord(document_name=filename, pages=pages, status="indexed")


def render_page_image(file_bytes: bytes, page_number: int, zoom: float = 1.5) -> bytes:
    """Render a single page (1-indexed) to PNG bytes for preview."""
    doc = fitz.open(stream=file_bytes, filetype="pdf")
    try:
        page = doc[page_number - 1]
        pix = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom))
        return pix.tobytes("png")
    finally:
        doc.close()
