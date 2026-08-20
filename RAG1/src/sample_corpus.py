"""Generates a small bundled sample PDF corpus, used by the Evaluation benchmark and tests."""
from __future__ import annotations

import fitz  # PyMuPDF


def _make_pdf(pages_text: list[str]) -> bytes:
    doc = fitz.open()
    for text in pages_text:
        page = doc.new_page()
        rect = fitz.Rect(72, 72, page.rect.width - 72, page.rect.height - 72)
        page.insert_textbox(rect, text, fontsize=12, fontname="helv")
    data = doc.tobytes()
    doc.close()
    return data


def build_sample_documents() -> list[tuple[str, bytes]]:
    """Returns [(filename, pdf_bytes), ...] for a small two-document benchmark corpus."""
    handbook_pages = [
        "Employee Handbook - Leave Policy\n\n"
        "Employees are entitled to 20 days of paid annual leave per year. "
        "Leave requests must be submitted at least 2 weeks in advance to the manager.",
        "Employee Handbook - Probation\n\n"
        "The probation period for new employees is 90 days. Performance reviews "
        "occur every 6 months after the probation period ends.",
    ]
    security_pages = [
        "Security Policy - Authentication\n\n"
        "All employees must use two-factor authentication for company accounts. "
        "Passwords must be changed every 90 days.",
        "Security Policy - Data Handling\n\n"
        "Confidential data must not be shared over personal email. Violations of "
        "this policy may result in termination of employment.",
    ]
    return [
        ("employee_handbook.pdf", _make_pdf(handbook_pages)),
        ("security_policy.pdf", _make_pdf(security_pages)),
    ]
