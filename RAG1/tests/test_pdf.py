import fitz

from src.pdf_processor import extract_pdf, validate_pdf


def _make_pdf(pages_text):
    doc = fitz.open()
    for text in pages_text:
        page = doc.new_page()
        rect = fitz.Rect(72, 72, page.rect.width - 72, page.rect.height - 72)
        page.insert_textbox(rect, text, fontsize=12)
    data = doc.tobytes()
    doc.close()
    return data


def test_valid_single_page_pdf():
    data = _make_pdf(["Hello world, this is page one."])
    ok, reason = validate_pdf(data, "doc.pdf")
    assert ok, reason
    doc = extract_pdf(data, "doc.pdf")
    assert doc.status == "indexed"
    assert doc.num_pages == 1
    assert "Hello world" in doc.pages[0].text


def test_valid_multi_page_pdf():
    data = _make_pdf(["Page one content.", "Page two content."])
    doc = extract_pdf(data, "multi.pdf")
    assert doc.status == "indexed"
    assert doc.num_pages == 2
    assert doc.pages[0].page_number == 1
    assert doc.pages[1].page_number == 2


def test_corrupted_pdf():
    data = b"%PDF-1.4 this is not a real pdf structure" + b"\x00" * 20
    doc = extract_pdf(data, "bad.pdf")
    assert doc.status == "invalid"


def test_empty_pdf_no_text():
    doc_obj = fitz.open()
    doc_obj.new_page()  # blank page, no text inserted
    data = doc_obj.tobytes()
    doc_obj.close()

    doc = extract_pdf(data, "empty.pdf")
    assert doc.status == "empty"


def test_unsupported_file_type():
    ok, reason = validate_pdf(b"just some text", "notes.txt")
    assert not ok
    assert "Unsupported file type" in reason


def test_oversized_file_rejected():
    from src.pdf_processor import MAX_PDF_SIZE_BYTES

    huge = b"%PDF-1.4" + b"0" * (MAX_PDF_SIZE_BYTES + 1)
    ok, reason = validate_pdf(huge, "huge.pdf")
    assert not ok
    assert "size limit" in reason
