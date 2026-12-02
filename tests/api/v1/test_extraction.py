"""Tests for extraction dispatch, DOCX path, and graceful degradation."""

from __future__ import annotations

import io

import pytest

from app.rag.extraction import extract_docx_pages, extract_pages


def _make_docx(paragraphs: list[str]) -> bytes:
    import docx

    document = docx.Document()
    for para in paragraphs:
        document.add_paragraph(para)
    buffer = io.BytesIO()
    document.save(buffer)
    return buffer.getvalue()


def test_docx_roundtrip_preserves_text() -> None:
    """A generated DOCX extracts its paragraphs on one logical page."""
    data = _make_docx(["Hello world", "Second paragraph here"])
    pages = extract_docx_pages(data)
    assert len(pages) == 1
    assert "Hello world" in pages[0].text
    assert "Second paragraph" in pages[0].text
    # Flow layout has no pages: never fabricate "p.1" provenance.
    assert pages[0].page_number is None


def test_docx_tables_included() -> None:
    """DOCX table cells are included pipe-joined."""
    import docx

    document = docx.Document()
    document.add_paragraph("Intro")
    table = document.add_table(rows=1, cols=2)
    table.cell(0, 0).text = "Alpha"
    table.cell(0, 1).text = "Beta"
    buffer = io.BytesIO()
    document.save(buffer)
    pages = extract_docx_pages(buffer.getvalue())
    assert "Alpha | Beta" in pages[0].text


def test_empty_and_unsupported_raise() -> None:
    """Empty input and unknown extensions raise ValueError."""
    with pytest.raises(ValueError, match="empty"):
        extract_pages(filename="a.pdf", data=b"")
    with pytest.raises(ValueError, match="Unsupported"):
        extract_pages(filename="malware.bin", data=b"hello")


def test_txt_extraction_and_binary_rejection() -> None:
    """Plain text files extract cleanly; NUL-byte binary payloads are rejected."""
    pages = extract_pages(filename="notes.txt", data=b"Line one\nLine two")
    assert len(pages) == 1
    assert pages[0].page_number is None
    assert "Line one" in pages[0].text
    with pytest.raises(ValueError, match="binary"):
        extract_pages(filename="fake.txt", data=b"\x7fELF\x00\x01\x02")


def test_docx_zip_bomb_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    """DOCX archives exceeding uncompressed size bounds raise ValueError."""
    import zipfile

    from app.rag import extraction

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("word/document.xml", "hello")
    monkeypatch.setattr(extraction, "_MAX_DOCX_UNCOMPRESSED_BYTES", 2)
    with pytest.raises(ValueError, match="uncompressed size limit"):
        extract_pages(filename="bomb.docx", data=buf.getvalue())


def test_corrupt_pdf_raises_value_error() -> None:
    """Garbage PDF bytes raise ValueError (never a raw library error)."""
    with pytest.raises(ValueError):
        extract_pages(filename="bad.pdf", data=b"this is not a pdf at all" * 10)


def test_image_without_tesseract_degrades() -> None:
    """Image extraction without an OCR binary returns flags, not crashes."""
    from PIL import Image

    image = Image.new("RGB", (32, 32), color="white")
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    pages = extract_pages(filename="scan.png", data=buffer.getvalue())
    assert len(pages) == 1
    # Images have no pages: citations must render "page —", never "p.1".
    assert pages[0].page_number is None
    assert isinstance(pages[0].ocr_attempted, bool)
