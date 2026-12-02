"""Real multi-page PDF extraction test with a generated PDF (needs pypdf)."""

from __future__ import annotations

import pytest

pypdf = pytest.importorskip("pypdf", reason="pypdf not installed")


def make_pdf(page_texts: list[str]) -> bytes:
    """Build a minimal multi-page PDF with one text line per page.

    Object offsets for the xref table are computed dynamically so the
    file is always valid regardless of content length.
    """
    kids: list[str] = []
    obj_no = 3
    stream_nos: list[int] = []
    for _ in page_texts:
        kids.append(f"{obj_no} 0 R")
        stream_nos.append(obj_no + 1)
        obj_no += 2
    font_no = obj_no
    catalog = b"<< /Type /Catalog /Pages 2 0 R >>"
    pages = (f"<< /Type /Pages /Kids [{' '.join(kids)}] /Count {len(page_texts)} >>").encode(
        "latin-1"
    )
    bodies: dict[int, bytes] = {1: catalog, 2: pages}
    for i, raw_text in enumerate(page_texts):
        page_no = 3 + 2 * i
        stream_no = page_no + 1
        escaped = raw_text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        stream = f"BT /F1 24 Tf 72 720 Td ({escaped}) Tj ET".encode("latin-1")
        bodies[page_no] = (
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 {font_no} 0 R >> >> "
            f"/Contents {stream_no} 0 R >>"
        ).encode("latin-1")
        bodies[stream_no] = (
            b"<< /Length " + str(len(stream)).encode() + b" >>\nstream\n" + stream + b"\nendstream"
        )
    bodies[font_no] = b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"

    out = bytearray(b"%PDF-1.4\n")
    offsets: dict[int, int] = {}
    for number in sorted(bodies):
        offsets[number] = len(out)
        out += f"{number} 0 obj\n".encode("latin-1") + bodies[number] + b"\nendobj\n"
    xref_at = len(out)
    count = max(bodies) + 1
    out += f"xref\n0 {count}\n".encode("latin-1")
    out += b"0000000000 65535 f \n"
    for number in range(1, count):
        out += f"{offsets[number]:010d} 00000 n \n".encode("latin-1")
    out += (f"trailer\n<< /Size {count} /Root 1 0 R >>\nstartxref\n{xref_at}\n%%EOF").encode(
        "latin-1"
    )
    return bytes(out)


def test_multipage_pdf_pages_and_chunks() -> None:
    """Phase 2 done criterion: a 3-page PDF yields paginated chunks with pages."""
    from app.rag.chunking import chunk_pages
    from app.rag.extraction import extract_pdf_pages

    data = make_pdf(
        [
            "Alpha report introduction page one.",
            "Beta methods discussion page two.",
            "Gamma conclusion remarks page three.",
        ]
    )
    pages = extract_pdf_pages(data)
    assert len(pages) == 3
    assert [p.page_number for p in pages] == [1, 2, 3]
    assert "Alpha" in pages[0].text
    assert "Beta" in pages[1].text
    assert "Gamma" in pages[2].text
    assert all(not p.ocr_used for p in pages)

    chunks = chunk_pages(pages, max_chars=2000)
    assert chunks, "readable pages must produce chunks"
    by_page = {c.page_number for c in chunks}
    assert by_page == {1, 2, 3}
    assert any("Alpha" in c.text for c in chunks if c.page_number == 1)
    assert any("Gamma" in c.text for c in chunks if c.page_number == 3)


def test_process_plan_over_pdf() -> None:
    """Full plan over PDF bytes keeps chunk/point alignment and page order."""
    import uuid

    from app.rag.embeddings import HashEmbeddings
    from app.services.processing_service import build_process_plan

    data = make_pdf(["First page findings.", "Second page findings."])
    plan = build_process_plan(
        document_id=uuid.uuid4(),
        owner_id=uuid.uuid4(),
        filename="study.pdf",
        data=data,
        embeddings=HashEmbeddings(),
    )
    assert len(plan.chunks) == len(plan.points) >= 2
    assert [c.page_number for c in plan.chunks] == sorted(
        c.page_number for c in plan.chunks if c.page_number is not None
    )
