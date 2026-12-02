"""Tests for the pure processing plan and vector helpers."""

from __future__ import annotations

import io
import uuid

import pytest

from app.rag.embeddings import HashEmbeddings
from app.services.processing_service import build_process_plan
from app.services.vector_service import collection_name, deterministic_point_id


def _make_docx(paragraphs: list[str]) -> bytes:
    import docx

    document = docx.Document()
    for para in paragraphs:
        document.add_paragraph(para)
    buffer = io.BytesIO()
    document.save(buffer)
    return buffer.getvalue()


def test_build_plan_docx_end_to_end() -> None:
    """DOCX bytes produce aligned chunks + deterministic Qdrant points."""
    data = _make_docx(["Climate report 2024.", "Emissions fell by twelve percent."])
    document_id = uuid.uuid4()
    owner_id = uuid.uuid4()
    plan = build_process_plan(
        document_id=document_id,
        owner_id=owner_id,
        filename="report.docx",
        data=data,
        embeddings=HashEmbeddings(),
    )
    assert plan.chunks and plan.points
    assert len(plan.chunks) == len(plan.points)
    assert plan.dimension == 128
    first = plan.points[0]
    assert isinstance(first, dict)
    assert first["id"] == deterministic_point_id(document_id, 0)
    payload = first["payload"]
    assert isinstance(payload, dict)
    assert payload["owner_id"] == str(owner_id)
    assert payload["document_id"] == str(document_id)


def test_build_plan_deterministic_ids() -> None:
    """Same input twice yields identical point IDs (idempotent upserts)."""
    data = _make_docx(["Stable content paragraph one."])
    document_id = uuid.uuid4()
    owner_id = uuid.uuid4()
    first = build_process_plan(
        document_id=document_id,
        owner_id=owner_id,
        filename="a.docx",
        data=data,
        embeddings=HashEmbeddings(),
    )
    second = build_process_plan(
        document_id=document_id,
        owner_id=owner_id,
        filename="a.docx",
        data=data,
        embeddings=HashEmbeddings(),
    )
    assert [p["id"] for p in first.points] == [p["id"] for p in second.points]


def test_build_plan_empty_text_raises() -> None:
    """Documents with no extractable text raise loudly."""
    import docx

    document = docx.Document()
    buffer = io.BytesIO()
    document.save(buffer)
    with pytest.raises(ValueError, match="No extractable text"):
        build_process_plan(
            document_id=uuid.uuid4(),
            owner_id=uuid.uuid4(),
            filename="empty.docx",
            data=buffer.getvalue(),
            embeddings=HashEmbeddings(),
        )


def test_collection_name_prefix() -> None:
    """Collection names honor the configured prefix."""
    assert collection_name("docint") == "docint_chunks"
    assert collection_name("") == "document_chunks"
    assert collection_name("  ") == "document_chunks"


def test_deterministic_point_id_stable() -> None:
    """Point IDs are stable per document+index and differ across indices."""
    document_id = uuid.uuid4()
    assert deterministic_point_id(document_id, 0) == deterministic_point_id(document_id, 0)
    assert deterministic_point_id(document_id, 0) != deterministic_point_id(document_id, 1)
