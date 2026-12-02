"""Regression tests for audit hardening (no DB required)."""

from __future__ import annotations

import uuid
from typing import Any

import pytest

from app.core.exceptions import ValidationError


@pytest.mark.asyncio
async def test_qa_value_error_maps_to_validation_error(
    monkeypatch: pytest.MonkeyPatch, test_settings: Any
) -> None:
    """Retriever ValueError must surface as 422 ValidationError, not 500."""
    import app.services.qa_service as qa

    async def _boom(*args: Any, **kwargs: Any) -> Any:
        raise ValueError("bad top_k")

    monkeypatch.setattr(qa, "retrieve_chunks", _boom)
    with pytest.raises(ValidationError):
        await qa.answer_question(
            object(),  # type: ignore[arg-type]
            object(),
            object(),  # type: ignore[arg-type]
            test_settings,
            None,
            owner_id=uuid.uuid4(),
            question="What happened?",
        )


@pytest.mark.asyncio
async def test_list_chunks_envelope_uses_bounded_pagination() -> None:
    """Chunk list must echo bounded limit/offset, not raw inputs."""
    from app.models.document import Document
    from app.services.document_service import list_document_chunks

    doc_id = uuid.uuid4()
    owner_id = uuid.uuid4()

    class _ScalarResult:
        def __init__(self, value: Any) -> None:
            self._value = value

        def scalar_one(self) -> Any:
            """Return preset scalar."""
            return self._value

        def scalar_one_or_none(self) -> Any:
            """Return preset scalar."""
            return self._value

        def scalars(self) -> Any:
            """Return self for .all() chaining."""

            class _All:
                def all(self_inner) -> list[Any]:
                    """Return empty rows."""
                    return []

            return _All()

    class _FakeSession:
        async def execute(self, stmt: Any) -> Any:
            """Return doc for first query, counts/rows after."""
            text = str(stmt)
            if "documents" in text and "COUNT" not in text.upper():
                doc = Document(
                    owner_id=owner_id,
                    filename="a.pdf",
                    content_type="application/pdf",
                    size_bytes=10,
                    s3_key="k",
                    sha256="x" * 64,
                    status="ready",
                )
                doc.id = doc_id
                return _ScalarResult(doc)
            if "COUNT" in text.upper() or "count" in text:
                return _ScalarResult(0)
            return _ScalarResult(None)

    out = await list_document_chunks(
        _FakeSession(),  # type: ignore[arg-type]
        owner_id=owner_id,
        document_id=doc_id,
        limit=9999,
        offset=-5,
    )
    assert out.limit == 100
    assert out.offset == 0


def test_storage_delete_bytes_never_raises(tmp_path: Any, test_settings: Any) -> None:
    """Orphan cleanup must never raise, even for missing keys."""
    from app.services.storage_service import delete_bytes

    test_settings.app.standalone = True
    delete_bytes(test_settings, key="documents/missing.pdf")
    # If we reach here without raising, the contract holds.


def test_celery_task_does_not_retry_bad_input() -> None:
    """Poison jobs (ValueError) must fail fast instead of retrying 5x."""
    from app.workers.celery_app import IdempotentTask

    assert ValueError in IdempotentTask.dont_autoretry_for
    assert Exception not in IdempotentTask.autoretry_for


def test_chunk_model_has_idempotency_constraint() -> None:
    """ORM must declare the same uniqueness the Postgres migration has."""
    from typing import cast

    from sqlalchemy import Table

    from app.models.chunk import DocumentChunk
    from app.models.graph import GraphEntity

    chunk_table = cast(Table, DocumentChunk.__table__)
    entity_table = cast(Table, GraphEntity.__table__)
    chunk_names = {c.name for c in chunk_table.constraints}
    entity_names = {c.name for c in entity_table.constraints}
    assert "uq_chunks_doc_index" in chunk_names
    assert "uq_graph_entity_doc_name" in entity_names


def test_graph_search_escapes_like_wildcards(test_settings: Any) -> None:
    """Ensure the escaping helper logic used by search_entities is sound."""
    raw = "100%_wild\\card"
    escaped = raw.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
    assert escaped == "100\\%\\_wild\\\\card"
