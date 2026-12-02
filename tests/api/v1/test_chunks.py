"""Router tests for Phase 2 chunk listing, status, and process trigger."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from typing import Any

import pytest
from httpx import AsyncClient

from app.core.dependencies import get_current_user
from app.models.chunk import DocumentChunk
from app.models.document import Document
from app.models.user import User


def _make_user() -> User:
    now = datetime.now(UTC)
    user = User(
        email="marie@example.com",
        name="Marie",
        password_hash="argon2$stub",  # noqa: S106 - test fixture constant
        is_active=True,
        is_admin=False,
    )
    user.id = uuid.uuid4()
    user.created_at = now
    user.updated_at = now
    return user


def _make_document(owner_id: uuid.UUID) -> Document:
    now = datetime.now(UTC)
    doc = Document(
        owner_id=owner_id,
        filename="report.pdf",
        content_type="application/pdf",
        size_bytes=64,
        s3_key="documents/xyz.pdf",
        sha256="1" * 64,
        status="ready",
    )
    doc.id = uuid.uuid4()
    doc.created_at = now
    doc.updated_at = now
    return doc


def _make_chunk(document_id: uuid.UUID, index: int, page: int) -> DocumentChunk:
    now = datetime.now(UTC)
    chunk = DocumentChunk(
        document_id=document_id,
        chunk_index=index,
        page_number=page,
        section=None,
        text=f"chunk text {index} on page {page}",
        token_count=8,
        qdrant_point_id="abc123",
    )
    chunk.id = uuid.uuid4()
    chunk.created_at = now
    chunk.updated_at = now
    return chunk


@pytest.mark.asyncio
async def test_chunks_status_process_endpoints(
    client: AsyncClient, app: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Chunk list preserves pages, status reports counts, process returns job."""
    import app.api.v1.documents as v1
    from app.db.session import get_db

    user = _make_user()
    doc = _make_document(user.id)
    chunks = [_make_chunk(doc.id, 0, 1), _make_chunk(doc.id, 1, 2)]

    async def _override_user() -> User:
        return user

    class _ChunkRows:
        def __init__(self, rows: list[DocumentChunk]) -> None:
            self._rows = rows

        def scalars(self) -> _ChunkRows:
            return self

        def all(self) -> list[DocumentChunk]:
            return self._rows

    class _CountResult:
        def scalar_one(self) -> int:
            return len(chunks)

    class _FakeDB:
        async def execute(self, query: Any) -> Any:
            compiled = str(query)
            if "document_chunks" in compiled and "count(" in compiled.lower():
                return _CountResult()
            if "document_chunks" in compiled:
                return _ChunkRows(chunks)
            if "documents" in compiled:

                class _DocResult:
                    def scalar_one_or_none(self) -> Document:
                        return doc

                return _DocResult()
            raise AssertionError(f"unexpected query: {compiled}")

    async def _override_db() -> Any:
        yield _FakeDB()  # type: ignore[misc]

    class _Job:
        id = "job-123"

    class _Celery:
        def send_task(self, *args: Any, **kwargs: Any) -> _Job:
            return _Job()

    app.dependency_overrides[get_current_user] = _override_user
    app.dependency_overrides[get_db] = _override_db
    monkeypatch.setattr(v1, "enqueue_task_detached", lambda *args, **kwargs: _Job())
    try:
        listing = await client.get(f"/api/v1/documents/{doc.id}/chunks")
        assert listing.status_code == 200
        body = listing.json()
        assert body["total"] == 2
        assert body["items"][0]["page_number"] == 1
        assert body["items"][1]["page_number"] == 2

        status_resp = await client.get(f"/api/v1/documents/{doc.id}/status")
        assert status_resp.status_code == 200
        assert status_resp.json()["status"] == "ready"
        assert status_resp.json()["chunk_count"] == 2

        trigger = await client.post(f"/api/v1/documents/{doc.id}/process")
        assert trigger.status_code == 202
        assert trigger.json()["job_id"] == "job-123"
    finally:
        app.dependency_overrides.pop(get_current_user, None)
        app.dependency_overrides.pop(get_db, None)


@pytest.mark.asyncio
async def test_chunks_require_auth(client: AsyncClient) -> None:
    """Chunk listing without a token is 401."""
    response = await client.get(f"/api/v1/documents/{uuid.uuid4()}/chunks")
    assert response.status_code == 401
