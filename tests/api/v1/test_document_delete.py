"""Service-level tests for document deletion."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from typing import Any
from unittest.mock import MagicMock

import pytest

from app.core.exceptions import NotFoundError
from app.core.settings import Settings
from app.models.chunk import DocumentChunk
from app.models.document import Document
from app.models.user import User
from app.services import document_service as doc_svc
from app.services import storage_service as storage_svc
from app.services.document_service import delete_document


def _make_user() -> User:
    now = datetime.now(UTC)
    user = User(
        email="owner@example.com",
        name="Owner",
        password_hash="argon2$stub",  # noqa: S106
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
        filename="x.pdf",
        content_type="application/pdf",
        size_bytes=10,
        s3_key="documents/x.pdf",
        sha256="0" * 64,
        status="ready",
    )
    doc.id = uuid.uuid4()
    doc.created_at = now
    doc.updated_at = now
    return doc


def _make_chunk(document_id: uuid.UUID, idx: int) -> DocumentChunk:
    chunk = DocumentChunk(
        document_id=document_id,
        chunk_index=idx,
        page_number=1,
        section=None,
        text=f"chunk {idx}",
        token_count=4,
        qdrant_point_id=f"p-{idx}",
    )
    chunk.id = uuid.uuid4()
    return chunk


class _FakeResult:
    def __init__(self, rows: list[Any]) -> None:
        self._rows = rows

    def all(self) -> list[Any]:
        return self._rows

    def scalar_one_or_none(self) -> Any:
        if not self._rows:
            return None
        return self._rows[0][0] if isinstance(self._rows[0], tuple) else self._rows[0]


class _FakeSession:
    """Mimic enough of the SQLAlchemy session surface for delete_document."""

    def __init__(self, doc: Document | None, chunks: list[DocumentChunk]) -> None:
        self._doc = doc
        self._chunks = chunks
        self.committed = False
        self.deleted: list[Any] = []
        # Each execute call consumes a pre-queued result. We use a small
        # queue so successive calls (lookup, then point-id fetch) return
        # the right data. The service reads stored qdrant_point_id values
        # (never the DB chunk UUIDs) for targeted vector cleanup.
        self._result_queue: list[_FakeResult] = []
        if doc is not None:
            self._result_queue.append(_FakeResult([(doc,)]))
        else:
            self._result_queue.append(_FakeResult([]))
        self._result_queue.append(_FakeResult([(c.qdrant_point_id,) for c in chunks]))

    async def execute(self, _query: Any) -> _FakeResult:
        if not self._result_queue:
            return _FakeResult([])
        return self._result_queue.pop(0)

    async def delete(self, obj: Any) -> None:
        self.deleted.append(obj)

    async def commit(self) -> None:
        self.committed = True

    async def refresh(self, _obj: Any) -> None:
        return None


@pytest.mark.asyncio
async def test_delete_document_unknown_raises_404(
    test_settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Deleting an unknown document raises NotFoundError without touching storage."""
    user = _make_user()
    session = _FakeSession(doc=None, chunks=[])
    storage_calls: list[Any] = []

    def _storage(*_args: Any, **_kwargs: Any) -> None:
        storage_calls.append(_kwargs.get("key"))

    monkeypatch.setattr(storage_svc, "delete_bytes", _storage)
    monkeypatch.setattr(doc_svc.asyncio, "to_thread", lambda fn, *a, **kw: _storage(*a, **kw))

    with pytest.raises(NotFoundError):
        await delete_document(session, test_settings, owner_id=user.id, document_id=uuid.uuid4())  # type: ignore[arg-type]
    assert session.deleted == []
    assert storage_calls == []


@pytest.mark.asyncio
async def test_delete_document_owned_succeeds(
    test_settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Owner-scoped delete removes the row and best-effort cleans qdrant+storage."""
    user = _make_user()
    doc = _make_document(user.id)
    chunk = _make_chunk(doc.id, 0)
    session = _FakeSession(doc=doc, chunks=[chunk])
    qdrant = MagicMock()
    qdrant.delete = MagicMock()
    storage_calls: list[str] = []

    def _storage(*_args: Any, **kwargs: Any) -> None:
        storage_calls.append(kwargs.get("key", ""))

    monkeypatch.setattr(storage_svc, "delete_bytes", _storage)
    monkeypatch.setattr(doc_svc.asyncio, "to_thread", lambda fn, *a, **kw: _storage(*a, **kw))

    await delete_document(
        session,  # type: ignore[arg-type]
        test_settings,
        owner_id=user.id,
        document_id=doc.id,
        qdrant=qdrant,
    )

    assert session.committed is True
    assert session.deleted == [doc]
    # Targeted ID delete + filter reconciliation fallback both run, so no
    # vectors leak even if one pass misses legacy/partial points.
    assert qdrant.delete.call_count == 2
    assert storage_calls == [doc.s3_key]


@pytest.mark.asyncio
async def test_delete_document_cleans_qdrant_by_stored_point_ids(
    test_settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Targeted delete uses the exact stored point IDs plus a filter fallback.

    Regression: the old path passed DB chunk UUIDs (unrelated random IDs),
    so Qdrant deletes were no-ops and vectors leaked. The service must pass
    the persisted qdrant_point_id values and always run the document-id
    filter reconciliation afterwards.
    """
    from app.services import vector_service as vec_svc

    user = _make_user()
    doc = _make_document(user.id)
    chunk = _make_chunk(doc.id, 0)
    session = _FakeSession(doc=doc, chunks=[chunk])
    qdrant = MagicMock()
    captured: dict[str, Any] = {}

    def _fake_delete_by_ids(client: Any, *, collection: str, point_ids: list[Any]) -> int:
        captured["collection"] = collection
        captured["point_ids"] = list(point_ids)
        return len(point_ids)

    def _fake_delete_by_filter(client: Any, *, collection: str, document_id: Any) -> int:
        captured["filter_collection"] = collection
        captured["filter_document_id"] = document_id
        return 0

    monkeypatch.setattr(vec_svc, "delete_document_points_by_ids", _fake_delete_by_ids)
    monkeypatch.setattr(vec_svc, "delete_document_points", _fake_delete_by_filter)
    monkeypatch.setattr(storage_svc, "delete_bytes", lambda *a, **kw: None)
    monkeypatch.setattr(doc_svc.asyncio, "to_thread", lambda fn, *a, **kw: None)

    await delete_document(
        session,  # type: ignore[arg-type]
        test_settings,
        owner_id=user.id,
        document_id=doc.id,
        qdrant=qdrant,
    )
    # Exact deterministic IDs — notably NOT the DB chunk UUID.
    assert captured["point_ids"] == [chunk.qdrant_point_id]
    assert chunk.id not in captured["point_ids"]
    assert str(captured["collection"]).endswith("chunks")
    # Reconciliation fallback always runs with the document id.
    assert captured["filter_document_id"] == doc.id
    assert str(captured["filter_collection"]).endswith("chunks")
