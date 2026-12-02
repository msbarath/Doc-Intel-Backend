"""Tests for structured comparison tables and clause diffs."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from typing import Any

import pytest
from httpx import AsyncClient

from app.core.dependencies import get_current_user
from app.core.exceptions import NotFoundError, ValidationError
from app.models.chunk import DocumentChunk
from app.models.document import Document
from app.models.user import User
from app.services.compare_service import build_comparison, build_diff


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


def _make_doc(owner_id: uuid.UUID, name: str) -> Document:
    now = datetime.now(UTC)
    doc = Document(
        owner_id=owner_id,
        filename=name,
        content_type="application/pdf",
        size_bytes=64,
        s3_key=f"documents/{uuid.uuid4().hex}.pdf",
        sha256="2" * 64,
        status="ready",
    )
    doc.id = uuid.uuid4()
    doc.created_at = now
    doc.updated_at = now
    return doc


def _make_chunk(
    doc_id: uuid.UUID, index: int, text: str, section: str | None, page: int
) -> DocumentChunk:
    now = datetime.now(UTC)
    chunk = DocumentChunk(
        document_id=doc_id,
        chunk_index=index,
        page_number=page,
        section=section,
        text=text,
        token_count=10,
        qdrant_point_id=uuid.uuid4().hex,
    )
    chunk.id = uuid.uuid4()
    chunk.created_at = now
    chunk.updated_at = now
    return chunk


class _Scalars:
    def __init__(self, rows: list[Any]) -> None:
        self._rows = rows

    def all(self) -> list[Any]:
        """Return all ORM rows."""
        return self._rows


class _Result:
    def __init__(self, rows: list[Any]) -> None:
        self._rows = rows

    def scalars(self) -> _Scalars:
        """Wrap rows in a scalars accessor."""
        return _Scalars(self._rows)


class _FakeSession:
    def __init__(self, docs: list[Document], chunks: list[DocumentChunk]) -> None:
        self._docs = docs
        self._chunks = chunks

    async def execute(self, query: Any) -> _Result:
        """Route document vs chunk selects to preset rows."""
        compiled = str(query)
        if "document_chunks" in compiled:
            return _Result(list(self._chunks))
        return _Result(list(self._docs))


@pytest.mark.asyncio
async def test_comparison_table_aspects_and_cells() -> None:
    """Shared and unique sections become rows; missing cells are empty."""
    user = _make_user()
    doc_a = _make_doc(user.id, "a.pdf")
    doc_b = _make_doc(user.id, "b.pdf")
    chunks = [
        _make_chunk(doc_a.id, 0, "Methods content alpha here.", "Methods", 1),
        _make_chunk(doc_a.id, 1, "Results content alpha here.", "Results", 2),
        _make_chunk(doc_b.id, 0, "Methods content beta here.", "Methods", 1),
    ]
    response = await build_comparison(
        _FakeSession([doc_a, doc_b], chunks),  # type: ignore[arg-type]
        owner_id=user.id,
        document_ids=[doc_a.id, doc_b.id],
    )
    assert [d.filename for d in response.documents] == ["a.pdf", "b.pdf"]
    assert [r.aspect for r in response.rows] == ["Methods", "Results"]
    methods = response.rows[0]
    assert methods.cells[0].excerpt.startswith("Methods content alpha")
    assert methods.cells[0].page_number == 1
    results = response.rows[1]
    assert results.cells[0].excerpt != ""
    assert results.cells[1].excerpt == ""
    assert results.cells[1].chunk_id is None
    assert len(response.citations) == 3


@pytest.mark.asyncio
async def test_comparison_rejects_single_and_missing() -> None:
    """Single-doc compare is 422; unknown docs are 404."""
    user = _make_user()
    doc = _make_doc(user.id, "a.pdf")
    with pytest.raises(ValidationError):
        await build_comparison(
            _FakeSession([doc], []),  # type: ignore[arg-type]
            owner_id=user.id,
            document_ids=[doc.id],
        )
    with pytest.raises(NotFoundError):
        await build_comparison(
            _FakeSession([doc], []),  # type: ignore[arg-type]
            owner_id=user.id,
            document_ids=[doc.id, uuid.uuid4()],
        )


@pytest.mark.asyncio
async def test_comparison_rejects_duplicate_ids() -> None:
    """Comparing a document with itself is a 422, not a vacuous table."""
    user = _make_user()
    doc = _make_doc(user.id, "a.pdf")
    with pytest.raises(ValidationError):
        await build_comparison(
            _FakeSession([doc], []),  # type: ignore[arg-type]
            owner_id=user.id,
            document_ids=[doc.id, doc.id],
        )


@pytest.mark.asyncio
async def test_diff_added_removed_modified() -> None:
    """Changed, added, and removed sentences land in the right buckets."""
    user = _make_user()
    old = _make_doc(user.id, "v1.pdf")
    new = _make_doc(user.id, "v2.pdf")
    chunks = [
        _make_chunk(old.id, 0, "Emissions were high. Costs rose.", None, 1),
        _make_chunk(new.id, 0, "Emissions were low. Costs rose. Staff grew.", None, 1),
    ]
    response = await build_diff(
        _FakeSession([old, new], chunks),  # type: ignore[arg-type]
        owner_id=user.id,
        old_document_id=old.id,
        new_document_id=new.id,
    )
    assert len(response.modified) == 1
    assert "high" in response.modified[0].old_text
    assert "low" in response.modified[0].new_text
    assert [c.text for c in response.added] == ["Staff grew."]
    assert response.removed == []
    assert response.citations, "every clause must carry evidence"


@pytest.mark.asyncio
async def test_diff_unrelated_replace_is_added_plus_removed() -> None:
    """A replace block of unrelated sentences is not a 'modification'."""
    user = _make_user()
    old = _make_doc(user.id, "v1.pdf")
    new = _make_doc(user.id, "v2.pdf")
    chunks = [
        _make_chunk(old.id, 0, "Quantum flux calibrates the sensor array.", None, 1),
        _make_chunk(new.id, 0, "Budget reviews happen every quarter.", None, 1),
    ]
    response = await build_diff(
        _FakeSession([old, new], chunks),  # type: ignore[arg-type]
        owner_id=user.id,
        old_document_id=old.id,
        new_document_id=new.id,
    )
    assert response.modified == []
    assert [c.text for c in response.removed] == ["Quantum flux calibrates the sensor array."]
    assert [c.text for c in response.added] == ["Budget reviews happen every quarter."]


@pytest.mark.asyncio
async def test_diff_identical_and_same_id() -> None:
    """Identical versions diff empty; same ID is 422."""
    user = _make_user()
    old = _make_doc(user.id, "v1.pdf")
    new = _make_doc(user.id, "v2.pdf")
    chunks = [
        _make_chunk(old.id, 0, "Same sentence here.", None, 1),
        _make_chunk(new.id, 0, "Same sentence here.", None, 1),
    ]
    response = await build_diff(
        _FakeSession([old, new], chunks),  # type: ignore[arg-type]
        owner_id=user.id,
        old_document_id=old.id,
        new_document_id=new.id,
    )
    assert response.added == [] and response.removed == [] and response.modified == []
    with pytest.raises(ValidationError):
        await build_diff(
            _FakeSession([old], []),  # type: ignore[arg-type]
            owner_id=user.id,
            old_document_id=old.id,
            new_document_id=old.id,
        )


@pytest.mark.asyncio
async def test_compare_routers_require_auth_and_shape(
    client: AsyncClient, app: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Compare/diff endpoints need auth and return structured bodies."""
    import app.api.v1.compare as v1
    from app.schemas.compare import CompareResponse, DiffResponse

    doc_id, other = uuid.uuid4(), uuid.uuid4()
    assert (
        await client.post("/api/v1/compare/table", json={"document_ids": [str(doc_id), str(other)]})
    ).status_code == 401
    assert (
        await client.post(
            "/api/v1/compare/diff",
            json={"old_document_id": str(doc_id), "new_document_id": str(other)},
        )
    ).status_code == 401

    user = _make_user()

    async def _override_user() -> User:
        return user

    async def _stub_table(*args: Any, **kwargs: Any) -> CompareResponse:
        return CompareResponse(documents=[], rows=[], citations=[])

    async def _stub_diff(*args: Any, **kwargs: Any) -> DiffResponse:
        return DiffResponse(added=[], removed=[], modified=[], citations=[])

    app.dependency_overrides[get_current_user] = _override_user
    monkeypatch.setattr(v1, "build_comparison", _stub_table)
    monkeypatch.setattr(v1, "build_diff", _stub_diff)
    try:
        table = await client.post(
            "/api/v1/compare/table", json={"document_ids": [str(doc_id), str(other)]}
        )
        assert table.status_code == 200
        assert table.json()["rows"] == []
        diff = await client.post(
            "/api/v1/compare/diff",
            json={"old_document_id": str(doc_id), "new_document_id": str(other)},
        )
        assert diff.status_code == 200
        assert diff.json()["modified"] == []
    finally:
        app.dependency_overrides.pop(get_current_user, None)
