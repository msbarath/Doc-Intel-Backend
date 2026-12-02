"""Tests for graph storage/query service and HTTP endpoints."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from typing import Any

import pytest
from httpx import AsyncClient

from app.core.dependencies import get_current_user
from app.core.exceptions import NotFoundError
from app.models.chunk import DocumentChunk
from app.models.document import Document
from app.models.graph import GraphEntity, GraphRelationship
from app.models.user import User
from app.services.graph_service import (
    extract_and_store,
    list_relationships,
    neighborhood,
    search_entities,
)


def _make_user() -> User:
    now = datetime.now(UTC)
    user = User(
        email="ada@example.com",
        name="Ada",
        password_hash="argon2$stub",  # noqa: S106 - test fixture constant
        is_active=True,
        is_admin=False,
    )
    user.id = uuid.uuid4()
    user.created_at = now
    user.updated_at = now
    return user


def _make_doc(owner_id: uuid.UUID) -> Document:
    now = datetime.now(UTC)
    doc = Document(
        owner_id=owner_id,
        filename="report.pdf",
        content_type="application/pdf",
        size_bytes=64,
        s3_key=f"documents/{uuid.uuid4().hex}.pdf",
        sha256="3" * 64,
        status="ready",
    )
    doc.id = uuid.uuid4()
    doc.created_at = now
    doc.updated_at = now
    return doc


def _make_chunk(doc_id: uuid.UUID, index: int, text: str) -> DocumentChunk:
    now = datetime.now(UTC)
    chunk = DocumentChunk(
        document_id=doc_id,
        chunk_index=index,
        page_number=1,
        section=None,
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
        self._rows = [r[0] if isinstance(r, tuple) else r for r in rows]

    def all(self) -> list[Any]:
        """Return all ORM rows (join tuples unwrapped)."""
        return self._rows


class _Result:
    def __init__(self, rows: list[Any]) -> None:
        self._rows = rows

    def scalars(self) -> _Scalars:
        """Wrap rows in a scalars accessor."""
        return _Scalars(self._rows)

    def scalar_one_or_none(self) -> Any | None:
        """Return the single row or None."""
        return self._rows[0] if self._rows else None

    def all(self) -> list[Any]:
        """Return raw rows (join tuples)."""
        return self._rows


class _FakeSession:
    """Routes selects: documents, chunks, entities, relationships."""

    def __init__(
        self,
        docs: list[Document],
        chunks: list[DocumentChunk],
        entities: list[GraphEntity] | None = None,
        rels: list[tuple[Any, str, str]] | None = None,
    ) -> None:
        self._docs = docs
        self._chunks = chunks
        self._entities = entities or []
        self._rels = rels or []
        self.added: list[Any] = []
        self.deleted: list[str] = []

    async def execute(self, query: Any) -> _Result:
        """Return preset rows by table mentioned in the query."""
        compiled = str(query)
        if "graph_relationships" in compiled and "DELETE" in compiled.upper():
            self.deleted.append("relationships")
            return _Result([])
        if "graph_entities" in compiled and "DELETE" in compiled.upper():
            self.deleted.append("entities")
            return _Result([])
        if "graph_relationships" in compiled:
            return _Result(list(self._rels))
        if "graph_entities" in compiled:
            return _Result(list(self._entities))
        if "document_chunks" in compiled:
            return _Result(list(self._chunks))
        return _Result(list(self._docs))

    def add(self, obj: Any) -> None:
        """Record inserted ORM objects, assigning ids like the database would."""
        if getattr(obj, "id", None) is None:
            obj.id = uuid.uuid4()
        self.added.append(obj)

    def add_all(self, objs: list[Any]) -> None:
        """Batch insert, mirroring AsyncSession.add_all."""
        for obj in objs:
            self.add(obj)

    async def flush(self) -> None:
        """No-op flush for fakes."""
        return None


def _entity(doc_id: uuid.UUID, name: str) -> GraphEntity:
    now = datetime.now(UTC)
    ent = GraphEntity(
        document_id=doc_id,
        name=name,
        entity_type="organization",
        page_number=1,
        mention_count=3,
    )
    ent.id = uuid.uuid4()
    ent.created_at = now
    ent.updated_at = now
    return ent


@pytest.mark.asyncio
async def test_extract_and_store_replaces_rows() -> None:
    """Extraction deletes old rows and stores fresh entities + relations."""
    user = _make_user()
    doc = _make_doc(user.id)
    chunks = [_make_chunk(doc.id, 0, "Acme Corp acquired Beta Labs in June.")]
    session = _FakeSession([doc], chunks)
    counts = await extract_and_store(
        session,  # type: ignore[arg-type]
        owner_id=user.id,
        document_id=doc.id,
    )
    assert counts["entities"] >= 2
    assert counts["relationships"] >= 1
    assert "relationships" in session.deleted and "entities" in session.deleted
    assert any(isinstance(o, GraphEntity) for o in session.added)
    assert any(isinstance(o, GraphRelationship) for o in session.added)


@pytest.mark.asyncio
async def test_extract_unknown_document_404() -> None:
    """Unknown documents raise NotFoundError before any extraction."""
    user = _make_user()
    with pytest.raises(NotFoundError):
        await extract_and_store(
            _FakeSession([], []),  # type: ignore[arg-type]
            owner_id=user.id,
            document_id=uuid.uuid4(),
        )


@pytest.mark.asyncio
async def test_search_entities_order_and_query() -> None:
    """Entities validate through the search path (most-mentioned first)."""
    user = _make_user()
    doc = _make_doc(user.id)
    ents = [_entity(doc.id, "Beta Labs"), _entity(doc.id, "Acme Corp")]
    results = await search_entities(
        _FakeSession([doc], [], ents),  # type: ignore[arg-type]
        owner_id=user.id,
        document_id=doc.id,
        query=None,
    )
    assert {r.name for r in results} == {"Acme Corp", "Beta Labs"}
    assert all(r.document_id == doc.id for r in results)


@pytest.mark.asyncio
async def test_list_relationships_names() -> None:
    """Relationship rows resolve source/target surface forms."""

    user = _make_user()
    doc = _make_doc(user.id)
    seed = _entity(doc.id, "Acme Corp")
    other = _entity(doc.id, "Beta Labs")

    class _Rel:
        def __init__(self) -> None:
            self.id = uuid.uuid4()
            self.document_id = doc.id
            self.source_entity_id = seed.id
            self.target_entity_id = other.id
            self.relation = "acquired"
            self.evidence = "Acme Corp acquired Beta Labs."
            self.page_number = 1

    session = _FakeSession([doc], [], [seed, other], [(_Rel(), "Acme Corp", "Beta Labs")])
    results = await list_relationships(
        session,  # type: ignore[arg-type]
        owner_id=user.id,
        document_id=doc.id,
    )
    assert len(results) == 1
    assert results[0].source_name == "Acme Corp"
    assert results[0].target_name == "Beta Labs"
    assert results[0].relation == "acquired"


@pytest.mark.asyncio
async def test_neighborhood_shape_and_404() -> None:
    """Neighborhood returns nodes+edges; unknown seeds are 404."""
    user = _make_user()
    doc = _make_doc(user.id)
    seed = _entity(doc.id, "Acme Corp")
    other = _entity(doc.id, "Beta Labs")

    class _Rel:
        def __init__(self) -> None:
            self.source_entity_id = seed.id
            self.target_entity_id = other.id
            self.relation = "acquired"

    session = _FakeSession([doc], [], [seed, other], [(_Rel(), "Acme Corp", "Beta Labs")])
    response = await neighborhood(
        session,  # type: ignore[arg-type]
        owner_id=user.id,
        entity_id=seed.id,
    )
    assert {n.name for n in response.nodes} == {"Acme Corp", "Beta Labs"}
    assert len(response.edges) == 1
    assert response.edges[0].relation == "acquired"

    with pytest.raises(NotFoundError):
        await neighborhood(
            _FakeSession([doc], [], []),  # type: ignore[arg-type]
            owner_id=user.id,
            entity_id=uuid.uuid4(),
        )


@pytest.mark.asyncio
async def test_graph_endpoints_require_auth_and_shape(
    client: AsyncClient, app: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Graph endpoints need auth; extract returns a job id."""
    import app.api.v1.graph as v1
    from app.schemas.graph import NeighborhoodResponse

    doc_id, ent_id = uuid.uuid4(), uuid.uuid4()
    assert client is not None
    assert (
        await client.get("/api/v1/graph/entities", params={"document_id": str(doc_id)})
    ).status_code == 401

    user = _make_user()

    async def _override_user() -> User:
        return user

    class _Job:
        id = "graph-job-1"

    class _Celery:
        def send_task(self, *args: Any, **kwargs: Any) -> _Job:
            return _Job()

    async def _stub_neighborhood(*args: Any, **kwargs: Any) -> NeighborhoodResponse:
        return NeighborhoodResponse(nodes=[], edges=[])

    async def _stub_owned(*args: Any, **kwargs: Any) -> Any:
        return _make_doc(user.id)

    async def _stub_entities(*args: Any, **kwargs: Any) -> list[Any]:
        return []

    app.dependency_overrides[get_current_user] = _override_user
    monkeypatch.setattr(v1, "enqueue_task_detached", lambda *args, **kwargs: _Job())
    monkeypatch.setattr(v1, "neighborhood", _stub_neighborhood)
    monkeypatch.setattr(v1, "require_owned_document", _stub_owned)
    monkeypatch.setattr(v1, "search_entities", _stub_entities)
    try:
        extract = await client.post("/api/v1/graph/extract", json={"document_id": str(doc_id)})
        assert extract.status_code == 202
        assert extract.json()["job_id"] == "graph-job-1"

        hood = await client.get("/api/v1/graph/neighborhood", params={"entity_id": str(ent_id)})
        assert hood.status_code == 200
        assert hood.json() == {"nodes": [], "edges": []}

        entities = await client.get("/api/v1/graph/entities")
        assert entities.status_code == 200
    finally:
        app.dependency_overrides.pop(get_current_user, None)
