"""Tests for vector retrieval: ordering, scoping, filters, failures."""

from __future__ import annotations

import uuid
from typing import Any

import pytest

from app.core.settings import Settings
from app.rag.embeddings import HashEmbeddings
from app.rag.retriever import retrieve_chunks


class _Hit:
    def __init__(self, point_id: str, score: float) -> None:
        self.id = point_id
        self.score = score


class _QueryResponse:
    def __init__(self, hits: list[_Hit]) -> None:
        self.points = hits


class _FakeQdrant:
    def __init__(self, hits: list[_Hit]) -> None:
        self._hits = hits
        self.seen_kwargs: dict[str, Any] = {}

    def query_points(self, **kwargs: Any) -> _QueryResponse:
        """Modern qdrant-client API: record kwargs, return response with .points."""
        self.seen_kwargs = kwargs
        return _QueryResponse(self._hits)

    def search(self, **kwargs: Any) -> list[_Hit]:
        """Legacy fallback: record kwargs and return preset hits."""
        self.seen_kwargs = kwargs
        return self._hits


def _row(point_id: str, doc_id: uuid.UUID, text: str, page: int) -> Any:
    from app.models.chunk import DocumentChunk

    chunk = DocumentChunk(
        document_id=doc_id,
        chunk_index=0,
        page_number=page,
        section=None,
        text=text,
        token_count=5,
        qdrant_point_id=point_id,
    )
    chunk.id = uuid.uuid4()
    return chunk


class _Rows:
    def __init__(self, rows: list[Any], owner: uuid.UUID) -> None:
        self._rows = [(c, owner) for c in rows]

    def all(self) -> list[Any]:
        """Join-style (chunk, owner_id) rows."""
        return self._rows


class _FakeSession:
    def __init__(self, chunks: list[Any], owner: uuid.UUID) -> None:
        self._chunks = chunks
        self._owner = owner

    async def execute(self, _query: Any) -> _Rows:
        """Return all preset chunks regardless of query."""
        return _Rows(self._chunks, self._owner)


@pytest.mark.asyncio
async def test_orders_by_score_and_caps_top_k(test_settings: Settings) -> None:
    """Hits return score-ordered chunks capped at top_k."""
    owner = uuid.uuid4()
    doc = uuid.uuid4()
    chunks = [_row("p1", doc, "first", 1), _row("p2", doc, "second", 2)]
    qdrant = _FakeQdrant([_Hit("p1", 0.3), _Hit("p2", 0.9)])
    results = await retrieve_chunks(
        _FakeSession(chunks, owner),  # type: ignore[arg-type]
        qdrant,
        HashEmbeddings(),
        test_settings,
        owner_id=owner,
        question="second topic",
        top_k=1,
    )
    assert len(results) == 1
    assert results[0].text == "second"
    assert results[0].page_number == 2


@pytest.mark.asyncio
async def test_empty_hits_yield_empty(test_settings: Settings) -> None:
    """No vector hits means no chunks (refusal path upstream)."""
    owner = uuid.uuid4()
    results = await retrieve_chunks(
        _FakeSession([], owner),  # type: ignore[arg-type]
        _FakeQdrant([]),
        HashEmbeddings(),
        test_settings,
        owner_id=owner,
        question="anything",
    )
    assert results == []


@pytest.mark.asyncio
async def test_unmatched_and_out_of_scope_dropped(test_settings: Settings) -> None:
    """Hits without chunk rows, or outside document_ids, are dropped."""
    owner = uuid.uuid4()
    wanted, other = uuid.uuid4(), uuid.uuid4()
    chunks = [_row("p1", wanted, "wanted text", 1), _row("p2", other, "other text", 1)]
    qdrant = _FakeQdrant([_Hit("p1", 0.8), _Hit("p2", 0.9), _Hit("ghost", 0.99)])
    results = await retrieve_chunks(
        _FakeSession(chunks, owner),  # type: ignore[arg-type]
        qdrant,
        HashEmbeddings(),
        test_settings,
        owner_id=owner,
        question="wanted",
        document_ids=[wanted],
    )
    assert [r.text for r in results] == ["wanted text"]
    assert qdrant.seen_kwargs.get("collection_name")


@pytest.mark.asyncio
async def test_blank_question_and_backend_failure(test_settings: Settings) -> None:
    """Blank questions raise ValueError; search failures raise RuntimeError."""
    owner = uuid.uuid4()
    with pytest.raises(ValueError):
        await retrieve_chunks(
            _FakeSession([], owner),  # type: ignore[arg-type]
            _FakeQdrant([]),
            HashEmbeddings(),
            test_settings,
            owner_id=owner,
            question="  ",
        )

    class _Boom:
        def search(self, **kwargs: Any) -> list[Any]:
            raise ConnectionError("qdrant down")

    with pytest.raises(RuntimeError, match="Vector search failed"):
        await retrieve_chunks(
            _FakeSession([], owner),  # type: ignore[arg-type]
            _Boom(),
            HashEmbeddings(),
            test_settings,
            owner_id=owner,
            question="hello",
        )
