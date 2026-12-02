"""Tests for grounded answering: refusal honesty and cited happy path."""

from __future__ import annotations

import uuid
from typing import Any

import pytest

from app.core.exceptions import DependencyError, ValidationError
from app.core.settings import Settings
from app.llm.provider import LLMMessage, LLMResult
from app.rag.prompts import NOT_FOUND_ANSWER
from app.services.qa_service import answer_question


class _StubLLM:
    def __init__(self, text: str = "Emissions fell [1].") -> None:
        self._text = text
        self.calls = 0

    @property
    def model_name(self) -> str:
        """Stub model name."""
        return "stub-model"

    def complete(
        self, *, system: str, messages: list[LLMMessage], max_tokens: int = 1024
    ) -> LLMResult:
        """Record the call and return canned text."""
        self.calls += 1
        assert system and messages and max_tokens > 0
        return LLMResult(text=self._text, model="stub-model")


class _FakeQdrant:
    def __init__(self, hits: list[Any]) -> None:
        self._hits = hits

    def search(self, **kwargs: Any) -> list[Any]:
        """Return preset hits."""
        assert kwargs.get("collection_name")
        return self._hits


class _Hit:
    def __init__(self, point_id: str, score: float) -> None:
        self.id = point_id
        self.score = score


def _chunk_row(point_id: str, text: str, owner_id: uuid.UUID) -> Any:
    from app.models.chunk import DocumentChunk

    chunk = DocumentChunk(
        document_id=uuid.uuid4(),
        chunk_index=0,
        page_number=2,
        section="Results",
        text=text,
        token_count=10,
        qdrant_point_id=point_id,
    )
    chunk.id = uuid.uuid4()
    return chunk


class _Rows:
    def __init__(self, rows: list[Any]) -> None:
        self._rows = rows

    def all(self) -> list[Any]:
        """Return (chunk, owner_id) tuples like the join query."""
        return self._rows


class _FakeSession:
    def __init__(self, chunks: list[Any], owner_id: uuid.UUID) -> None:
        self._chunks = chunks
        self._owner = owner_id

    async def execute(self, _query: Any) -> _Rows:
        """Return all preset chunks as join rows."""
        return _Rows([(c, self._owner) for c in self._chunks])


def _embeddings(texts: list[str]) -> Any:
    from app.rag.embeddings import HashEmbeddings

    return HashEmbeddings()


@pytest.mark.asyncio
async def test_out_of_scope_returns_refusal_without_llm(test_settings: Settings) -> None:
    """No vector hits -> fixed refusal, stub LLM never called."""
    owner = uuid.uuid4()
    llm = _StubLLM()
    response = await answer_question(
        _FakeSession([], owner),  # type: ignore[arg-type]
        _FakeQdrant([]),
        _embeddings([]),
        test_settings,
        llm,
        owner_id=owner,
        question="What is the capital of Atlantis?",
    )
    assert response.answer == NOT_FOUND_ANSWER
    assert response.citations == []
    assert response.confidence == 0.0
    assert response.model == "none"
    assert llm.calls == 0


@pytest.mark.asyncio
async def test_happy_path_cites_evidence(test_settings: Settings) -> None:
    """Strong evidence -> LLM answer with page citations and confidence."""
    owner = uuid.uuid4()
    chunk = _chunk_row("pt-1", "Emissions fell by twelve percent in 2024.", owner)
    hits = [_Hit("pt-1", 0.95)]
    llm = _StubLLM("Emissions fell by twelve percent in 2024 [1].")
    response = await answer_question(
        _FakeSession([chunk], owner),  # type: ignore[arg-type]
        _FakeQdrant(hits),
        _embeddings([]),
        test_settings,
        llm,
        owner_id=owner,
        question="By how much did emissions fall?",
    )
    assert llm.calls == 1
    assert "[1]" in response.answer
    assert len(response.citations) == 1
    assert response.citations[0].page_number == 2
    assert response.citations[0].section == "Results"
    assert 0.0 < response.confidence <= 1.0
    assert response.model == "stub-model"


@pytest.mark.asyncio
async def test_citations_cover_every_chunk_sent_to_llm(test_settings: Settings) -> None:
    """All top_n context blocks (not just the first 6) get citations."""
    owner = uuid.uuid4()
    texts = [f"Emissions finding number {i} shows a clear trend." for i in range(8)]
    chunks = [_chunk_row(f"pt-{i}", text, owner) for i, text in enumerate(texts)]
    hits = [_Hit(f"pt-{i}", 0.95) for i in range(8)]
    llm = _StubLLM(" ".join(f"[{i + 1}]" for i in range(8)))
    response = await answer_question(
        _FakeSession(chunks, owner),  # type: ignore[arg-type]
        _FakeQdrant(hits),
        _embeddings([]),
        test_settings,
        llm,
        owner_id=owner,
        question="What do the emissions findings show?",
        top_k=8,
        top_n=8,
    )
    assert llm.calls == 1
    assert len(response.citations) == 8
    assert {c.chunk_id for c in response.citations} == {c.id for c in chunks}


@pytest.mark.asyncio
async def test_evidence_without_llm_fails_loudly(test_settings: Settings) -> None:
    """Evidence plus no provider -> 503, never a mocked answer."""
    owner = uuid.uuid4()
    chunk = _chunk_row("pt-1", "Emissions fell by twelve percent in 2024.", owner)
    with pytest.raises(DependencyError):
        await answer_question(
            _FakeSession([chunk], owner),  # type: ignore[arg-type]
            _FakeQdrant([_Hit("pt-1", 0.95)]),
            _embeddings([]),
            test_settings,
            None,
            owner_id=owner,
            question="By how much did emissions fall?",
        )


@pytest.mark.asyncio
async def test_blank_question_rejected(test_settings: Settings) -> None:
    """Blank questions raise ValidationError before any retrieval."""
    with pytest.raises(ValidationError):
        await answer_question(
            _FakeSession([], uuid.uuid4()),  # type: ignore[arg-type]
            _FakeQdrant([]),
            _embeddings([]),
            test_settings,
            None,
            owner_id=uuid.uuid4(),
            question="   ",
        )


@pytest.mark.asyncio
async def test_llm_refusal_returns_zero_confidence_and_no_citations(
    test_settings: Settings,
) -> None:
    """When the LLM replies that context has insufficient info, return honest refusal."""
    owner = uuid.uuid4()
    chunk = _chunk_row("pt-1", "A completely unrelated paragraph about planetary orbits.", owner)
    hits = [_Hit("pt-1", 0.85)]
    llm = _StubLLM(NOT_FOUND_ANSWER)
    response = await answer_question(
        _FakeSession([chunk], owner),  # type: ignore[arg-type]
        _FakeQdrant(hits),
        _embeddings([]),
        test_settings,
        llm,
        owner_id=owner,
        question="What was the fiscal revenue for Q3?",
    )
    assert response.answer == NOT_FOUND_ANSWER
    assert response.citations == []
    assert response.confidence == 0.0
    assert response.model == "stub-model"
    assert llm.calls == 1
