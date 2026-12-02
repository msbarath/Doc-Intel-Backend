"""Tests for re-ranking fusion and citation building."""

from __future__ import annotations

import uuid

from app.rag.citations import build_citations, format_context
from app.rag.reranker import keyword_overlap, rerank
from app.rag.retriever import ScoredChunk


def _scored(text: str, score: float, index: int = 0) -> ScoredChunk:
    return ScoredChunk(
        chunk_id=uuid.uuid4(),
        document_id=uuid.uuid4(),
        chunk_index=index,
        page_number=1,
        section=None,
        text=text,
        score=score,
    )


def test_keyword_overlap_fraction() -> None:
    """Overlap is the fraction of distinctive question terms present."""
    assert keyword_overlap("What is the emission total?", "Emission total was 42.") > 0.5
    assert keyword_overlap("What is the emission total?", "Unrelated giraffes.") == 0.0
    assert keyword_overlap("???", "anything") == 0.0


def test_rerank_prefers_keyword_match() -> None:
    """A lower-cosine chunk with strong keyword overlap can win."""
    generic = _scored("General background information about many topics.", 0.9, 0)
    specific = _scored("Emission total reached 42 kilotons in 2024.", 0.5, 1)
    ranked = rerank("What was the emission total?", [generic, specific], top_n=2)
    assert ranked[0].chunk.text.startswith("Emission total")
    assert ranked[0].rerank_score > ranked[1].rerank_score


def test_rerank_empty_and_bounds() -> None:
    """Empty input yields []; top_n is honored."""
    assert rerank("q", []) == []
    chunks = [_scored(f"chunk {i}", 0.1 * i, i) for i in range(5)]
    assert len(rerank("chunk", chunks, top_n=2)) == 2


def test_rerank_scores_clamped_at_zero() -> None:
    """Negative cosine inputs cannot leak negative scores downstream."""
    chunk = _scored("totally unrelated content here", -0.9)
    ranked = rerank("emissions totals", [chunk], top_n=1)
    assert ranked[0].rerank_score == 0.0


def test_build_citations_dedupe_and_quotes() -> None:
    """Duplicate chunk IDs collapse; quotes are excerpted."""
    from app.rag.reranker import RerankedChunk

    chunk = _scored("A" * 500, 0.8)
    ranked = [RerankedChunk(chunk=chunk, rerank_score=0.8)] * 2
    citations = build_citations(ranked)
    assert len(citations) == 1
    assert len(citations[0].quote) == 240
    assert citations[0].page_number == 1


def test_format_context_numbered() -> None:
    """Context blocks are numbered with provenance headers."""
    from app.rag.reranker import RerankedChunk

    ranked = [RerankedChunk(chunk=_scored("hello", 0.5), rerank_score=0.5)]
    context = format_context(ranked)
    assert context.startswith("[1] (doc ")
    assert "hello" in context
