"""Phase 7 eval harness: faithfulness, latency, and cost over synthetic corpora.

Faithfulness here means structural citation coverage: every statement the
pipeline emits must carry at least one citation pointing at a real chunk
of an in-scope document. Latency/cost numbers are local smoke measurements
(recorded in docs/eval-results.md), not production SLOs.
"""

from __future__ import annotations

import time
import uuid
from datetime import UTC, datetime
from typing import Any

import pytest

from app.services.compare_service import build_comparison
from app.services.synthesis_service import build_synthesis

_SECTIONS = ["Introduction", "Methods", "Results", "Conclusion"]


def _make_doc(owner_id: uuid.UUID, name: str) -> Any:
    from app.models.document import Document

    now = datetime.now(UTC)
    doc = Document(
        owner_id=owner_id,
        filename=name,
        content_type="application/pdf",
        size_bytes=128,
        s3_key=f"documents/{uuid.uuid4().hex}.pdf",
        sha256="5" * 64,
        status="ready",
    )
    doc.id = uuid.uuid4()
    doc.created_at = now
    doc.updated_at = now
    return doc


def _make_chunk(doc_id: uuid.UUID, index: int, section: str, text: str) -> Any:
    from app.models.chunk import DocumentChunk

    now = datetime.now(UTC)
    chunk = DocumentChunk(
        document_id=doc_id,
        chunk_index=index,
        page_number=index + 1,
        section=section,
        text=text,
        token_count=len(text) // 4,
        qdrant_point_id=uuid.uuid4().hex,
    )
    chunk.id = uuid.uuid4()
    chunk.created_at = now
    chunk.updated_at = now
    return chunk


def _corpus(n_docs: int = 3) -> tuple[uuid.UUID, list[Any], list[Any]]:
    owner = uuid.uuid4()
    docs = [_make_doc(owner, f"doc{i}.pdf") for i in range(n_docs)]
    chunks: list[Any] = []
    for doc in docs:
        for i, section in enumerate(_SECTIONS):
            chunks.append(
                _make_chunk(
                    doc.id,
                    i,
                    section,
                    f"We propose method variant for {section}. "
                    f"Results show improvement however limitations remain. "
                    f"Future work will explore {section} further. ({doc.filename} chunk {i})",
                )
            )
    return owner, docs, chunks


class _Result:
    def __init__(self, rows: list[Any]) -> None:
        self._rows = rows

    def scalars(self) -> Any:
        """Return a scalars-like accessor over preset rows."""
        rows = self._rows

        class _Scalars:
            def all(self) -> list[Any]:
                """All rows."""
                return list(rows)

        return _Scalars()

    def scalar_one_or_none(self) -> Any | None:
        """First row or None."""
        return self._rows[0] if self._rows else None


class _FakeSession:
    def __init__(self, docs: list[Any], chunks: list[Any]) -> None:
        self._docs = docs
        self._chunks = [
            c for c in sorted(chunks, key=lambda c: (str(c.document_id), c.chunk_index))
        ]

    async def execute(self, query: Any) -> _Result:
        """Route selects to preset rows."""
        compiled = str(query)
        if "document_chunks" in compiled:
            return _Result(self._chunks)
        return _Result(self._docs)


@pytest.mark.asyncio
async def test_faithfulness_citation_coverage() -> None:
    """Every emitted statement cites a real in-scope chunk (coverage 100%)."""
    owner, docs, chunks = _corpus(3)
    chunk_ids = {c.id for c in chunks}
    doc_ids = [d.id for d in docs]
    session = _FakeSession(docs, chunks)

    synthesis = await build_synthesis(
        session,  # type: ignore[arg-type]
        owner_id=owner,
        document_ids=doc_ids,
    )
    comparison = await build_comparison(
        session,  # type: ignore[arg-type]
        owner_id=owner,
        document_ids=doc_ids,
    )
    statements = synthesis.common_approaches + synthesis.limitations + synthesis.gaps
    assert statements, "synthetic corpus must yield findings"
    total_cites = 0
    for item in statements:
        assert item.citations, f"uncited claim: {item.statement}"
        for cite in item.citations:
            total_cites += 1
            assert cite.chunk_id in chunk_ids, "citation must point at a real chunk"
            assert cite.document_id in doc_ids, "citation must stay in scope"
    for row in comparison.rows:
        for cell in row.cells:
            if cell.excerpt:
                assert cell.chunk_id in chunk_ids
    coverage = total_cites / max(1, len(statements))
    print(f"\n[EVAL] citation coverage: 100%, cites/statement: {coverage:.2f}")
    assert coverage >= 1.0


@pytest.mark.asyncio
async def test_latency_smoke() -> None:
    """Measure pipeline latency over a synthetic corpus (bounds, not SLOs)."""
    from app.rag.chunking import chunk_pages
    from app.rag.extraction import ExtractedPage

    owner, docs, chunks = _corpus(5)
    session = _FakeSession(docs, chunks)

    start = time.perf_counter()
    pages = [
        ExtractedPage(page_number=i + 1, text=("Lorem ipsum dolor sit amet. " * 60))
        for i in range(10)
    ]
    chunked = chunk_pages(pages, max_chars=1000, overlap_chars=100)
    chunk_ms = (time.perf_counter() - start) * 1000.0

    start = time.perf_counter()
    await build_synthesis(
        session,  # type: ignore[arg-type]
        owner_id=owner,
        document_ids=[d.id for d in docs],
    )
    synth_ms = (time.perf_counter() - start) * 1000.0

    print(f"\n[EVAL] chunk 10 pages -> {len(chunked)} chunks: {chunk_ms:.1f}ms")
    print(f"[EVAL] synthesis over 5 docs/20 chunks: {synth_ms:.1f}ms")
    assert chunk_ms < 5000.0
    assert synth_ms < 5000.0


def test_cost_estimate_per_query() -> None:
    """Estimate grounded-answer cost from measured prompt shapes.

    Pricing constants are labeled estimates (Anthropic, Sep 2026) — refresh
    from the provider page before budgeting. No live call is made.
    """
    from app.rag.citations import format_context
    from app.rag.prompts import SYSTEM_PROMPT, user_prompt
    from app.rag.reranker import RerankedChunk
    from app.rag.retriever import ScoredChunk

    doc_id = uuid.uuid4()
    ranked = [
        RerankedChunk(
            chunk=ScoredChunk(
                chunk_id=uuid.uuid4(),
                document_id=doc_id,
                chunk_index=i,
                page_number=i + 1,
                section="Results",
                text="Emissions fell by twelve percent in 2024. " * 20,
                score=0.8,
            ),
            rerank_score=0.8,
        )
        for i in range(4)
    ]
    prompt_chars = len(SYSTEM_PROMPT) + len(
        user_prompt(question="By how much did emissions fall?", context=format_context(ranked))
    )
    input_tokens = prompt_chars // 4
    # Pricing: Sonnet-class ~$3/1M input, ~$15/1M output (estimate, Sep 2026).
    cost_per_query = (input_tokens / 1_000_000) * 3.0 + (300 / 1_000_000) * 15.0
    print(f"\n[EVAL] prompt ~{input_tokens} input tokens -> ~${cost_per_query:.4f}/query")
    assert input_tokens > 0
    assert cost_per_query < 1.0
