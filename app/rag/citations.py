"""Citation building: evidence cards attached to every grounded answer."""

from __future__ import annotations

import uuid
from dataclasses import dataclass

from .reranker import RerankedChunk

_QUOTE_CHARS = 240


@dataclass(frozen=True)
class Citation:
    """A single verifiable evidence pointer."""

    chunk_id: uuid.UUID
    document_id: uuid.UUID
    page_number: int | None
    section: str | None
    quote: str


def build_citations(ranked: list[RerankedChunk], *, max_citations: int = 6) -> list[Citation]:
    """Build deduplicated citations from ranked chunks (one per chunk).

    Args:
        ranked: Re-ranked chunks in answer order.
        max_citations: Cap on returned citations (1-20).

    Returns:
        Citations with a leading quote excerpt per chunk.
    """
    bounded = max(1, min(max_citations, 20))
    seen: set[uuid.UUID] = set()
    citations: list[Citation] = []
    for item in ranked:
        chunk = item.chunk
        if chunk.chunk_id in seen:
            continue
        seen.add(chunk.chunk_id)
        text = " ".join(chunk.text.split())
        citations.append(
            Citation(
                chunk_id=chunk.chunk_id,
                document_id=chunk.document_id,
                page_number=chunk.page_number,
                section=chunk.section,
                quote=text[:_QUOTE_CHARS],
            )
        )
        if len(citations) >= bounded:
            break
    return citations


_MAX_CONTEXT_CHARS = 24000


def format_context(ranked: list[RerankedChunk], *, max_chars: int = _MAX_CONTEXT_CHARS) -> str:
    """Render numbered context blocks for the answering prompt, bounded by max_chars."""
    blocks: list[str] = []
    total = 0
    for i, item in enumerate(ranked, start=1):
        chunk = item.chunk
        page = f"p.{chunk.page_number}" if chunk.page_number is not None else "position n/a"
        where = f"doc {chunk.document_id} {page}"
        if chunk.section:
            where += f" [{chunk.section}]"
        block = f"[{i}] ({where}):\n{chunk.text.strip()}"
        if blocks and total + len(block) + 2 > max_chars:
            break
        if not blocks and len(block) > max_chars:
            block = block[:max_chars]
        blocks.append(block)
        total += len(block) + 2
    return "\n\n".join(blocks)


__all__ = ["Citation", "build_citations", "format_context"]
