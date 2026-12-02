"""Layout-aware chunking: pages -> overlapping chunks with provenance."""

from __future__ import annotations

import re
from dataclasses import dataclass

from .extraction import ExtractedPage

_HEADING_RE = re.compile(r"^(#{1,3}\s+|[A-Z][A-Z\s:,-]{8,80}$)")


@dataclass(frozen=True)
class ChunkRecord:
    """A single chunk with page/section provenance and ordering index."""

    chunk_index: int
    page_number: int | None
    section: str | None
    text: str
    token_count: int


def estimate_tokens(text: str) -> int:
    """Estimate token count as ~4 chars per token (floor of 1 for non-empty)."""
    if not text.strip():
        return 0
    return max(1, len(text) // 4)


def _split_paragraphs(text: str) -> list[str]:
    parts = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    if parts:
        return parts
    return [line.strip() for line in text.splitlines() if line.strip()]


def chunk_pages(
    pages: list[ExtractedPage],
    *,
    max_chars: int = 2000,
    overlap_chars: int = 200,
) -> list[ChunkRecord]:
    """Split extracted pages into overlapping chunks preserving page/section.

    Args:
        pages: Extracted pages in reading order.
        max_chars: Maximum characters per chunk (paragraphs pack greedily).
        overlap_chars: Trailing character overlap carried into the next chunk
            when a page produces multiple chunks.

    Returns:
        Ordered chunks with monotonically increasing ``chunk_index``.
        Empty pages contribute no chunks; fully-empty input yields [].
    """
    if max_chars < 100:
        raise ValueError("max_chars must be >= 100")
    if not 0 <= overlap_chars < max_chars:
        raise ValueError("overlap_chars must satisfy 0 <= overlap < max_chars")
    chunks: list[ChunkRecord] = []
    index = 0
    for page in pages:
        current_section: str | None = None
        buffer: list[str] = []
        buffer_len = 0

        def flush(section: str | None, page_number: int | None) -> None:
            nonlocal index, buffer, buffer_len
            if not buffer:
                return
            text = "\n\n".join(buffer).strip()
            if not text:
                buffer, buffer_len = [], 0
                return
            chunks.append(
                ChunkRecord(
                    chunk_index=index,
                    page_number=page_number,
                    section=section,
                    text=text,
                    token_count=estimate_tokens(text),
                )
            )
            index += 1
            # Overlap: carry the tail of the emitted chunk into the next one.
            tail = text[-overlap_chars:] if overlap_chars and len(text) > overlap_chars else ""
            buffer, buffer_len = ([tail] if tail else []), len(tail)

        for para in _split_paragraphs(page.text):
            heading_match = _HEADING_RE.match(para.splitlines()[0] if para else "")
            if heading_match and len(para) < 120:
                flush(current_section, page.page_number)
                current_section = para.strip("# \t")[:120]
                # Retain the heading line in the chunk body: consecutive
                # headings previously vanished entirely, and retrieval could
                # never match heading terms.
                buffer.append(para)
                buffer_len += len(para) + 2
                continue
            if buffer_len + len(para) + 2 > max_chars and buffer:
                flush(current_section, page.page_number)
            buffer.append(para)
            buffer_len += len(para) + 2
        flush(current_section, page.page_number)
    # Re-index defensively so indices are dense even if callers reorder pages.
    return [
        ChunkRecord(
            chunk_index=i,
            page_number=c.page_number,
            section=c.section,
            text=c.text,
            token_count=c.token_count,
        )
        for i, c in enumerate(chunks)
    ]


__all__ = ["ChunkRecord", "chunk_pages", "estimate_tokens"]
