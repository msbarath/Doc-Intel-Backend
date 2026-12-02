"""Tests for layout-aware chunking with page/section provenance."""

from __future__ import annotations

import pytest

from app.rag.chunking import chunk_pages, estimate_tokens
from app.rag.extraction import ExtractedPage


def _page(text: str, num: int = 1) -> ExtractedPage:
    return ExtractedPage(page_number=num, text=text)


def test_empty_input_yields_no_chunks() -> None:
    """Empty pages contribute no chunks."""
    assert chunk_pages([_page("   \n\n  ")]) == []
    assert chunk_pages([]) == []


def test_multipage_indices_dense_and_ordered() -> None:
    """Chunk indices are dense across pages and pages are preserved."""
    pages = [
        _page("First page.\n\nSecond paragraph here.", 1),
        _page("Second page content.", 2),
    ]
    chunks = chunk_pages(pages, max_chars=2000)
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))
    assert chunks[0].page_number == 1
    assert chunks[-1].page_number == 2


def test_long_page_splits_with_overlap() -> None:
    """A long page splits into multiple chunks carrying overlap text."""
    para = "Lorem ipsum dolor sit amet. " * 10
    text = f"{para}\n\n{para}\n\n{para}\n\n{para}"
    chunks = chunk_pages([_page(text)], max_chars=500, overlap_chars=50)
    assert len(chunks) >= 2
    assert chunks[0].text[-50:] in chunks[1].text


def test_section_heading_tracked() -> None:
    """Short heading lines become the section of following chunks."""
    text = "INTRODUCTION\n\nThis is the intro body text here.\n\nMETHODS\n\nMethods body text."
    chunks = chunk_pages([_page(text)], max_chars=2000)
    sections = {c.section for c in chunks}
    assert "INTRODUCTION" in sections or "METHODS" in sections


def test_invalid_params_raise() -> None:
    """Bad max_chars/overlap values raise loudly."""
    with pytest.raises(ValueError):
        chunk_pages([_page("x")], max_chars=50)
    with pytest.raises(ValueError):
        chunk_pages([_page("x")], max_chars=500, overlap_chars=500)


def test_estimate_tokens_floor() -> None:
    """Empty text is 0 tokens; non-empty is at least 1."""
    assert estimate_tokens("") == 0
    assert estimate_tokens("hi") == 1
    assert estimate_tokens("a" * 400) == 100
