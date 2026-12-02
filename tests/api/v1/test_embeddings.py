"""Tests for the pluggable embeddings interface."""

from __future__ import annotations

import pytest

from app.rag.embeddings import HashEmbeddings, SentenceTransformerEmbeddings


def test_hash_embeddings_deterministic_and_normalized() -> None:
    """Same text embeds identically; vectors are unit norm."""
    backend = HashEmbeddings(dimension=64)
    assert backend.dimension == 64
    first = backend.embed(["hello world", "hello world"])
    assert first[0] == first[1]
    norm = sum(v * v for v in first[0]) ** 0.5
    assert abs(norm - 1.0) < 1e-6


def test_hash_embeddings_rejects_empty_and_small_dim() -> None:
    """Empty batches and tiny dimensions raise loudly."""
    with pytest.raises(ValueError):
        HashEmbeddings(dimension=4)
    with pytest.raises(ValueError):
        HashEmbeddings().embed([])


def test_sentence_transformer_absent_gives_runtime_error() -> None:
    """Missing dependency surfaces as RuntimeError, never ImportError."""
    import sys

    if "sentence_transformers" in sys.modules:
        pytest.skip("sentence-transformers installed; covered by backend test")
    backend = SentenceTransformerEmbeddings()
    with pytest.raises(RuntimeError, match="not installed"):
        backend.embed(["hello"])
