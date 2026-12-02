"""Pluggable embeddings interface with sentence-transformers default.

The retrieval pipeline depends only on :class:`EmbeddingsProvider`, so
tests and offline environments substitute :class:`HashEmbeddings`
(deterministic, dependency-free) while production uses
:class:`SentenceTransformerEmbeddings` (lazy import, worker-ml extra).
"""

from __future__ import annotations

import hashlib
import math
from typing import Protocol


class EmbeddingsProvider(Protocol):
    """Contract for text embedding backends."""

    @property
    def dimension(self) -> int:
        """Embedding vector dimension."""
        ...

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Embed a batch of texts in order.

        Raises:
            ValueError: If ``texts`` is empty.
            RuntimeError: If the backend fails.
        """
        ...


class HashEmbeddings:
    """Deterministic hash-based embeddings for tests and offline use.

    Projects token hashes into a fixed-dimension unit vector. Similar
    texts score higher cosine similarity; identical texts are equal.
    Not for production retrieval quality.
    """

    def __init__(self, dimension: int = 128) -> None:
        """Create a stub backend with the given dimension."""
        if dimension < 8:
            raise ValueError("dimension must be >= 8")
        self._dimension = dimension

    @property
    def dimension(self) -> int:
        """Embedding vector dimension."""
        return self._dimension

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Embed texts deterministically via hashed token buckets."""
        if not texts:
            raise ValueError("texts must be non-empty")
        vectors: list[list[float]] = []
        for text in texts:
            buckets = [0.0] * self._dimension
            for token in text.lower().split():
                digest = hashlib.sha256(token.encode("utf-8")).digest()
                idx = int.from_bytes(digest[:4], "big") % self._dimension
                buckets[idx] += 1.0
            norm = math.sqrt(sum(v * v for v in buckets)) or 1.0
            vectors.append([v / norm for v in buckets])
        return vectors


class SentenceTransformerEmbeddings:
    """sentence-transformers backend (lazy import, worker-ml extra).

    The heavy dependency loads on first :meth:`embed`, never at import
    time, so the API image and CI stay lean.
    """

    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        """Record the model name; loading is deferred to first use."""
        self._model_name = model_name
        self._model: object | None = None
        self._dimension: int | None = None

    @property
    def dimension(self) -> int:
        """Embedding dimension, loading the model on first access."""
        self._ensure_loaded()
        assert self._dimension is not None
        return self._dimension

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        try:
            from sentence_transformers import SentenceTransformer
        except Exception as exc:
            raise RuntimeError(
                "sentence-transformers is not installed; "
                "install the worker-ml extra or use HashEmbeddings"
            ) from exc
        try:
            model = SentenceTransformer(self._model_name)
        except Exception as exc:
            raise RuntimeError(f"Failed to load embedding model: {exc}") from exc
        self._model = model
        try:
            self._dimension = int(model.get_sentence_embedding_dimension())
        except Exception as exc:
            import logging

            logging.getLogger(__name__).warning(
                "Could not read embedding dimension; defaulting to 384", exc_info=exc
            )
            self._dimension = 384

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Embed texts with the configured sentence-transformer model."""
        if not texts:
            raise ValueError("texts must be non-empty")
        self._ensure_loaded()
        try:
            vectors = self._model.encode(texts, normalize_embeddings=True)  # type: ignore[union-attr]
        except Exception as exc:
            raise RuntimeError(f"Embedding backend failed: {exc}") from exc
        return [[float(v) for v in row] for row in vectors]


__all__ = [
    "EmbeddingsProvider",
    "HashEmbeddings",
    "SentenceTransformerEmbeddings",
]
