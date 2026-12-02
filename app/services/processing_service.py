"""Phase 2 processing orchestration: bytes -> chunks -> vectors (no I/O)."""

from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass

from ..rag.chunking import ChunkRecord, chunk_pages
from ..rag.embeddings import EmbeddingsProvider
from ..rag.extraction import extract_pages
from .vector_service import deterministic_point_id

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ProcessPlan:
    """Pure processing output: chunks plus matching Qdrant point payloads."""

    chunks: list[ChunkRecord]
    points: list[dict[str, object]]
    dimension: int


def build_process_plan(
    *,
    document_id: uuid.UUID,
    owner_id: uuid.UUID,
    filename: str,
    data: bytes,
    embeddings: EmbeddingsProvider,
) -> ProcessPlan:
    """Extract, chunk, and embed document bytes without touching I/O.

    Args:
        document_id: Owning document UUID (scopes deterministic point IDs).
        owner_id: Owning user UUID, stamped into every point payload so
            vector search can pre-filter by owner.
        filename: Original filename (drives the extraction dispatcher).
        data: Raw file bytes.
        embeddings: Pluggable embedding backend.

    Returns:
        :class:`ProcessPlan` with ordered chunks and aligned Qdrant points.

    Raises:
        ValueError: If extraction fails or yields no usable text.
    """
    pages = extract_pages(filename=filename, data=data)
    chunks = chunk_pages(pages)
    usable = [c for c in chunks if c.text.strip()]
    if not usable:
        raise ValueError("No extractable text found in document")
    vectors = embeddings.embed([c.text for c in usable])
    points: list[dict[str, object]] = []
    for record, vector in zip(usable, vectors, strict=True):
        points.append(
            {
                "id": deterministic_point_id(document_id, record.chunk_index),
                "vector": vector,
                "payload": {
                    "document_id": str(document_id),
                    "owner_id": str(owner_id),
                    "chunk_index": record.chunk_index,
                    "page_number": record.page_number,
                    "section": record.section,
                },
            }
        )
    return ProcessPlan(chunks=usable, points=points, dimension=embeddings.dimension)


__all__ = ["ProcessPlan", "build_process_plan"]
