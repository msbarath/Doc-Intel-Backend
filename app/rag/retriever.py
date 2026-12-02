"""Vector retrieval: question -> scored chunks (Qdrant + Postgres join)."""

from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass
from typing import Any

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from ..core.settings import Settings
from ..models.chunk import DocumentChunk
from ..models.document import Document
from ..services.vector_service import collection_name, normalize_point_id
from .embeddings import EmbeddingsProvider

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ScoredChunk:
    """A chunk with its vector similarity score and provenance."""

    chunk_id: uuid.UUID
    document_id: uuid.UUID
    chunk_index: int
    page_number: int | None
    section: str | None
    text: str
    score: float


def _retrieval_filter(owner_id: uuid.UUID, document_ids: list[uuid.UUID] | None) -> object | None:
    """Build the Qdrant pre-filter: owner scope plus optional doc restriction.

    The owner clause matches points stamped with this owner OR legacy
    points without an ``owner_id`` payload (written before owner stamping
    existed). The Python-side ownership join below stays the security
    backstop, so legacy points can never leak across tenants — the
    pre-filter only stops foreign vectors from crowding out owned hits.
    """
    try:
        from qdrant_client.http.models import FieldCondition, Filter, MatchAny, MatchValue
    except Exception as exc:
        raise RuntimeError(f"Qdrant models unavailable: {exc}") from exc
    owner_clause = Filter(
        should=[
            FieldCondition(key="owner_id", match=MatchValue(value=str(owner_id))),
            FieldCondition(key="owner_id", is_empty=True),
        ]
    )
    must: list[object] = [owner_clause]
    if document_ids:
        must.append(
            FieldCondition(
                key="document_id",
                match=MatchAny(any=[str(d) for d in document_ids]),
            )
        )
    return Filter(must=must)  # type: ignore[arg-type]


def _run_vector_search(
    qdrant: Any,
    *,
    collection: str,
    query_vector: list[float],
    limit: int,
    query_filter: object | None,
) -> list[Any]:
    """Run a similarity search across qdrant-client generations.

    qdrant-client >= 1.10 removed ``QdrantClient.search`` in favour of
    ``query_points`` (which returns a response object with ``.points``).
    Prefer the modern API and fall back to ``search`` for older clients
    and test doubles.
    """
    if hasattr(qdrant, "query_points"):
        result = qdrant.query_points(
            collection_name=collection,
            query=query_vector,
            limit=limit,
            query_filter=query_filter,
            with_payload=True,
        )
        points = getattr(result, "points", result)
        return list(points)
    return list(
        qdrant.search(
            collection_name=collection,
            query_vector=query_vector,
            limit=limit,
            query_filter=query_filter,
            with_payload=True,
        )
    )


async def retrieve_chunks(
    session: AsyncSession,
    qdrant: Any,
    embeddings: EmbeddingsProvider,
    settings: Settings,
    *,
    owner_id: uuid.UUID,
    question: str,
    document_ids: list[uuid.UUID] | None = None,
    top_k: int = 8,
) -> list[ScoredChunk]:
    """Retrieve top-k chunks for a question, owner-scoped.

    Args:
        session: Transaction-scoped async session for chunk text lookup.
        qdrant: Shared Qdrant client (sync API).
        embeddings: Backend used to embed the question.
        settings: App settings (collection prefix).
        owner_id: Only chunks from this user's documents are returned.
        question: Natural-language question (non-empty).
        document_ids: Optional restriction to specific documents.
        top_k: Maximum chunks to return (1-50).

    Returns:
        Chunks ordered by descending vector score; empty when nothing matches.

    Raises:
        ValueError: If the question is blank.
        RuntimeError: If embedding or vector search fails.
    """
    if not question.strip():
        raise ValueError("question must be non-empty")
    bounded_k = max(1, min(top_k, 50))
    try:
        query_vector = embeddings.embed([question])[0]
    except Exception as exc:
        raise RuntimeError(f"Question embedding failed: {exc}") from exc
    collection = collection_name(settings.qdrant.collection_prefix)
    # Over-fetch modestly (bounded) so the Postgres ownership join can drop
    # foreign/legacy hits and still leave top-k owned chunks.
    fetch_limit = min(max(bounded_k * 3, bounded_k + 5), 50)
    try:
        hits = _run_vector_search(
            qdrant,
            collection=collection,
            query_vector=query_vector,
            limit=fetch_limit,
            query_filter=_retrieval_filter(owner_id, document_ids),
        )
    except Exception as exc:
        raise RuntimeError(f"Vector search failed: {exc}") from exc
    if not hits:
        return []
    # Qdrant echoes UUID point IDs dashed while older rows stored the
    # 32-char hex spelling; compare normalized so both match. The SQL IN
    # list carries both spellings because the database cannot normalize.
    wanted = {normalize_point_id(h.id) for h in hits}
    wanted_variants = {str(h.id) for h in hits}
    for hit in hits:
        try:
            wanted_variants.add(uuid.UUID(normalize_point_id(hit.id)).hex)
        except (ValueError, AttributeError):
            # Non-UUID test-double/synthetic IDs have no hex spelling.
            continue
    try:
        rows = await session.execute(
            select(DocumentChunk, Document.owner_id)
            .join(Document, Document.id == DocumentChunk.document_id)
            .where(
                Document.owner_id == owner_id,
                DocumentChunk.qdrant_point_id.in_(sorted(wanted_variants)),
            )
        )
    except Exception as exc:
        raise RuntimeError(f"Chunk lookup failed: {exc}") from exc
    by_point: dict[str, ScoredChunk] = {}
    scores = {normalize_point_id(h.id): float(h.score) for h in hits}
    for chunk, _ in rows.all():
        pid = normalize_point_id(chunk.qdrant_point_id or "")
        if pid not in wanted or pid not in scores:
            continue
        if document_ids and chunk.document_id not in document_ids:
            continue
        by_point[pid] = ScoredChunk(
            chunk_id=chunk.id,
            document_id=chunk.document_id,
            chunk_index=chunk.chunk_index,
            page_number=chunk.page_number,
            section=chunk.section,
            text=chunk.text,
            score=scores[pid],
        )
    ordered = sorted(by_point.values(), key=lambda c: c.score, reverse=True)
    return ordered[:bounded_k]


__all__ = ["ScoredChunk", "retrieve_chunks"]
