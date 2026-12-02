"""Qdrant collection helpers for Phase 2 chunk vectors."""

from __future__ import annotations

import logging
import uuid
from typing import Any

logger = logging.getLogger(__name__)


def collection_name(prefix: str) -> str:
    """Resolve the chunks collection name from the configured prefix."""
    clean = (prefix or "").strip().rstrip("_-")
    return f"{clean}_chunks" if clean else "document_chunks"


def deterministic_point_id(document_id: uuid.UUID, chunk_index: int) -> str:
    """Build a deterministic Qdrant point ID so re-runs upsert, not duplicate.

    Returns the canonical dashed UUID string (``str(uuid5(...))``) so the
    value round-trips through Qdrant (which echoes UUID point IDs dashed),
    the ``qdrant_point_id`` column, and delete-by-ID selectors without
    format drift. Legacy points written as 32-char hex (no dashes) are
    still recognized via :func:`normalize_point_id`.
    """
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"doc:{document_id}:chunk:{chunk_index}"))


def normalize_point_id(value: object) -> str:
    """Normalize a point ID for comparison across UUID/hex spellings.

    Qdrant echoes UUID point IDs in dashed form while older rows stored
    the 32-char hex spelling; both denote the same point. Lowercasing and
    stripping dashes makes ``hex == dashed`` compare equal.
    """
    return str(value).replace("-", "").lower()


def _assert_dimension(client: Any, *, name: str, dimension: int) -> None:
    """Fail loudly when an existing collection was built for another space.

    Indexing at 384 dims (sentence-transformers) while querying at 128
    (hash fallback) — or vice versa — silently poisons every search, so a
    mismatch raises instead of proceeding. Test doubles without collection
    introspection skip the check with a debug log.
    """
    try:
        info = client.get_collection(name)
        params = info.config.params.vectors
        existing_dim = params.size if hasattr(params, "size") else params["size"]
    except AttributeError:
        logger.debug(
            "Skipping collection dimension check (client introspection unavailable)",
            extra={"collection": name},
        )
        return
    except Exception as exc:
        raise RuntimeError(f"Qdrant dimension verification failed for '{name}': {exc}") from exc
    if int(existing_dim) != dimension:
        raise RuntimeError(
            f"Qdrant collection '{name}' has dimension {existing_dim} but the "
            f"active embedding backend produces {dimension}; re-process "
            "documents after aligning the embedding backend"
        )


def ensure_collection(client: Any, *, name: str, dimension: int) -> None:
    """Create the collection if missing; validate dimension when it exists.

    Concurrent workers racing to create the same collection are tolerated:
    the loser re-reads, validates the dimension, and continues.

    Raises:
        RuntimeError: If the vector backend fails or the existing
            collection was built for a different embedding dimension.
    """
    try:
        existing = {c.name for c in client.get_collections().collections}
    except Exception as exc:
        raise RuntimeError(f"Qdrant unreachable: {exc}") from exc
    if name in existing:
        _assert_dimension(client, name=name, dimension=dimension)
        return
    try:
        from qdrant_client.http.models import Distance, VectorParams
    except Exception as exc:
        raise RuntimeError(f"Qdrant models unavailable: {exc}") from exc
    try:
        client.create_collection(
            collection_name=name,
            vectors_config=VectorParams(size=dimension, distance=Distance.COSINE),
        )
    except Exception as exc:
        # Creation race: another worker won; validate and continue.
        try:
            names = {c.name for c in client.get_collections().collections}
        except Exception:
            raise RuntimeError(f"Qdrant collection creation failed: {exc}") from exc
        if name in names:
            logger.info(
                "Collection appeared concurrently; reusing",
                extra={"collection": name},
            )
            _assert_dimension(client, name=name, dimension=dimension)
            return
        raise RuntimeError(f"Qdrant collection creation failed: {exc}") from exc


def upsert_points(client: Any, *, collection: str, points: list[dict[str, Any]]) -> int:
    """Upsert chunk points idempotently; returns the count written.

    Raises:
        RuntimeError: If the backend fails.
    """
    if not points:
        return 0
    try:
        from qdrant_client.http.models import PointStruct
    except Exception as exc:
        raise RuntimeError(f"Qdrant models unavailable: {exc}") from exc
    structs = [
        PointStruct(id=p["id"], vector=p["vector"], payload=p.get("payload", {})) for p in points
    ]
    try:
        client.upsert(collection_name=collection, points=structs)
    except Exception as exc:
        raise RuntimeError(f"Qdrant upsert failed: {exc}") from exc
    return len(structs)


def delete_document_points(client: Any, *, collection: str, document_id: uuid.UUID) -> int:
    """Delete every Qdrant point stamped with this document id.

    Used by the document-delete service path so the vector index does not
    leak chunks for removed documents. Returns the number of points removed
    (or 0 if the filter matched nothing).

    Raises:
        RuntimeError: If the backend fails.
    """
    try:
        from qdrant_client.http.models import FieldCondition, Filter, MatchValue
    except Exception as exc:
        raise RuntimeError(f"Qdrant models unavailable: {exc}") from exc
    payload_filter = Filter(
        must=[
            FieldCondition(key="document_id", match=MatchValue(value=str(document_id))),
        ]
    )
    try:
        client.delete(
            collection_name=collection,
            points_selector=payload_filter,
            wait=True,
        )
    except Exception as exc:
        raise RuntimeError(f"Qdrant delete failed: {exc}") from exc
    return 0


def delete_document_points_by_ids(
    client: Any, *, collection: str, point_ids: list[str] | list[uuid.UUID]
) -> int:
    """Delete a known set of Qdrant points by their stored point IDs.

    Used by the document-delete path with the exact ``qdrant_point_id``
    values persisted at upsert time — never the database chunk UUIDs,
    which are unrelated identifiers. Values pass through verbatim so both
    dashed (current) and hex (legacy) spellings match what Qdrant stored.

    Raises:
        RuntimeError: If the backend fails.
    """
    if not point_ids:
        return 0
    try:
        from qdrant_client.http.models import PointIdsList
    except Exception as exc:
        raise RuntimeError(f"Qdrant models unavailable: {exc}") from exc
    selector = PointIdsList(points=[str(pid) for pid in point_ids])
    try:
        client.delete(
            collection_name=collection,
            points_selector=selector,
            wait=True,
        )
    except Exception as exc:
        raise RuntimeError(f"Qdrant delete by id failed: {exc}") from exc
    return len(point_ids)


__all__ = [
    "collection_name",
    "deterministic_point_id",
    "normalize_point_id",
    "ensure_collection",
    "upsert_points",
    "delete_document_points",
    "delete_document_points_by_ids",
]
