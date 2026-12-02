"""Knowledge-graph storage and query over extracted entities/relations.

Writes are idempotent (delete-then-insert per document with fresh mention
counts), so worker re-runs never duplicate. Reads are always owner-scoped
through the documents table.
"""

from __future__ import annotations

import asyncio
import logging
import uuid

from sqlalchemy import delete, or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from ..core.exceptions import NotFoundError
from ..llm.provider import LLMProvider
from ..models.chunk import DocumentChunk
from ..models.document import Document
from ..models.graph import GraphEntity, GraphRelationship
from ..rag.graph_extract import ChunkInput, extract_graph
from ..schemas.graph import (
    EntityRead,
    NeighborhoodEdge,
    NeighborhoodNode,
    NeighborhoodResponse,
    RelationRead,
)

logger = logging.getLogger(__name__)


async def require_owned_document(
    session: AsyncSession, *, owner_id: uuid.UUID, document_id: uuid.UUID
) -> Document:
    """Fetch an owned document or raise 404."""
    result = await session.execute(
        select(Document).where(Document.id == document_id, Document.owner_id == owner_id)
    )
    document = result.scalar_one_or_none()
    if document is None:
        raise NotFoundError(message="Document not found")
    return document


async def extract_and_store(
    session: AsyncSession,
    *,
    owner_id: uuid.UUID,
    document_id: uuid.UUID,
    llm: LLMProvider | None = None,
) -> dict[str, int]:
    """Extract the document graph and replace stored rows idempotently.

    When an LLM provider is supplied it is used for extraction (high
    accuracy); otherwise the deterministic regex fallback runs. The
    return shape is the same either way.

    The blocking LLM call (which may sleep for Groq rate-limit back-off)
    is offloaded to a thread-pool executor so the asyncio event loop
    stays responsive for DB I/O and other requests during the wait.

    Returns:
        Counts dict with entity/relationship totals.
    """
    await require_owned_document(session, owner_id=owner_id, document_id=document_id)
    rows = await session.execute(
        select(DocumentChunk)
        .where(DocumentChunk.document_id == document_id)
        .order_by(DocumentChunk.chunk_index.asc())
    )
    chunks = rows.scalars().all()

    # Build the chunk input list before the executor call so we don't hold
    # ORM object references across thread boundaries.
    chunk_inputs = [
        ChunkInput(
            text=c.text,
            page_number=c.page_number,
            section=c.section,
            chunk_id=c.id,
        )
        for c in chunks
    ]

    # Offload the blocking synchronous LLM extraction to a thread-pool
    # executor.  extract_graph() calls time.sleep() during Groq rate-limit
    # retries; running it directly in an async function blocks the event
    # loop for the full retry duration and starves DB I/O.
    loop = asyncio.get_running_loop()
    records = await loop.run_in_executor(None, lambda: extract_graph(chunk_inputs, llm=llm))

    # Re-validate ownership immediately before writing: the document may
    # have been deleted between the chunk fetch above and this write phase
    # (race condition that would cause a FK IntegrityError otherwise).
    await require_owned_document(session, owner_id=owner_id, document_id=document_id)

    await session.execute(
        delete(GraphRelationship).where(GraphRelationship.document_id == document_id)
    )
    await session.execute(delete(GraphEntity).where(GraphEntity.document_id == document_id))
    await session.flush()
    entity_ids: dict[str, uuid.UUID] = {}
    entity_rows = [
        GraphEntity(
            document_id=document_id,
            name=entity.name,
            entity_type=entity.entity_type,
            chunk_id=entity.chunk_id,
            page_number=entity.page_number,
            mention_count=records.mention_counts.get(entity.name, 1),
        )
        for entity in records.entities
    ]
    session.add_all(entity_rows)
    await session.flush()
    for row in entity_rows:
        entity_ids[row.name] = row.id
    entity_ids_lower = {row.name.casefold(): row.id for row in entity_rows}
    rel_count = 0
    for rel in records.relations:
        source_id = entity_ids.get(rel.source) or entity_ids_lower.get(rel.source.casefold())
        target_id = entity_ids.get(rel.target) or entity_ids_lower.get(rel.target.casefold())
        if source_id is None or target_id is None:
            continue
        session.add(
            GraphRelationship(
                document_id=document_id,
                source_entity_id=source_id,
                target_entity_id=target_id,
                relation=rel.relation,
                evidence=rel.evidence,
                chunk_id=rel.chunk_id,
                page_number=rel.page_number,
            )
        )
        rel_count += 1
    await session.flush()
    logger.info(
        "Graph extraction stored",
        extra={
            "document_id": str(document_id),
            "entities": len(entity_ids),
            "relationships": rel_count,
        },
    )
    return {"entities": len(entity_ids), "relationships": rel_count}


async def search_entities(
    session: AsyncSession,
    *,
    owner_id: uuid.UUID,
    document_id: uuid.UUID | None = None,
    query: str | None = None,
    limit: int = 50,
) -> list[EntityRead]:
    """Search owned entities by name substring, most-mentioned first."""
    stmt = (
        select(GraphEntity)
        .join(Document, Document.id == GraphEntity.document_id)
        .where(Document.owner_id == owner_id)
    )
    if document_id is not None:
        stmt = stmt.where(GraphEntity.document_id == document_id)
    if query and query.strip():
        escaped = query.strip().replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
        stmt = stmt.where(GraphEntity.name.ilike(f"%{escaped}%", escape="\\"))
    stmt = stmt.order_by(GraphEntity.mention_count.desc(), GraphEntity.name.asc()).limit(
        max(1, min(limit, 200))
    )
    rows = await session.execute(stmt)
    return [EntityRead.model_validate(e) for e in rows.scalars().all()]


async def list_relationships(
    session: AsyncSession,
    *,
    owner_id: uuid.UUID,
    document_id: uuid.UUID | None = None,
    entity_id: uuid.UUID | None = None,
    limit: int = 100,
) -> list[RelationRead]:
    """List owned relationships, optionally touching one entity."""
    source = GraphEntity.__table__.alias("source")
    target = GraphEntity.__table__.alias("target")
    stmt = (
        select(
            GraphRelationship,
            source.c.name.label("source_name"),
            target.c.name.label("target_name"),
        )
        .join(Document, Document.id == GraphRelationship.document_id)
        .join(source, source.c.id == GraphRelationship.source_entity_id)
        .join(target, target.c.id == GraphRelationship.target_entity_id)
        .where(Document.owner_id == owner_id)
    )
    if document_id is not None:
        stmt = stmt.where(GraphRelationship.document_id == document_id)
    if entity_id is not None:
        stmt = stmt.where(
            or_(
                GraphRelationship.source_entity_id == entity_id,
                GraphRelationship.target_entity_id == entity_id,
            )
        )
    stmt = stmt.limit(max(1, min(limit, 500)))
    rows = await session.execute(stmt)
    results: list[RelationRead] = []
    for rel, source_name, target_name in rows.all():
        results.append(
            RelationRead(
                id=rel.id,
                document_id=rel.document_id,
                source_entity_id=rel.source_entity_id,
                target_entity_id=rel.target_entity_id,
                source_name=str(source_name),
                target_name=str(target_name),
                relation=rel.relation,
                evidence=rel.evidence,
                page_number=rel.page_number,
            )
        )
    return results


async def neighborhood(
    session: AsyncSession,
    *,
    owner_id: uuid.UUID,
    entity_id: uuid.UUID,
    depth: int = 1,
    limit: int = 100,
) -> NeighborhoodResponse:
    """Return a depth-bounded {nodes, edges} subgraph for visualization.

    Raises:
        NotFoundError: If the seed entity is unknown or unowned.
    """
    seed = await session.execute(
        select(GraphEntity)
        .join(Document, Document.id == GraphEntity.document_id)
        .where(GraphEntity.id == entity_id, Document.owner_id == owner_id)
    )
    seed_entity = seed.scalar_one_or_none()
    if seed_entity is None:
        raise NotFoundError(message="Entity not found")
    frontier: set[uuid.UUID] = {entity_id}
    seen_nodes: dict[uuid.UUID, GraphEntity] = {entity_id: seed_entity}
    edges: list[tuple[uuid.UUID, uuid.UUID, str]] = []
    edge_cap = max(1, min(limit, 500))
    for _ in range(max(1, min(depth, 3))):
        if not frontier:
            break
        rows = await session.execute(
            select(GraphRelationship)
            .join(Document, Document.id == GraphRelationship.document_id)
            .where(
                Document.owner_id == owner_id,
                or_(
                    GraphRelationship.source_entity_id.in_(frontier),
                    GraphRelationship.target_entity_id.in_(frontier),
                ),
            )
        )
        fresh: set[uuid.UUID] = set()
        for rel in rows.scalars().all():
            if len(edges) >= edge_cap:
                break
            edges.append((rel.source_entity_id, rel.target_entity_id, rel.relation))
            for endpoint in (rel.source_entity_id, rel.target_entity_id):
                if endpoint not in seen_nodes:
                    fresh.add(endpoint)
        if len(edges) >= edge_cap:
            break
        if fresh:
            ent_rows = await session.execute(
                select(GraphEntity)
                .join(Document, Document.id == GraphEntity.document_id)
                .where(
                    GraphEntity.id.in_(list(fresh)),
                    Document.owner_id == owner_id,
                )
            )
            for ent in ent_rows.scalars().all():
                seen_nodes[ent.id] = ent
        frontier = fresh
    nodes = [
        NeighborhoodNode(id=e.id, name=e.name, entity_type=e.entity_type)
        for e in seen_nodes.values()
    ]
    nodes.sort(key=lambda n: n.name)
    return NeighborhoodResponse(
        nodes=nodes,
        edges=[NeighborhoodEdge(source=s, target=t, relation=r) for s, t, r in edges],
    )


__all__ = [
    "extract_and_store",
    "require_owned_document",
    "search_entities",
    "list_relationships",
    "neighborhood",
]
