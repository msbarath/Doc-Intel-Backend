"""Graph router: extraction jobs, entity/relation search, neighborhoods."""

from __future__ import annotations

import uuid
from typing import Annotated

from fastapi import APIRouter, Depends, Query, Request, Response, status
from sqlalchemy.ext.asyncio import AsyncSession

from ...core.dependencies import get_current_user
from ...core.exceptions import DependencyError
from ...core.rate_limit import limiter, standard_limit
from ...db.session import get_db
from ...models.user import User
from ...schemas.graph import (
    EntityRead,
    GraphExtractRequest,
    NeighborhoodResponse,
    RelationRead,
)
from ...services.graph_service import (
    list_relationships,
    neighborhood,
    require_owned_document,
    search_entities,
)
from ...workers.celery_app import enqueue_task_detached
from .common import meta_response

graph_router = APIRouter(tags=["Graph"])


@graph_router.post(
    "/extract", status_code=status.HTTP_202_ACCEPTED, summary="Extract knowledge graph"
)
@limiter.limit(standard_limit)
async def extract_graph_endpoint(
    request: Request,
    response: Response,
    current: Annotated[User, Depends(get_current_user)],
    session: Annotated[AsyncSession, Depends(get_db)],
    payload: GraphExtractRequest,
) -> dict[str, str]:
    """Verify ownership, then enqueue idempotent graph extraction."""
    _ = request
    await require_owned_document(session, owner_id=current.id, document_id=payload.document_id)
    try:
        job = enqueue_task_detached(
            "app.workers.tasks.extract_graph",
            [str(current.id), str(payload.document_id)],
        )
        return {"job_id": str(job.id)}
    except Exception as exc:
        raise DependencyError(message="Processing queue is unavailable") from exc


@graph_router.get("/entities", response_model=list[EntityRead], summary="Search entities")
async def search_graph_entities(
    current: Annotated[User, Depends(get_current_user)],
    session: Annotated[AsyncSession, Depends(get_db)],
    document_id: uuid.UUID | None = None,
    query: str | None = Query(default=None, max_length=200),
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
) -> list[EntityRead]:
    """Search owned entities by name, most-mentioned first."""
    return await search_entities(
        session, owner_id=current.id, document_id=document_id, query=query, limit=limit
    )


@graph_router.get("/relations", response_model=list[RelationRead], summary="List relationships")
async def list_graph_relationships(
    current: Annotated[User, Depends(get_current_user)],
    session: Annotated[AsyncSession, Depends(get_db)],
    document_id: uuid.UUID | None = None,
    entity_id: uuid.UUID | None = None,
    limit: Annotated[int, Query(ge=1, le=500)] = 100,
) -> list[RelationRead]:
    """List owned relationships, optionally touching one entity."""
    return await list_relationships(
        session,
        owner_id=current.id,
        document_id=document_id,
        entity_id=entity_id,
        limit=limit,
    )


@graph_router.get(
    "/neighborhood",
    response_model=NeighborhoodResponse,
    summary="Entity neighborhood",
)
async def graph_neighborhood(
    current: Annotated[User, Depends(get_current_user)],
    session: Annotated[AsyncSession, Depends(get_db)],
    entity_id: uuid.UUID,
    depth: Annotated[int, Query(ge=1, le=3)] = 1,
    limit: Annotated[int, Query(ge=1, le=500)] = 100,
) -> NeighborhoodResponse:
    """Return a depth-bounded {nodes, edges} subgraph for visualization."""
    return await neighborhood(
        session, owner_id=current.id, entity_id=entity_id, depth=depth, limit=limit
    )


@graph_router.get("/meta", summary="Graph router metadata")
async def graph_meta() -> dict[str, str]:
    """Router metadata endpoint."""
    return meta_response("graph")


__all__ = ["graph_router"]
