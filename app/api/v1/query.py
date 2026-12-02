"""Query router: grounded Q&A over owned documents."""

from __future__ import annotations

from typing import Annotated, Any

from fastapi import APIRouter, Depends, Request, Response
from sqlalchemy.ext.asyncio import AsyncSession

from ...core.dependencies import (
    get_current_user,
    get_embeddings_provider,
    get_llm_provider,
)
from ...core.rate_limit import limiter, standard_limit
from ...core.settings import Settings, get_settings_cached
from ...db.session import get_db, get_qdrant_client
from ...models.user import User
from ...schemas.query import AIStatusResponse, QueryRequest, QueryResponse
from ...services.qa_service import answer_question
from .common import meta_response

query_router = APIRouter(tags=["Query"])


def get_embeddings() -> Any:
    """Return the query-time embedding backend via the shared dependency.

    Returns:
        Embedding provider (sentence-transformers or hash fallback).
    """
    return get_embeddings_provider()


def get_llm(settings: Settings) -> Any | None:
    """Return the configured LLM provider, or None when no API key is set.

    Args:
        settings: Validated app settings.

    Returns:
        LLM provider instance or None.
    """
    return get_llm_provider(settings)


@query_router.post("/ask", response_model=QueryResponse, summary="Ask a grounded question")
@limiter.limit(standard_limit)
async def ask_question(
    request: Request,
    response: Response,
    current: Annotated[User, Depends(get_current_user)],
    session: Annotated[AsyncSession, Depends(get_db)],
    settings: Annotated[Settings, Depends(get_settings_cached)],
    payload: QueryRequest,
) -> QueryResponse:
    """Retrieve evidence, rerank, and answer strictly from cited chunks."""
    _ = request
    return await answer_question(
        session,
        get_qdrant_client(settings),
        get_embeddings(),
        settings,
        get_llm(settings),
        owner_id=current.id,
        question=payload.question,
        document_ids=payload.document_ids,
        top_k=payload.top_k,
        top_n=payload.top_n,
    )


@query_router.get("/meta", summary="Query router metadata")
async def query_meta() -> dict[str, str]:
    """Router metadata endpoint."""
    return meta_response("query")


@query_router.get("/status", response_model=AIStatusResponse, summary="AI readiness")
async def ai_status(
    settings: Annotated[Settings, Depends(get_settings_cached)],
) -> AIStatusResponse:
    """Report which AI path is live (no secrets): LLM + embeddings backend.

    Intentionally public (no auth): returns only provider/model names and
    embeddings backend/dimension, never keys. Frontend shows this so users
    know whether answers come from the configured model or will honestly
    refuse when no key is set.
    """
    provider = get_llm_provider(settings)
    llm_configured = provider is not None
    try:
        embeddings = get_embeddings_provider()
        backend_name = type(embeddings).__name__
        dimension = int(embeddings.dimension)
    except Exception:
        backend_name = "unavailable"
        dimension = 0
    return AIStatusResponse(
        llm_configured=llm_configured,
        llm_provider=settings.llm.provider,
        llm_model=settings.llm.model,
        embeddings_backend=backend_name,
        embeddings_dimension=dimension,
    )


__all__ = ["query_router"]
