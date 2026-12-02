"""Synthesis router: research-gap reports with citations."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, Request, Response
from sqlalchemy.ext.asyncio import AsyncSession

from ...core.dependencies import get_current_user
from ...core.rate_limit import limiter, standard_limit
from ...db.session import get_db
from ...models.user import User
from ...schemas.synthesis import SynthesisRequest, SynthesisResponse
from ...services.synthesis_service import build_synthesis
from .common import meta_response

synthesis_router = APIRouter(tags=["Synthesis"])


@synthesis_router.post(
    "/research-gaps", response_model=SynthesisResponse, summary="Synthesize research gaps"
)
@limiter.limit(standard_limit)
async def synthesize_research_gaps(
    request: Request,
    response: Response,
    current: Annotated[User, Depends(get_current_user)],
    session: Annotated[AsyncSession, Depends(get_db)],
    payload: SynthesisRequest,
) -> SynthesisResponse:
    """Synthesize themes, approaches, limitations, and gaps with citations."""
    _ = request
    return await build_synthesis(
        session,
        owner_id=current.id,
        document_ids=payload.document_ids,
        max_items_per_section=payload.max_items_per_section,
    )


@synthesis_router.get("/meta", summary="Synthesis router metadata")
async def synthesis_meta() -> dict[str, str]:
    """Router metadata endpoint."""
    return meta_response("synthesis")


__all__ = ["synthesis_router"]
