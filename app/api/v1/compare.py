"""Compare router: aspect tables and version diffs."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, Request, Response
from sqlalchemy.ext.asyncio import AsyncSession

from ...core.dependencies import get_current_user
from ...core.rate_limit import limiter, standard_limit
from ...db.session import get_db
from ...models.user import User
from ...schemas.compare import CompareRequest, CompareResponse, DiffRequest, DiffResponse
from ...services.compare_service import build_comparison, build_diff
from .common import meta_response

compare_router = APIRouter(tags=["Compare"])


@compare_router.post("/table", response_model=CompareResponse, summary="Compare documents")
@limiter.limit(standard_limit)
async def compare_table(
    request: Request,
    response: Response,
    current: Annotated[User, Depends(get_current_user)],
    session: Annotated[AsyncSession, Depends(get_db)],
    payload: CompareRequest,
) -> CompareResponse:
    """Build an aspect x document comparison table with cell citations."""
    _ = request
    return await build_comparison(
        session,
        owner_id=current.id,
        document_ids=payload.document_ids,
        max_chars_per_cell=payload.max_chars_per_cell,
    )


@compare_router.post("/diff", response_model=DiffResponse, summary="Diff two versions")
@limiter.limit(standard_limit)
async def diff_versions(
    request: Request,
    response: Response,
    current: Annotated[User, Depends(get_current_user)],
    session: Annotated[AsyncSession, Depends(get_db)],
    payload: DiffRequest,
) -> DiffResponse:
    """Align two documents into added/removed/modified clause lists."""
    _ = request
    return await build_diff(
        session,
        owner_id=current.id,
        old_document_id=payload.old_document_id,
        new_document_id=payload.new_document_id,
    )


@compare_router.get("/meta", summary="Compare router metadata")
async def compare_meta() -> dict[str, str]:
    """Router metadata endpoint."""
    return meta_response("compare")


__all__ = ["compare_router"]
