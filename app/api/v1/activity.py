"""Activity router: server-side workspace history for the authenticated user."""

from __future__ import annotations

import uuid
from typing import Annotated

from fastapi import APIRouter, Depends, Query, status
from sqlalchemy.ext.asyncio import AsyncSession

from ...core.dependencies import get_current_user
from ...core.settings import Settings, get_settings_cached
from ...db.session import get_db
from ...models.user import User
from ...schemas.activity import ActivityCreate, ActivityKind, ActivityList, ActivityRead
from ...services.activity_service import (
    clear_activities,
    delete_activity,
    list_activities,
    record_activity,
)

activity_router = APIRouter(tags=["Activity"])


@activity_router.post(
    "",
    response_model=ActivityRead,
    status_code=status.HTTP_201_CREATED,
    summary="Record a workspace action",
)
async def create_activity(
    payload: ActivityCreate,
    current: Annotated[User, Depends(get_current_user)],
    session: Annotated[AsyncSession, Depends(get_db)],
    settings: Annotated[Settings, Depends(get_settings_cached)],
) -> ActivityRead:
    """Persist one activity event for the caller (pruned to the newest 1000).

    Args:
        payload: Action family, title, and detail.
        current: Authenticated owner.
        session: Transaction-scoped session (committed by ``get_db``).
        settings: Application settings (reserved for future caps).

    Returns:
        The stored event.
    """
    _ = settings
    event = await record_activity(
        session, current, kind=payload.kind, title=payload.title, detail=payload.detail
    )
    return ActivityRead.model_validate(event)


@activity_router.get(
    "",
    response_model=ActivityList,
    summary="List workspace activity, newest first",
)
async def read_activities(
    current: Annotated[User, Depends(get_current_user)],
    session: Annotated[AsyncSession, Depends(get_db)],
    kind: Annotated[ActivityKind | None, Query(description="Filter by action family.")] = None,
    limit: Annotated[int, Query(ge=1, le=500)] = 100,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> ActivityList:
    """List the caller's events newest-first with the matching total.

    Args:
        current: Authenticated owner.
        session: Transaction-scoped session.
        kind: Optional family filter (question, upload, comparison, ...).
        limit: Page size (1-500).
        offset: Rows to skip.

    Returns:
        Newest-first page plus the total count.
    """
    allowed = {"question", "upload", "comparison", "synthesis", "graph"}
    family = kind if kind in allowed else None
    items, total = await list_activities(session, current, kind=family, limit=limit, offset=offset)
    return ActivityList(items=[ActivityRead.model_validate(e) for e in items], total=total)


@activity_router.delete(
    "/{activity_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Delete one activity event",
)
async def remove_activity(
    activity_id: uuid.UUID,
    current: Annotated[User, Depends(get_current_user)],
    session: Annotated[AsyncSession, Depends(get_db)],
) -> None:
    """Delete one of the caller's events (404 when unknown or not owned).

    Args:
        activity_id: Event UUID.
        current: Authenticated owner.
        session: Transaction-scoped session.
    """
    await delete_activity(session, current, activity_id=activity_id)


@activity_router.delete(
    "",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Clear all workspace activity",
)
async def clear_activity(
    current: Annotated[User, Depends(get_current_user)],
    session: Annotated[AsyncSession, Depends(get_db)],
) -> None:
    """Delete every event belonging to the caller.

    Args:
        current: Authenticated owner.
        session: Transaction-scoped session.
    """
    await clear_activities(session, current)


__all__ = ["activity_router"]
