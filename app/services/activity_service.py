"""Workspace activity service: per-user event log in the app database.

All queries are scoped to the calling user — users can never see, modify,
or delete each other's history. Writes prune each user's log to the newest
``HISTORY_CAP`` rows so the table stays bounded without any maintenance job.
"""

from __future__ import annotations

import uuid
from typing import Literal

from sqlalchemy import delete, func, select
from sqlalchemy.ext.asyncio import AsyncSession

from ..core.exceptions import NotFoundError
from ..models.activity import ActivityEvent
from ..models.user import User

ActivityKindValue = Literal["question", "upload", "comparison", "synthesis", "graph"]

#: Maximum stored events per user; the log is newest-first and pruned on write.
HISTORY_CAP = 1000

#: Read page ceiling so one request can never dump the whole table.
MAX_LIMIT = 500


async def record_activity(
    session: AsyncSession,
    user: User,
    *,
    kind: ActivityKindValue,
    title: str,
    detail: str = "",
) -> ActivityEvent:
    """Persist one activity event for ``user`` and prune beyond the cap.

    Args:
        session: Transaction-scoped async session.
        user: Owner of the event (scoping root).
        kind: Action family.
        title: Short label (1-500 chars; enforced by the API schema).
        detail: Supporting detail.

    Returns:
        The flushed (uncommitted — ``get_db`` commits) event row.
    """
    event = ActivityEvent(user_id=user.id, kind=kind, title=title, detail=detail)
    session.add(event)
    await session.flush()
    # Prune everything older than the newest HISTORY_CAP rows for this user.
    cutoff = (
        select(ActivityEvent.id)
        .where(ActivityEvent.user_id == user.id)
        .order_by(ActivityEvent.created_at.desc(), ActivityEvent.id.desc())
        .offset(HISTORY_CAP)
    )
    await session.execute(
        delete(ActivityEvent).where(
            ActivityEvent.user_id == user.id,
            ActivityEvent.id.in_(cutoff),
        )
    )
    await session.flush()
    return event


async def list_activities(
    session: AsyncSession,
    user: User,
    *,
    kind: ActivityKindValue | None = None,
    limit: int = 100,
    offset: int = 0,
) -> tuple[list[ActivityEvent], int]:
    """List ``user``'s events newest-first with the matching total.

    Args:
        session: Transaction-scoped async session.
        user: Owner scope.
        kind: Optional action-family filter.
        limit: Page size (1-500).
        offset: Rows to skip.

    Returns:
        ``(items, total)`` where ``total`` counts all rows matching ``kind``.
    """
    bounded_limit = max(1, min(limit, MAX_LIMIT))
    bounded_offset = max(0, offset)
    filters = [ActivityEvent.user_id == user.id]
    if kind is not None:
        filters.append(ActivityEvent.kind == kind)
    total = (
        await session.execute(select(func.count()).select_from(ActivityEvent).where(*filters))
    ).scalar_one()
    rows = (
        await session.execute(
            select(ActivityEvent)
            .where(*filters)
            .order_by(ActivityEvent.created_at.desc(), ActivityEvent.id.desc())
            .limit(bounded_limit)
            .offset(bounded_offset)
        )
    ).scalars()
    return list(rows), int(total)


async def delete_activity(session: AsyncSession, user: User, *, activity_id: uuid.UUID) -> None:
    """Delete one of ``user``'s events.

    Raises:
        NotFoundError: If the id is unknown or belongs to another user.
    """
    result = await session.execute(
        select(ActivityEvent).where(
            ActivityEvent.id == activity_id,
            ActivityEvent.user_id == user.id,
        )
    )
    event = result.scalar_one_or_none()
    if event is None:
        raise NotFoundError(message="Activity event not found")
    await session.delete(event)
    await session.flush()


async def clear_activities(session: AsyncSession, user: User) -> int:
    """Delete all of ``user``'s events.

    Returns:
        Number of rows removed.
    """
    total = (
        await session.execute(
            select(func.count()).select_from(ActivityEvent).where(ActivityEvent.user_id == user.id)
        )
    ).scalar_one()
    await session.execute(delete(ActivityEvent).where(ActivityEvent.user_id == user.id))
    await session.flush()
    return int(total)


__all__ = [
    "HISTORY_CAP",
    "MAX_LIMIT",
    "clear_activities",
    "delete_activity",
    "list_activities",
    "record_activity",
]
