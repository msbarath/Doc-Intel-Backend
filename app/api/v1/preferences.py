"""Preferences router: theme + layout stored in the app database."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends
from sqlalchemy.ext.asyncio import AsyncSession

from ...core.dependencies import get_current_user
from ...db.session import get_db
from ...models.user import User
from ...schemas.preferences import PreferencesRead, PreferencesUpdate
from ...services.preferences_service import get_preferences, update_preferences

preferences_router = APIRouter(tags=["Preferences"])


@preferences_router.get(
    "",
    response_model=PreferencesRead,
    summary="Read workspace preferences",
)
async def read_preferences(
    current: Annotated[User, Depends(get_current_user)],
) -> PreferencesRead:
    """Return the caller's effective preferences (stored over defaults).

    Args:
        current: Authenticated owner.

    Returns:
        Effective theme + sidebar preferences.
    """
    return get_preferences(current)


@preferences_router.put(
    "",
    response_model=PreferencesRead,
    summary="Update workspace preferences",
)
async def write_preferences(
    payload: PreferencesUpdate,
    current: Annotated[User, Depends(get_current_user)],
    session: Annotated[AsyncSession, Depends(get_db)],
) -> PreferencesRead:
    """Patch the caller's preferences; omitted fields are untouched.

    Args:
        payload: Partial preference patch.
        current: Authenticated owner.
        session: Transaction-scoped session (committed by ``get_db``).

    Returns:
        Effective preferences after the patch.
    """
    return await update_preferences(
        session,
        current,
        theme=payload.theme,
        sidebar_collapsed=payload.sidebar_collapsed,
    )


__all__ = ["preferences_router"]
