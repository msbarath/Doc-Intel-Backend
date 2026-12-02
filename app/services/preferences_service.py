"""Workspace preferences service: theme + layout in ``users.preferences``.

Preferences follow the user across devices because they live in the app
database (SQLite file standalone, PostgreSQL via DSN) — never in browser
storage. Unknown stored keys are preserved verbatim; only known fields are
interpreted, merged over :data:`DEFAULT_PREFERENCES`.
"""

from __future__ import annotations

from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession

from ..models.user import User
from ..schemas.preferences import DEFAULT_PREFERENCES, PreferencesRead, ThemeMode


def _stored_prefs(user: User) -> dict[str, Any]:
    """Return the raw stored mapping (empty when never saved)."""
    prefs = user.preferences
    if isinstance(prefs, dict):
        return dict(prefs)
    return {}


def get_preferences(user: User) -> PreferencesRead:
    """Resolve ``user``'s effective preferences (stored merged over defaults).

    Args:
        user: Preference owner.

    Returns:
        Effective preferences; malformed stored values fall back to defaults.
    """
    stored = _stored_prefs(user)
    raw_theme = stored.get("theme", DEFAULT_PREFERENCES["theme"])
    theme_value: ThemeMode = raw_theme if raw_theme == "dark" or raw_theme == "light" else "light"
    raw_collapsed = stored.get("sidebar_collapsed", DEFAULT_PREFERENCES["sidebar_collapsed"])
    collapsed_value = raw_collapsed if isinstance(raw_collapsed, bool) else False
    return PreferencesRead(theme=theme_value, sidebar_collapsed=collapsed_value)


async def update_preferences(
    session: AsyncSession,
    user: User,
    *,
    theme: str | None = None,
    sidebar_collapsed: bool | None = None,
) -> PreferencesRead:
    """Patch ``user``'s stored preferences, preserving unknown keys.

    Args:
        session: Transaction-scoped async session (``get_db`` commits).
        user: Preference owner (mutated in place).
        theme: New theme when not None (schema already restricts literals).
        sidebar_collapsed: New sidebar state when not None.

    Returns:
        Effective preferences after the patch.
    """
    stored = _stored_prefs(user)
    if theme is not None:
        stored["theme"] = theme
    if sidebar_collapsed is not None:
        stored["sidebar_collapsed"] = sidebar_collapsed
    user.preferences = stored
    session.add(user)
    await session.flush()
    return get_preferences(user)


__all__ = ["get_preferences", "update_preferences"]
