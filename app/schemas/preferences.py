"""Pydantic contracts for server-side workspace preferences.

Preferences (theme, sidebar layout) live in the ``users.preferences`` JSON
column — the same zero-setup database as everything else — so they follow
the user across devices instead of being trapped in one browser.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

ThemeMode = Literal["light", "dark"]

DEFAULT_PREFERENCES: dict[str, object] = {
    "theme": "light",
    "sidebar_collapsed": False,
}


class PreferencesRead(BaseModel):
    """Effective workspace preferences (stored values merged over defaults)."""

    model_config = ConfigDict(extra="forbid")

    theme: ThemeMode = Field(..., description="Color theme.")
    sidebar_collapsed: bool = Field(..., description="Sidebar starts collapsed.")


class PreferencesUpdate(BaseModel):
    """Partial preference patch; omitted fields are left untouched."""

    model_config = ConfigDict(extra="forbid")

    theme: ThemeMode | None = Field(default=None, description="Color theme.")
    sidebar_collapsed: bool | None = Field(default=None, description="Sidebar starts collapsed.")


__all__ = [
    "DEFAULT_PREFERENCES",
    "PreferencesRead",
    "PreferencesUpdate",
    "ThemeMode",
]
