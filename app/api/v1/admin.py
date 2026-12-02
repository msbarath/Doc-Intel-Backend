"""Admin router: policy probes requiring is_admin."""

from __future__ import annotations

from typing import Annotated, Any

from fastapi import APIRouter, Depends

from ...core.dependencies import require_admin
from ...models.user import User
from .common import meta_response

admin_router = APIRouter(tags=["Admin"])


@admin_router.get("/meta", summary="Admin router metadata")
async def admin_meta(
    _admin: Annotated[User, Depends(require_admin)],
) -> dict[str, str]:
    """Admin-only metadata probe proving the admin policy works."""
    return meta_response("admin")


@admin_router.get("/users/me", summary="Admin self probe")
async def admin_self(
    admin: Annotated[User, Depends(require_admin)],
) -> dict[str, Any]:
    """Return the admin caller's id/email as a policy smoke test."""
    return {"id": str(admin.id), "email": admin.email}


__all__ = ["admin_router"]
