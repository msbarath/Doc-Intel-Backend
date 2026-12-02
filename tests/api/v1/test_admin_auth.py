"""Admin authorization: admin routes require an active admin caller."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from typing import Any

import pytest
from httpx import AsyncClient

from app.core.dependencies import get_current_user
from app.models.user import User


def _make_user(*, admin: bool) -> User:
    now = datetime.now(UTC)
    user = User(
        email="admin-case@example.com",
        name="Admin Case",
        password_hash="argon2$stub",  # noqa: S106 - test fixture constant
        is_active=True,
        is_admin=admin,
    )
    user.id = uuid.uuid4()
    user.created_at = now
    user.updated_at = now
    return user


@pytest.mark.asyncio
async def test_admin_endpoints_reject_unauthenticated(client: AsyncClient) -> None:
    """No bearer token means 401 on every admin route."""
    for path in ("/api/v1/admin/meta", "/api/v1/admin/users/me"):
        resp = await client.get(path)
        assert resp.status_code == 401


@pytest.mark.asyncio
async def test_admin_endpoints_forbid_non_admin(client: AsyncClient, app: Any) -> None:
    """Authenticated non-admin callers get 403 (never admin data)."""

    async def _override_user() -> User:
        return _make_user(admin=False)

    app.dependency_overrides[get_current_user] = _override_user
    try:
        for path in ("/api/v1/admin/meta", "/api/v1/admin/users/me"):
            resp = await client.get(path)
            assert resp.status_code == 403
            assert resp.json()["detail"]["code"] == "forbidden"
    finally:
        app.dependency_overrides.pop(get_current_user, None)


@pytest.mark.asyncio
async def test_admin_endpoints_allow_admin(client: AsyncClient, app: Any) -> None:
    """Admin callers reach both probes and see their own identity."""

    async def _override_user() -> User:
        return _make_user(admin=True)

    app.dependency_overrides[get_current_user] = _override_user
    try:
        meta = await client.get("/api/v1/admin/meta")
        assert meta.status_code == 200
        assert meta.json()["name"] == "admin"

        whoami = await client.get("/api/v1/admin/users/me")
        assert whoami.status_code == 200
        assert whoami.json()["email"] == "admin-case@example.com"
    finally:
        app.dependency_overrides.pop(get_current_user, None)
