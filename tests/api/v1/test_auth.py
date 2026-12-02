"""Router tests for cookie-transport auth endpoints with stubbed services."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from typing import Any

import pytest
from httpx import AsyncClient

from app.core.dependencies import get_current_user
from app.models.user import User
from app.schemas.auth import TokenPair


def _make_user(*, admin: bool = False) -> User:
    now = datetime.now(UTC)
    user = User(
        email="ada@example.com",
        name="Ada",
        password_hash="argon2$stub",  # noqa: S106 - test fixture constant, not a credential
        is_active=True,
        is_admin=admin,
    )
    user.id = uuid.uuid4()
    user.created_at = now
    user.updated_at = now
    return user


def _pair() -> TokenPair:
    return TokenPair(access_token="access-stub", refresh_token="refresh-stub")  # noqa: S106 - test stub tokens


def _refresh_cookie(response: Any) -> str | None:
    """Extract the refresh-cookie value from a Set-Cookie header."""
    raw = response.headers.get("set-cookie", "")
    for part in raw.split(";"):
        part = part.strip()
        if part.startswith("docintel_refresh="):
            return part.split("=", 1)[1]
    return None


@pytest.mark.asyncio
async def test_register_login_refresh_logout_cookie_flow(
    client: AsyncClient, app: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Register/login/refresh/logout move refresh via httpOnly cookie, never JSON."""
    import app.api.v1.auth as v1

    user = _make_user()

    async def _stub_register(*args: Any, **kwargs: Any) -> tuple[User, TokenPair]:
        return user, _pair()

    async def _stub_auth(*args: Any, **kwargs: Any) -> tuple[User, TokenPair]:
        return user, _pair()

    async def _stub_rotate(*args: Any, **kwargs: Any) -> tuple[User, TokenPair]:
        return user, _pair()

    async def _stub_revoke(*args: Any, **kwargs: Any) -> None:
        return None

    monkeypatch.setattr(v1, "register_user", _stub_register)
    monkeypatch.setattr(v1, "authenticate_user", _stub_auth)
    monkeypatch.setattr(v1, "rotate_refresh_token", _stub_rotate)
    monkeypatch.setattr(v1, "revoke_refresh_token", _stub_revoke)

    reg = await client.post(
        "/api/v1/auth/register",
        json={"email": "ada@example.com", "name": "Ada", "password": "password123"},
    )
    assert reg.status_code == 201
    assert reg.json()["access_token"] == "access-stub"  # noqa: S105 - asserting stub token value
    assert "refresh_token" not in reg.json()
    set_cookie = reg.headers.get("set-cookie", "")
    assert "docintel_refresh=refresh-stub" in set_cookie
    assert "HttpOnly" in set_cookie

    login = await client.post(
        "/api/v1/auth/login",
        json={"email": "ada@example.com", "password": "password123"},
    )
    assert login.status_code == 200
    assert "refresh_token" not in login.json()
    assert _refresh_cookie(login) == "refresh-stub"

    refresh = await client.post("/api/v1/auth/refresh")
    assert refresh.status_code == 200
    assert refresh.json()["token_type"] == "bearer"  # noqa: S105 - asserting OAuth2 type literal
    assert "refresh_token" not in refresh.json()

    logout = await client.post("/api/v1/auth/logout")
    assert logout.status_code == 204
    assert "docintel_refresh=" in logout.headers.get("set-cookie", "")


@pytest.mark.asyncio
async def test_refresh_without_cookie_or_body_is_401(client: AsyncClient) -> None:
    """No presented token on either transport -> 401, never 500."""
    response = await client.post("/api/v1/auth/refresh")
    assert response.status_code == 401


@pytest.mark.asyncio
async def test_refresh_rejects_foreign_origin(client: AsyncClient) -> None:
    """CSRF layer: a foreign Origin on the cookie endpoint is forbidden."""
    response = await client.post(
        "/api/v1/auth/refresh",
        headers={"Origin": "https://evil.example"},
        cookies={"docintel_refresh": "stolen-stub"},
    )
    assert response.status_code == 403


@pytest.mark.asyncio
async def test_refresh_body_fallback_for_api_clients(
    client: AsyncClient, app: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Non-browser clients can still rotate via the JSON body field."""
    import app.api.v1.auth as v1

    user = _make_user()

    async def _stub_rotate(*args: Any, **kwargs: Any) -> tuple[User, TokenPair]:
        assert kwargs.get("refresh_token") == "body-token"
        return user, _pair()

    async def _stub_revoke(*args: Any, **kwargs: Any) -> None:
        return None

    monkeypatch.setattr(v1, "rotate_refresh_token", _stub_rotate)
    monkeypatch.setattr(v1, "revoke_refresh_token", _stub_revoke)

    refresh = await client.post("/api/v1/auth/refresh", json={"refresh_token": "body-token"})
    assert refresh.status_code == 200
    assert _refresh_cookie(refresh) == "refresh-stub"


@pytest.mark.asyncio
async def test_me_requires_auth_and_returns_profile(client: AsyncClient, app: Any) -> None:
    """GET /me returns the profile when authenticated, 401 otherwise."""
    naked = await client.get("/api/v1/auth/me")
    assert naked.status_code == 401

    user = _make_user()

    async def _override_user() -> User:
        return user

    app.dependency_overrides[get_current_user] = _override_user
    try:
        me = await client.get("/api/v1/auth/me", headers={"Authorization": "Bearer x"})
        assert me.status_code == 200
        assert me.json()["email"] == "ada@example.com"
    finally:
        app.dependency_overrides.pop(get_current_user, None)


@pytest.mark.asyncio
async def test_register_conflict_surfaces_409(
    client: AsyncClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Duplicate emails map to HTTP 409 via ConflictError."""
    import app.api.v1.auth as v1
    from app.core.exceptions import ConflictError

    async def _stub_dup(*args: Any, **kwargs: Any) -> tuple[User, TokenPair]:
        raise ConflictError(message="Email is already registered")

    monkeypatch.setattr(v1, "register_user", _stub_dup)
    response = await client.post(
        "/api/v1/auth/register",
        json={"email": "ada@example.com", "name": "Ada", "password": "password123"},
    )
    assert response.status_code == 409
