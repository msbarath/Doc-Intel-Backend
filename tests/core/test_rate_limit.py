"""Tests for enforced rate limiting (core/rate_limit.py)."""

from __future__ import annotations

from typing import Any

import pytest
from httpx import AsyncClient

from app.api.v1.common import meta_response
from app.core.rate_limit import build_limiter
from app.main import create_app


def test_meta_response_shape() -> None:
    """meta_response returns the standard probe payload."""
    payload = meta_response("auth")
    assert payload == {"name": "auth", "status": "ok", "version": "0.1.0"}


def test_build_limiter_uses_settings_quotas(test_settings) -> None:  # type: ignore[no-untyped-def]
    """Limiter default quota mirrors Settings.rate_limit."""
    limiter = build_limiter(test_settings)
    assert limiter is not None
    # slowapi stores default limits; at least one limit configured.
    assert limiter._default_limits  # type: ignore[attr-defined]


def test_install_rate_limiting_attaches_middleware(test_settings) -> None:  # type: ignore[no-untyped-def]
    """install_rate_limiting wires limiter + 429 handler without crashing."""
    app = create_app(test_settings)
    assert getattr(app.state, "limiter", None) is not None


def test_routers_share_single_limiter_instance() -> None:
    """Every router decorates with the shared limiter (split instances bypass)."""
    import app.api.v1.auth as auth_v1
    import app.api.v1.compare as compare_v1
    import app.api.v1.documents as documents_v1
    import app.api.v1.graph as graph_v1
    import app.api.v1.query as query_v1
    import app.api.v1.synthesis as synthesis_v1
    from app.core import rate_limit as rate_limit_module

    for module in (auth_v1, compare_v1, documents_v1, graph_v1, query_v1, synthesis_v1):
        assert module.limiter is rate_limit_module.limiter


def test_installed_limiter_is_shared_instance(test_settings: Any) -> None:
    """app.state.limiter is the shared object routers decorate with."""
    from app.core import rate_limit as rate_limit_module

    app = create_app(test_settings)
    assert app.state.limiter is rate_limit_module.limiter


def _reset_limiter_storage() -> None:
    """Clear in-memory rate-limit counters so tests never leak quota."""
    from app.core.rate_limit import limiter

    storage: Any = getattr(limiter, "_storage", None)
    reset = getattr(storage, "reset", None)
    if callable(reset):
        reset()


@pytest.mark.asyncio
async def test_auth_rate_limit_returns_429_envelope(
    client: AsyncClient, app: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exceeding the auth quota returns 429 with the canonical envelope."""
    import uuid
    from datetime import UTC, datetime

    import app.api.v1.auth as v1
    from app.models.user import User
    from app.schemas.auth import TokenPair

    now = datetime.now(UTC)
    user = User(
        email="limited@example.com",
        name="Limited",
        password_hash="argon2$stub",  # noqa: S106 - test fixture constant
        is_active=True,
        is_admin=False,
    )
    user.id = uuid.uuid4()
    user.created_at = now
    user.updated_at = now

    async def _stub_register(*args: Any, **kwargs: Any) -> tuple[User, TokenPair]:
        return user, TokenPair(access_token="a", refresh_token="r")  # noqa: S106

    monkeypatch.setattr(v1, "register_user", _stub_register)
    _reset_limiter_storage()
    try:
        # Test env quota is 20/min for auth endpoints: 20 pass, 21st trips.
        for i in range(20):
            resp = await client.post(
                "/api/v1/auth/register",
                json={"email": f"limited{i}@example.com", "name": "L", "password": "password123"},
            )
            assert resp.status_code == 201
        limited = await client.post(
            "/api/v1/auth/register",
            json={"email": "limited21@example.com", "name": "L", "password": "password123"},
        )
        assert limited.status_code == 429
        assert limited.json()["detail"]["code"] == "rate_limit_exceeded"
    finally:
        _reset_limiter_storage()


def test_password_complexity_enforced() -> None:
    """RegisterRequest rejects trivial passwords lacking letters/digits."""
    import pytest
    from pydantic import ValidationError

    from app.schemas.auth import RegisterRequest

    with pytest.raises(ValidationError):
        RegisterRequest(email="a@b.com", name="A", password="password")  # noqa: S106 - test credential shape
    with pytest.raises(ValidationError):
        RegisterRequest(email="a@b.com", name="A", password="12345678")  # noqa: S106 - test credential shape
    ok = RegisterRequest(email="a@b.com", name="A", password="password123")  # noqa: S106 - test credential
    assert ok.password == "password123"  # noqa: S105 - asserting test value
