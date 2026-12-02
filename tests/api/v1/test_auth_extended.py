"""Extended auth tests: Remember Me, password reset, change, sessions, OAuth.

Service + HTTP tests run against a real standalone SQLite file in an
isolated tmp dir (same pattern as ``test_workspace.py``), with the settings
dependency overridden so JWT secrets and mail config match.
"""

from __future__ import annotations

import json
from collections.abc import AsyncGenerator, Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

import jwt
import pytest
from httpx import ASGITransport, AsyncClient

TEST_PASSWORD = "reset-test-pass-123"  # noqa: S105 - test credential


@pytest.fixture
def auth_settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Any]:
    """Standalone Settings with dev-inbox mail in an isolated tmp data dir."""
    from app.db.session import _reset_db_state

    _reset_db_state()
    env = {
        "APP__ENV": "local",
        "APP__STANDALONE": "true",
        "APP__DATA_DIR": str(tmp_path / "data"),
        "POSTGRES__DSN": "postgresql+asyncpg://postgres:postgres@localhost:5432/unused",
        "REDIS__DSN": "redis://localhost:6379/1",
        "QDRANT__HOST": "localhost",
        "QDRANT__PORT": "6333",
        "S3__ENDPOINT": "localhost:9000",
        "S3__ACCESS_KEY": "minioadmin",
        "S3__SECRET_KEY": "minioadmin",
        "S3__BUCKET_NAME": "unused",
        "S3__REGION": "us-east-1",
        "AUTH__JWT_SECRET": "auth-extended-test-secret-key-please-change-0123456789",
        "AUTH__ALGORITHM": "HS256",
        "AUTH__ARGON2_TIME_COST": "1",
        "AUTH__ARGON2_MEMORY_COST_KIB": "8192",
        "AUTH__ARGON2_PARALLELISM": "1",
        "MAIL__PROVIDER": "dev-inbox",
        "MAIL__RESET_URL_BASE": "http://localhost:5173/reset-password",
    }
    for key, value in env.items():
        monkeypatch.setenv(key, value)

    from app.core.settings import get_settings

    yield get_settings()
    _reset_db_state()


@pytest.fixture(autouse=True)
def _reset_rate_limits() -> Iterator[None]:
    """Isolate slowapi quotas so auth-route tests never flake on 429."""
    import logging

    from app.core.rate_limit import limiter

    logger = logging.getLogger(__name__)
    storage = getattr(limiter, "_storage", None)
    if storage is not None:
        try:
            storage.reset()
        except Exception as exc:
            logger.debug("rate-limit storage reset failed", extra={"exc": str(exc)})
    yield
    if storage is not None:
        try:
            storage.reset()
        except Exception as exc:
            logger.debug("rate-limit storage reset failed", extra={"exc": str(exc)})


async def _make_factory(auth_settings: Any) -> Any:
    """Create schema in the isolated standalone DB; return session factory."""
    from app.db.session import get_engine, init_db_session_factory
    from app.models.base import Base

    init_db_session_factory(auth_settings)
    async with get_engine(auth_settings).begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    return init_db_session_factory(auth_settings)


async def _make_client(auth_settings: Any, factory: Any) -> AsyncGenerator[AsyncClient, None]:
    """Build an ASGI client with real DB sessions and test settings."""
    from app.core.settings import get_settings_cached
    from app.db.session import get_db
    from app.main import create_app

    application = create_app(settings=auth_settings)

    async def _override_get_db() -> AsyncGenerator[Any, None]:
        session = factory()
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise
        finally:
            await session.close()

    async def _override_settings() -> Any:
        return auth_settings

    application.dependency_overrides[get_db] = _override_get_db
    application.dependency_overrides[get_settings_cached] = _override_settings
    transport = ASGITransport(app=application, raise_app_exceptions=False)
    async with AsyncClient(transport=transport, base_url="http://testserver") as client:
        yield client


def _refresh_cookie(response: Any) -> str:
    """Extract the raw refresh JWT from a Set-Cookie header."""
    raw = response.headers.get("set-cookie", "")
    assert "docintel_refresh=" in raw, f"missing refresh cookie: {raw!r}"
    chunk = raw.split("docintel_refresh=", 1)[1].split(";", 1)[0]
    return chunk


def _decode(auth_settings: Any, token: str) -> dict[str, Any]:
    return jwt.decode(
        token,
        auth_settings.auth.jwt_secret.get_secret_value(),
        algorithms=[auth_settings.auth.algorithm.value],
    )


async def _register(client: AsyncClient, email: str, *, remember_me: bool = False) -> Any:
    response = await client.post(
        "/api/v1/auth/register",
        json={
            "email": email,
            "name": "Test User",
            "password": TEST_PASSWORD,
            "remember_me": remember_me,
        },
    )
    assert response.status_code == 201, response.text
    return response


# ---------------------------------------------------------------------------
# Remember Me
# ---------------------------------------------------------------------------


async def test_remember_me_controls_cookie_and_token_ttl(auth_settings: Any) -> None:
    """Unchecked = session cookie + short TTL; checked = persistent + full TTL."""
    factory = await _make_factory(auth_settings)
    async for client in _make_client(auth_settings, factory):
        session_resp = await _register(client, "session@example.com")
        session_cookie = session_resp.headers.get("set-cookie", "").lower()
        assert "max-age" not in session_cookie, session_cookie
        assert "expires" not in session_cookie, session_cookie
        session_claims = _decode(auth_settings, _refresh_cookie(session_resp))
        assert session_claims.get("remember") is False
        session_ttl = session_claims["exp"] - session_claims["iat"]
        assert abs(session_ttl - 24 * 3600) < 120

        remember_resp = await _register(client, "remember@example.com", remember_me=True)
        remember_cookie = remember_resp.headers.get("set-cookie", "").lower()
        assert "max-age" in remember_cookie, remember_cookie
        remember_claims = _decode(auth_settings, _refresh_cookie(remember_resp))
        assert remember_claims.get("remember") is True
        remember_ttl = remember_claims["exp"] - remember_claims["iat"]
        assert abs(remember_ttl - 7 * 24 * 3600) < 120


async def test_rotation_preserves_session_class(auth_settings: Any) -> None:
    """Refresh rotation keeps short sessions short (and persistent ones persistent)."""
    factory = await _make_factory(auth_settings)
    async for client in _make_client(auth_settings, factory):
        await _register(client, "rotate@example.com")
        rotated = await client.post("/api/v1/auth/refresh")
        assert rotated.status_code == 200, rotated.text
        rotated_cookie = rotated.headers.get("set-cookie", "").lower()
        assert "max-age" not in rotated_cookie, rotated_cookie
        claims = _decode(auth_settings, _refresh_cookie(rotated))
        assert claims.get("remember") is False


async def test_legacy_token_without_claim_defaults_persistent(auth_settings: Any) -> None:
    """Pre-feature refresh tokens (no remember claim) keep the 7-day behavior."""
    from app.core.cookies import cookie_params_for_refresh_token
    from app.models.refresh_token import RefreshToken
    from app.models.user import User

    factory = await _make_factory(auth_settings)
    async with factory() as session:
        user = User(
            email="legacy@example.com",
            name="Legacy",
            password_hash="x",  # noqa: S106 - placeholder hash, never verified
            is_active=True,
            is_admin=False,
        )
        session.add(user)
        await session.flush()
        # Legacy token: no "remember" claim at all.
        payload = {
            "sub": str(user.id),
            "type": "refresh",
            "exp": datetime.now(UTC) + timedelta(days=7),
            "iat": datetime.now(UTC),
            "jti": "legacyjti",
            "family": "legacyfamily",
        }
        legacy = jwt.encode(
            payload,
            auth_settings.auth.jwt_secret.get_secret_value(),
            algorithm="HS256",
        )
        session.add(
            RefreshToken(
                user_id=user.id,
                jti="legacyjti",
                family="legacyfamily",
                expires_at=datetime.now(UTC) + timedelta(days=7),
            )
        )
        await session.commit()
    max_age, persistent = cookie_params_for_refresh_token(legacy, auth_settings)
    assert persistent is True
    assert abs(max_age - 7 * 24 * 3600) < 120


# ---------------------------------------------------------------------------
# Refresh rotation race (grace window vs family murder)
# ---------------------------------------------------------------------------


async def test_concurrent_refresh_race_keeps_session_alive(auth_settings: Any) -> None:
    """Two tabs refreshing at once must not log the user out everywhere."""
    import asyncio

    factory = await _make_factory(auth_settings)
    async for client in _make_client(auth_settings, factory):
        await _register(client, "race@example.com")
        first, second = await asyncio.gather(
            client.post("/api/v1/auth/refresh"),
            client.post("/api/v1/auth/refresh"),
        )
        assert first.status_code == 200, first.text
        assert second.status_code == 200, second.text
        # The family survived: the newest cookie still rotates fine.
        again = await client.post("/api/v1/auth/refresh")
        assert again.status_code == 200, again.text


async def test_stale_replay_outside_window_still_kills_family(auth_settings: Any) -> None:
    """A replay minutes later is theft: 401 and the whole family dies."""
    from datetime import timedelta

    from sqlalchemy import update

    from app.models.refresh_token import RefreshToken

    async def _post_raw(client: Any, raw: str) -> Any:
        client.cookies.clear()
        return await client.post(
            "/api/v1/auth/refresh", headers={"Cookie": f"docintel_refresh={raw}"}
        )

    factory = await _make_factory(auth_settings)
    async for client in _make_client(auth_settings, factory):
        first = await _register(client, "stale@example.com")
        old_raw = _refresh_cookie(first)
        rotated = await client.post("/api/v1/auth/refresh")
        assert rotated.status_code == 200
        fresh_raw = _refresh_cookie(rotated)
        async with factory() as session:
            await session.execute(
                update(RefreshToken)
                .where(RefreshToken.jti == _decode(auth_settings, old_raw)["jti"])
                .values(revoked_at=datetime.now(UTC) - timedelta(seconds=120))
            )
            await session.commit()
        # Replay the aged-out token: 401, and the family dies with it.
        replay = await _post_raw(client, old_raw)
        assert replay.status_code == 401
        dead = await _post_raw(client, fresh_raw)
        assert dead.status_code == 401


# ---------------------------------------------------------------------------
# Password reset (dev-inbox delivery)
# ---------------------------------------------------------------------------


def _read_inbox_token(auth_settings: Any) -> str:
    inbox = Path(auth_settings.app.data_dir) / "dev_mail_inbox"
    files = sorted(inbox.glob("password_reset_*.json"))
    assert files, "expected a dev-inbox artifact"
    payload = json.loads(files[-1].read_text("utf-8"))
    assert payload["note"].startswith("Development inbox")
    token = parse_qs(urlparse(payload["reset_url"]).query)["token"][0]
    assert len(token) >= 16
    return token


def _inbox_count(auth_settings: Any) -> int:
    inbox = Path(auth_settings.app.data_dir) / "dev_mail_inbox"
    if not inbox.exists():
        return 0
    return len(list(inbox.glob("password_reset_*.json")))


async def test_forgot_reset_dev_flow_end_to_end(auth_settings: Any) -> None:
    """Forgot -> dev inbox -> reset -> old session dead -> new login works."""
    factory = await _make_factory(auth_settings)
    async for client in _make_client(auth_settings, factory):
        await _register(client, "reset@example.com")

        forgot = await client.post(
            "/api/v1/auth/forgot-password", json={"email": "reset@example.com"}
        )
        assert forgot.status_code == 200, forgot.text
        body = forgot.json()
        assert body["status"] == "ok"
        assert body["delivery"] == "dev-inbox"
        assert "no external" in body["detail"].lower()
        raw_token = _read_inbox_token(auth_settings)

        weak = await client.post(
            "/api/v1/auth/reset-password",
            json={"token": raw_token, "new_password": "short"},
        )
        assert weak.status_code == 422

        done = await client.post(
            "/api/v1/auth/reset-password",
            json={"token": raw_token, "new_password": "brand-new-pass-456"},
        )
        assert done.status_code == 200, done.text

        # Old session revoked by the reset.
        stale = await client.post("/api/v1/auth/refresh")
        assert stale.status_code == 401

        # New password works; reuse of the token fails (single-use).
        login = await client.post(
            "/api/v1/auth/login",
            json={"email": "reset@example.com", "password": "brand-new-pass-456"},
        )
        assert login.status_code == 200, login.text
        reuse = await client.post(
            "/api/v1/auth/reset-password",
            json={"token": raw_token, "new_password": "another-pass-789"},
        )
        assert reuse.status_code == 401


async def test_forgot_unknown_email_identical_no_artifact(auth_settings: Any) -> None:
    """Unknown emails get the identical response and create no artifact."""
    factory = await _make_factory(auth_settings)
    async for client in _make_client(auth_settings, factory):
        before = _inbox_count(auth_settings)
        response = await client.post(
            "/api/v1/auth/forgot-password", json={"email": "nobody@example.com"}
        )
        assert response.status_code == 200, response.text
        assert response.json()["delivery"] == "dev-inbox"
        assert _inbox_count(auth_settings) == before


async def test_forgot_disabled_returns_503(
    auth_settings: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """MAIL__PROVIDER=none returns 503 instead of faking delivery."""
    monkeypatch.setenv("MAIL__PROVIDER", "none")
    from app.core.settings import get_settings

    disabled = get_settings()
    # Reuse the same DB file so tables exist.
    disabled.app.data_dir = auth_settings.app.data_dir
    factory = await _make_factory(auth_settings)
    async for client in _make_client(disabled, factory):
        response = await client.post(
            "/api/v1/auth/forgot-password", json={"email": "any@example.com"}
        )
        assert response.status_code == 503
        assert "not configured" in response.text.lower()


async def test_reset_invalid_token_rejected(auth_settings: Any) -> None:
    """Garbage tokens are rejected without revealing anything."""
    factory = await _make_factory(auth_settings)
    async for client in _make_client(auth_settings, factory):
        response = await client.post(
            "/api/v1/auth/reset-password",
            json={"token": "not-a-real-token-0123456789", "new_password": "new-pass-123"},
        )
        assert response.status_code == 401


# ---------------------------------------------------------------------------
# Change password + sessions
# ---------------------------------------------------------------------------


async def test_change_password_revokes_sessions(auth_settings: Any) -> None:
    """Wrong current password fails; success revokes all sessions."""
    factory = await _make_factory(auth_settings)
    async for client in _make_client(auth_settings, factory):
        reg = await _register(client, "change@example.com")
        access = reg.json()["access_token"]

        bad = await client.post(
            "/api/v1/auth/change-password",
            headers={"Authorization": f"Bearer {access}"},
            json={"current_password": "wrong-pass-000", "new_password": "new-pass-111"},
        )
        assert bad.status_code == 401

        good = await client.post(
            "/api/v1/auth/change-password",
            headers={"Authorization": f"Bearer {access}"},
            json={"current_password": TEST_PASSWORD, "new_password": "changed-pass-222"},
        )
        assert good.status_code == 204, good.text

        old_login = await client.post(
            "/api/v1/auth/login",
            json={"email": "change@example.com", "password": TEST_PASSWORD},
        )
        assert old_login.status_code == 401
        new_login = await client.post(
            "/api/v1/auth/login",
            json={"email": "change@example.com", "password": "changed-pass-222"},
        )
        assert new_login.status_code == 200, new_login.text


async def test_sessions_list_and_revoke(auth_settings: Any) -> None:
    """Two logins -> two sessions -> revoke one -> revoke others."""
    factory = await _make_factory(auth_settings)
    async for client in _make_client(auth_settings, factory):
        await _register(client, "sessions@example.com")
        second = await client.post(
            "/api/v1/auth/login",
            json={"email": "sessions@example.com", "password": TEST_PASSWORD},
        )
        assert second.status_code == 200
        second_access = second.json()["access_token"]

        listed = await client.get(
            "/api/v1/auth/sessions",
            headers={"Authorization": f"Bearer {second_access}"},
        )
        assert listed.status_code == 200, listed.text
        items = listed.json()["items"]
        assert len(items) == 2
        assert "refresh_token" not in listed.text
        assert sum(1 for item in items if item["is_current"]) == 1
        other_id = next(item["id"] for item in items if not item["is_current"])

        revoked_one = await client.delete(
            f"/api/v1/auth/sessions/{other_id}",
            headers={"Authorization": f"Bearer {second_access}"},
        )
        assert revoked_one.status_code == 204, revoked_one.text

        missing = await client.delete(
            "/api/v1/auth/sessions/00000000-0000-0000-0000-000000000000",
            headers={"Authorization": f"Bearer {second_access}"},
        )
        assert missing.status_code == 404

        third = await client.post(
            "/api/v1/auth/login",
            json={"email": "sessions@example.com", "password": TEST_PASSWORD},
        )
        third_access = third.json()["access_token"]
        others = await client.request(
            "DELETE",
            "/api/v1/auth/sessions",
            headers={"Authorization": f"Bearer {third_access}"},
        )
        assert others.status_code == 200, others.text
        assert others.json()["revoked"] >= 1


async def test_sessions_cannot_revoke_foreign(auth_settings: Any) -> None:
    """User A cannot revoke user B's session (404, no leakage)."""
    factory = await _make_factory(auth_settings)
    async for client in _make_client(auth_settings, factory):
        await _register(client, "owner-a@example.com")
        await _register(client, "owner-b@example.com")
        login_b = await client.post(
            "/api/v1/auth/login",
            json={"email": "owner-b@example.com", "password": TEST_PASSWORD},
        )
        access_a = (
            await client.post(
                "/api/v1/auth/login",
                json={"email": "owner-a@example.com", "password": TEST_PASSWORD},
            )
        ).json()["access_token"]
        sessions_b = (
            await client.get(
                "/api/v1/auth/sessions",
                headers={"Authorization": f"Bearer {login_b.json()['access_token']}"},
            )
        ).json()["items"]
        foreign_id = sessions_b[0]["id"]
        denied = await client.delete(
            f"/api/v1/auth/sessions/{foreign_id}",
            headers={"Authorization": f"Bearer {access_a}"},
        )
        assert denied.status_code == 404


# ---------------------------------------------------------------------------
# Google OAuth
# ---------------------------------------------------------------------------


async def test_oauth_disabled_gates_cleanly(auth_settings: Any) -> None:
    """Without GOOGLE__* config: status false, url 501, callback redirects."""
    factory = await _make_factory(auth_settings)
    async for client in _make_client(auth_settings, factory):
        status_resp = await client.get("/api/v1/auth/oauth-status")
        assert status_resp.status_code == 200
        assert status_resp.json() == {"google_enabled": False}

        url_resp = await client.get("/api/v1/auth/google/url")
        assert url_resp.status_code == 503
        assert "not configured" in url_resp.text.lower()

        callback = await client.get(
            "/api/v1/auth/google/callback", params={"code": "x", "state": "y"}
        )
        assert callback.status_code == 302
        assert "oauth_error=google_not_configured" in callback.headers["location"]


async def test_oauth_state_and_tokeninfo_validation(
    auth_settings: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Unit checks: state CSRF + tokeninfo audience/email/expiry rules."""
    from app.core.exceptions import AuthenticationError, DependencyError
    from app.services.google_oauth import (
        build_authorization_url,
        validate_state,
        verify_tokeninfo,
    )

    with pytest.raises(DependencyError):
        build_authorization_url(auth_settings, next_path="/")

    with pytest.raises(AuthenticationError):
        validate_state(auth_settings, state="")
    with pytest.raises(AuthenticationError):
        validate_state(auth_settings, state="forged-state")

    monkeypatch.setenv("GOOGLE__CLIENT_ID", "test-client-id")
    monkeypatch.setenv("GOOGLE__CLIENT_SECRET", "test-client-secret")
    monkeypatch.setenv("GOOGLE__REDIRECT_URI", "http://localhost:8000/api/v1/auth/google/callback")
    from app.core.settings import get_settings

    enabled = get_settings()
    assert enabled.google.enabled is True
    with pytest.raises(AuthenticationError):
        build_authorization_url(enabled, next_path="https://evil.example.com/")
    url = build_authorization_url(enabled, next_path="/graph")
    assert "accounts.google.com" in url
    assert validate_state(enabled, state=url.split("state=")[1].split("&")[0]) == "/graph"

    future = int((datetime.now(UTC) + timedelta(hours=1)).timestamp())
    good = {
        "aud": None,
        "exp": future,
        "email": "guser@example.com",
        "email_verified": "true",
        "sub": "google-sub-1",
        "name": "G User",
    }
    with pytest.raises(AuthenticationError):
        verify_tokeninfo(auth_settings, tokeninfo=good)


async def test_oauth_happy_path_creates_and_links_user(
    auth_settings: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Callback with mocked Google exchange creates, then reuses, one user."""
    import app.api.v1.auth as auth_module

    monkeypatch.setenv("GOOGLE__CLIENT_ID", "test-client-id")
    monkeypatch.setenv("GOOGLE__CLIENT_SECRET", "test-client-secret")
    monkeypatch.setenv("GOOGLE__REDIRECT_URI", "http://localhost:8000/api/v1/auth/google/callback")
    from app.core.settings import get_settings

    enabled = get_settings()
    enabled.app.data_dir = auth_settings.app.data_dir

    async def _fake_exchange(**kwargs: Any) -> dict[str, Any]:
        return {"id_token": "fake-id-token"}

    async def _fake_tokeninfo(**kwargs: Any) -> dict[str, Any]:
        return {
            "aud": "test-client-id",
            "exp": int((datetime.now(UTC) + timedelta(hours=1)).timestamp()),
            "email": "guser@example.com",
            "email_verified": "true",
            "sub": "google-sub-1",
            "name": "G User",
            "picture": "https://example.com/pic.png",
        }

    monkeypatch.setattr(auth_module, "_exchange_code", _fake_exchange)
    monkeypatch.setattr(auth_module, "_fetch_tokeninfo", _fake_tokeninfo)

    factory = await _make_factory(auth_settings)
    async for client in _make_client(enabled, factory):
        status_resp = await client.get("/api/v1/auth/oauth-status")
        assert status_resp.json() == {"google_enabled": True}

        url_resp = await client.get("/api/v1/auth/google/url", params={"next": "/"})
        assert url_resp.status_code == 200, url_resp.text
        auth_url = url_resp.json()["authorization_url"]
        state = parse_qs(urlparse(auth_url).query)["state"][0]

        first = await client.get(
            "/api/v1/auth/google/callback", params={"code": "code-1", "state": state}
        )
        assert first.status_code == 302, first.text
        assert "set-cookie" in first.headers
        assert first.headers["location"].endswith("/")

        from sqlalchemy import func, select

        from app.models.user import User

        async with factory() as session:
            count = (await session.execute(select(func.count()).select_from(User))).scalar_one()
            assert count == 1

        second = await client.get(
            "/api/v1/auth/google/callback", params={"code": "code-2", "state": state}
        )
        assert second.status_code == 302
        async with factory() as session:
            count = (await session.execute(select(func.count()).select_from(User))).scalar_one()
            assert count == 1


async def test_oauth_unverified_email_redirects_error(
    auth_settings: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Unverified Google emails redirect with unverified_email (no account)."""
    import app.api.v1.auth as auth_module

    monkeypatch.setenv("GOOGLE__CLIENT_ID", "test-client-id")
    monkeypatch.setenv("GOOGLE__CLIENT_SECRET", "test-client-secret")
    monkeypatch.setenv("GOOGLE__REDIRECT_URI", "http://localhost:8000/api/v1/auth/google/callback")
    from app.core.settings import get_settings

    enabled = get_settings()
    enabled.app.data_dir = auth_settings.app.data_dir

    async def _fake_exchange(**kwargs: Any) -> dict[str, Any]:
        return {"id_token": "fake-id-token"}

    async def _fake_tokeninfo(**kwargs: Any) -> dict[str, Any]:
        return {
            "aud": "test-client-id",
            "exp": int((datetime.now(UTC) + timedelta(hours=1)).timestamp()),
            "email": "unverified@example.com",
            "email_verified": "false",
            "sub": "google-sub-9",
            "name": "Unverified",
        }

    monkeypatch.setattr(auth_module, "_exchange_code", _fake_exchange)
    monkeypatch.setattr(auth_module, "_fetch_tokeninfo", _fake_tokeninfo)

    factory = await _make_factory(auth_settings)
    async for client in _make_client(enabled, factory):
        url_resp = await client.get("/api/v1/auth/google/url")
        state = parse_qs(urlparse(url_resp.json()["authorization_url"]).query)["state"][0]
        callback = await client.get(
            "/api/v1/auth/google/callback", params={"code": "code-9", "state": state}
        )
        assert callback.status_code == 302
        assert "oauth_error=unverified_email" in callback.headers["location"]

        from sqlalchemy import func, select

        from app.models.user import User

        async with factory() as session:
            count = (await session.execute(select(func.count()).select_from(User))).scalar_one()
            assert count == 0


# ---------------------------------------------------------------------------
# Settings validation
# ---------------------------------------------------------------------------


def test_auth_settings_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    """Inconsistent auth/mail/google settings refuse to validate."""
    import pydantic

    from app.core.settings import Settings

    base = {
        "APP__ENV": "local",
        "POSTGRES__DSN": "postgresql+asyncpg://u:p@localhost:5432/db",
        "REDIS__DSN": "redis://localhost:6379/0",
        "QDRANT__HOST": "localhost",
        "S3__ENDPOINT": "localhost:9000",
        "S3__ACCESS_KEY": "minioadmin",
        "S3__SECRET_KEY": "minioadmin",
        "S3__BUCKET_NAME": "bkt",
        "AUTH__JWT_SECRET": "validation-test-secret-key-please-change-0123456789",
    }
    for key, value in base.items():
        monkeypatch.setenv(key, value)

    monkeypatch.setenv("AUTH__REFRESH_TOKEN_EXPIRE_DAYS", "7")
    monkeypatch.setenv("AUTH__REFRESH_TOKEN_EXPIRE_DAYS_SESSION", "30")
    with pytest.raises(pydantic.ValidationError):
        Settings()  # type: ignore[call-arg]
    monkeypatch.delenv("AUTH__REFRESH_TOKEN_EXPIRE_DAYS_SESSION")

    monkeypatch.setenv("MAIL__PROVIDER", "smtp")
    with pytest.raises(pydantic.ValidationError):
        Settings()  # type: ignore[call-arg]
    monkeypatch.delenv("MAIL__PROVIDER", raising=False)

    monkeypatch.setenv("APP__ENV", "prod")
    monkeypatch.setenv("MAIL__PROVIDER", "dev-inbox")
    monkeypatch.setenv("APP__STANDALONE", "false")
    with pytest.raises(pydantic.ValidationError):
        Settings()  # type: ignore[call-arg]
