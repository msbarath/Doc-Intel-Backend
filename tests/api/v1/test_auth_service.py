"""Service tests for register/authenticate/rotate with fake sessions."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest

from app.core.exceptions import AuthenticationError, ConflictError
from app.core.security import create_refresh_token, hash_password
from app.core.settings import Settings
from app.models.refresh_token import RefreshToken
from app.models.user import User
from app.services.auth_service import (
    authenticate_user,
    register_user,
    rotate_refresh_token,
)


class _ScalarResult:
    def __init__(self, value: Any) -> None:
        self._value = value

    def scalar_one_or_none(self) -> Any:
        """Return the preset value."""
        return self._value


class _FakeSession:
    def __init__(self, responses: list[Any]) -> None:
        self._responses = list(responses)
        self.added: list[Any] = []
        self.committed = 0
        self.rolled_back = 0

    async def execute(self, _query: Any) -> _ScalarResult:
        """Pop the next preset response."""
        if not self._responses:
            raise AssertionError("FakeSession.execute called more times than expected")
        return _ScalarResult(self._responses.pop(0))

    def add(self, obj: Any) -> None:
        """Record added ORM objects."""
        self.added.append(obj)

    async def flush(self) -> None:
        """No-op flush for fakes."""
        return None

    async def commit(self) -> None:
        """Count commits (family-kill persists before raising)."""
        self.committed += 1

    async def rollback(self) -> None:
        """Count rollbacks."""
        self.rolled_back += 1


def _make_user(password_hash: str) -> User:
    now = datetime.now(UTC)
    user = User(
        email="alan@example.com",
        name="Alan",
        password_hash=password_hash,
        is_active=True,
        is_admin=False,
    )
    user.id = uuid.uuid4()
    user.created_at = now
    user.updated_at = now
    return user


@pytest.mark.asyncio
async def test_register_success_issues_pair(test_settings: Settings) -> None:
    """Registering a fresh email creates a user and token pair."""
    session = _FakeSession(responses=[None])
    user, pair = await register_user(
        session,  # type: ignore[arg-type]
        test_settings,
        email="Alan@Example.com",
        name="Alan",
        password="password123",  # noqa: S106 - test credential
    )
    assert user.email == "alan@example.com"
    assert pair.access_token and pair.refresh_token
    assert any(isinstance(obj, RefreshToken) for obj in session.added)


@pytest.mark.asyncio
async def test_register_duplicate_raises_conflict(test_settings: Settings) -> None:
    """Duplicate emails raise ConflictError without creating rows."""
    existing = _make_user("hash")
    session = _FakeSession(responses=[existing])
    with pytest.raises(ConflictError):
        await register_user(
            session,  # type: ignore[arg-type]
            test_settings,
            email="alan@example.com",
            name="Alan",
            password="password123",  # noqa: S106 - test credential
        )


@pytest.mark.asyncio
async def test_register_blank_name_raises_validation(test_settings: Settings) -> None:
    """Whitespace-only display names are rejected before any DB touch."""
    from app.core.exceptions import ValidationError

    session = _FakeSession(responses=[None])
    with pytest.raises(ValidationError):
        await register_user(
            session,  # type: ignore[arg-type]
            test_settings,
            email="alan@example.com",
            name="   ",
            password="password123",  # noqa: S106 - test credential
        )
    assert session.added == []


@pytest.mark.asyncio
async def test_authenticate_wrong_password_raises(test_settings: Settings) -> None:
    """Wrong passwords raise AuthenticationError."""
    digest = hash_password("right-password", test_settings.auth)  # noqa: S106 - test credential
    session = _FakeSession(responses=[_make_user(digest)])
    with pytest.raises(AuthenticationError):
        await authenticate_user(
            session,  # type: ignore[arg-type]
            test_settings,
            email="alan@example.com",
            password="wrong-password",  # noqa: S106 - test credential
        )


@pytest.mark.asyncio
async def test_rotate_naive_expiry_sqlite_roundtrip(test_settings: Settings) -> None:
    """Naive expires_at (SQLite strips tzinfo) still rotates and compares safely."""
    user = _make_user(hash_password("password123", test_settings.auth))  # noqa: S106 - test credential
    token, jti, family = create_refresh_token(
        user_id=user.id, family=None, auth_cfg=test_settings.auth
    )
    stored = RefreshToken(
        user_id=user.id,
        jti=jti,
        family=family,
        # SQLite returns naive datetimes: strip tzinfo to simulate the round-trip.
        expires_at=datetime.now(UTC).replace(tzinfo=None) + timedelta(days=7),
    )
    session = _FakeSession(responses=[stored, user])
    rotated_user, pair = await rotate_refresh_token(
        session,  # type: ignore[arg-type]
        test_settings,
        refresh_token=token,
    )
    assert rotated_user.id == user.id
    assert pair.access_token and pair.refresh_token
    assert stored.revoked_at is not None


@pytest.mark.asyncio
async def test_rotate_naive_expired_token_raises(test_settings: Settings) -> None:
    """Naive but past expires_at raises instead of TypeError."""
    user = _make_user(hash_password("password123", test_settings.auth))  # noqa: S106 - test credential
    token, jti, family = create_refresh_token(
        user_id=user.id, family=None, auth_cfg=test_settings.auth
    )
    stored = RefreshToken(
        user_id=user.id,
        jti=jti,
        family=family,
        expires_at=datetime.now(UTC).replace(tzinfo=None) - timedelta(days=1),
    )
    session = _FakeSession(responses=[stored])
    with pytest.raises(AuthenticationError):
        await rotate_refresh_token(
            session,  # type: ignore[arg-type]
            test_settings,
            refresh_token=token,
        )


@pytest.mark.asyncio
async def test_rotate_revoked_token_raises(test_settings: Settings) -> None:
    """Already-revoked refresh tokens cannot be rotated."""
    user = _make_user(hash_password("password123", test_settings.auth))  # noqa: S106 - test credential
    token, jti, family = create_refresh_token(
        user_id=user.id, family=None, auth_cfg=test_settings.auth
    )
    stored = RefreshToken(
        user_id=user.id,
        jti=jti,
        family=family,
        expires_at=datetime.now(UTC) + timedelta(days=7),
    )
    stored.revoked_at = datetime.now(UTC)
    session = _FakeSession(responses=[stored])
    with pytest.raises(AuthenticationError):
        await rotate_refresh_token(
            session,  # type: ignore[arg-type]
            test_settings,
            refresh_token=token,
        )
