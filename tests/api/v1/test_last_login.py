"""last_login is a timezone-aware timestamp set on register/login."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy import DateTime

from app.core.settings import Settings
from app.models.user import User
from app.schemas.auth import UserRead
from app.services.auth_service import authenticate_user, register_user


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


def test_last_login_column_is_timestamptz() -> None:
    """The ORM column is DateTime(timezone=True), not free-form text."""
    column = User.__table__.c["last_login"]
    assert isinstance(column.type, DateTime)
    assert column.type.timezone is True
    assert column.nullable is True


def test_user_read_exposes_last_login() -> None:
    """The public profile contract carries the timestamp when present."""
    now = datetime.now(UTC)
    user = User(
        email="login@example.com",
        name="Login",
        password_hash="argon2$stub",  # noqa: S106 - test fixture constant
        is_active=True,
        is_admin=False,
        last_login=now,
    )
    user.id = uuid.uuid4()
    user.created_at = now
    user.updated_at = now
    read = UserRead.model_validate(user)
    assert read.last_login == now


@pytest.mark.asyncio
async def test_register_sets_last_login(test_settings: Settings) -> None:
    """Registration stamps a tz-aware last_login immediately."""
    session = _FakeSession(responses=[None])
    user, _ = await register_user(
        session,  # type: ignore[arg-type]
        test_settings,
        email="fresh@example.com",
        name="Fresh",
        password="password123",  # noqa: S106 - test credential
    )
    assert user.last_login is not None
    assert user.last_login.tzinfo is not None


@pytest.mark.asyncio
async def test_authenticate_updates_last_login(test_settings: Settings) -> None:
    """Successful login refreshes last_login to a tz-aware now."""
    from app.core.security import hash_password

    before = datetime(2020, 1, 1, tzinfo=UTC)
    user = User(
        email="returning@example.com",
        name="Returning",
        password_hash=hash_password("password123", test_settings.auth),  # noqa: S106
        is_active=True,
        is_admin=False,
        last_login=before,
    )
    user.id = uuid.uuid4()
    user.created_at = before
    user.updated_at = before
    session = _FakeSession(responses=[user])
    seen, _ = await authenticate_user(
        session,  # type: ignore[arg-type]
        test_settings,
        email="returning@example.com",
        password="password123",  # noqa: S106 - test credential
    )
    assert seen.last_login is not None
    assert seen.last_login > before
    assert seen.last_login.tzinfo is not None


def test_last_login_migration_chain() -> None:
    """Migration 0005 follows 0004 and converts the column type."""
    versions = Path(__file__).resolve().parents[3] / "app" / "db" / "migrations" / "versions"
    target = versions / "0005_last_login_timestamptz.py"
    assert target.is_file()
    text = target.read_text(encoding="utf-8")
    assert "down_revision" in text and "0004_add_processing_fields_and_indexes" in text
    assert "DateTime(timezone=True)" in text
