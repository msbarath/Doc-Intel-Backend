"""Standalone schema reconciliation: old SQLite files upgrade on startup.

Regression test for the live failure ``no such column: users.google_sub``:
``Base.metadata.create_all`` creates missing *tables* but never adds
columns to tables written by an older app version, so every ``User`` query
broke after upgrading to migration 0007. ``ensure_standalone_schema``
closes that gap idempotently at startup (SQLite only; Postgres uses Alembic).
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy import text
from sqlalchemy.exc import OperationalError


@pytest.fixture
def schema_settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Any]:
    """Standalone Settings bound to an isolated tmp data dir."""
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
        "AUTH__JWT_SECRET": "schema-test-secret-key-please-change-0123456789abcdef",
        "AUTH__ALGORITHM": "HS256",
        "AUTH__ARGON2_TIME_COST": "1",
        "AUTH__ARGON2_MEMORY_COST_KIB": "8192",
        "AUTH__ARGON2_PARALLELISM": "1",
    }
    for key, value in env.items():
        monkeypatch.setenv(key, value)

    from app.core.settings import get_settings

    yield get_settings()
    _reset_db_state()


async def _table_columns(engine: Any, table: str) -> set[str]:
    """Return column names of a SQLite table via PRAGMA."""

    def _read(sync_conn: Any) -> set[str]:
        rows = sync_conn.execute(text(f"PRAGMA table_info({table})")).fetchall()
        return {row[1] for row in rows}

    async with engine.connect() as conn:
        return await conn.run_sync(_read)


async def _table_names(engine: Any) -> set[str]:
    """Return user table names of the SQLite file."""

    def _read(sync_conn: Any) -> set[str]:
        rows = sync_conn.execute(
            text("SELECT name FROM sqlite_master WHERE type = 'table'")
        ).fetchall()
        return {row[0] for row in rows}

    async with engine.connect() as conn:
        return await conn.run_sync(_read)


async def test_old_sqlite_file_upgrades_and_auth_recovers(schema_settings: Any) -> None:
    """Pre-0007 SQLite file: reconcile, then register/login/reset work."""
    from sqlalchemy.ext.asyncio import create_async_engine

    from app.db.session import ensure_standalone_schema, standalone_sqlite_dsn
    from app.models.base import Base
    from app.services.auth_service import (
        authenticate_user,
        consume_password_reset,
        register_user,
        request_password_reset,
    )

    engine = create_async_engine(standalone_sqlite_dsn(schema_settings))
    try:
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)

        # Simulate a pre-0007 database file written by the older app (which
        # never had the column, its index, or the reset table).
        async with engine.begin() as conn:
            await conn.run_sync(lambda sc: sc.execute(text("DROP TABLE password_reset_tokens")))
            await conn.run_sync(lambda sc: sc.execute(text("DROP INDEX ix_users_google_sub")))
            await conn.run_sync(
                lambda sc: sc.execute(text("ALTER TABLE users DROP COLUMN google_sub"))
            )
        assert "google_sub" not in await _table_columns(engine, "users")
        assert "password_reset_tokens" not in await _table_names(engine)

        # The exact live failure: every User query breaks on the stale file.
        from app.db.session import init_db_session_factory

        factory = init_db_session_factory(schema_settings)
        async with factory() as session:
            with pytest.raises(OperationalError, match="google_sub"):
                await register_user(
                    session,  # type: ignore[arg-type]
                    schema_settings,
                    email="old@example.com",
                    name="Old",
                    password="old-pass-123",  # noqa: S106 - test credential
                )
            await session.rollback()

        # Startup reconciliation upgrades the file, idempotently.
        applied = await ensure_standalone_schema(engine)
        assert sorted(applied) == ["password_reset_tokens", "users.google_sub"]
        assert await ensure_standalone_schema(engine) == []
        assert "google_sub" in await _table_columns(engine, "users")
        assert "password_reset_tokens" in await _table_names(engine)

        # Auth fully recovers on the upgraded file.
        async with factory() as session:
            user, pair = await register_user(
                session,  # type: ignore[arg-type]
                schema_settings,
                email="old@example.com",
                name="Old",
                password="old-pass-123",  # noqa: S106 - test credential
            )
            assert pair.access_token and pair.refresh_token
            await session.commit()
        async with factory() as session:
            found = await request_password_reset(session, schema_settings, email="old@example.com")
            assert found is not None
            _, raw_token = found
            await session.commit()
        async with factory() as session:
            reset_user = await consume_password_reset(
                session,
                schema_settings,
                raw_token=raw_token,
                new_password="older-pass-456",  # noqa: S106 - test credential
            )
            assert reset_user.id == user.id
            await session.commit()
        async with factory() as session:
            logged_in, _ = await authenticate_user(
                session,  # type: ignore[arg-type]
                schema_settings,
                email="old@example.com",
                password="older-pass-456",  # noqa: S106 - test credential
            )
            assert logged_in.id == user.id
            await session.commit()
    finally:
        await engine.dispose()


async def test_ensure_skips_non_sqlite(schema_settings: Any) -> None:
    """Non-SQLite engines are left alone (Alembic owns those schemas)."""
    from unittest.mock import AsyncMock

    from app.db.session import ensure_standalone_schema

    engine = AsyncMock()
    engine.dialect.name = "postgresql"
    assert await ensure_standalone_schema(engine) == []
