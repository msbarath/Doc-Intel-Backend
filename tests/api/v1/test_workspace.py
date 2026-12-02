"""Workspace DB tests: server-side activity log + preferences.

Covers the storage that replaced browser-only persistence: activity events
are per-user isolated in the app database (standalone SQLite file, or
PostgreSQL via DSN with the same code), and preferences live in
``users.preferences``. Service tests run against a real SQLite file in an
isolated tmp dir; API tests assert auth is enforced and the happy path
round-trips over HTTP.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest


@pytest.fixture
def workspace_settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Any]:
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
        "AUTH__JWT_SECRET": "workspace-test-secret-key-please-change-0123456789abcdef",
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


async def _make_owner(
    workspace_settings: Any, email: str = "workspace@example.com"
) -> tuple[Any, Any]:
    """Create schema + register one user; return (factory, owner)."""
    from app.db.session import get_engine, init_db_session_factory
    from app.models.base import Base
    from app.services.auth_service import register_user

    init_db_session_factory(workspace_settings)
    async with get_engine(workspace_settings).begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    factory = init_db_session_factory(workspace_settings)
    async with factory() as session:
        owner, _pair = await register_user(
            session,
            workspace_settings,
            email=email,
            name="Workspace",
            password="workspace-pass-123",  # noqa: S106 - test credential
        )
        await session.commit()
        owner_id = owner.id
    async with factory() as session:
        from sqlalchemy import select

        from app.models.user import User

        owner = (await session.execute(select(User).where(User.id == owner_id))).scalar_one()
        session.expunge(owner)
    return factory, owner


async def test_activity_record_list_filter_paginate(workspace_settings: Any) -> None:
    """Recorded events list newest-first with kind filter + pagination."""
    from app.services.activity_service import list_activities, record_activity

    factory, owner = await _make_owner(workspace_settings)
    async with factory() as session:
        await record_activity(session, owner, kind="question", title="Q1", detail="d1")
        await record_activity(session, owner, kind="upload", title="U1", detail="")
        await record_activity(session, owner, kind="question", title="Q2", detail="d2")
        await session.commit()

    async with factory() as session:
        items, total = await list_activities(session, owner)
        assert total == 3
        assert [e.title for e in items] == ["Q2", "U1", "Q1"]
        questions, q_total = await list_activities(session, owner, kind="question")
        assert q_total == 2
        assert [e.title for e in questions] == ["Q2", "Q1"]
        page, _ = await list_activities(session, owner, limit=1, offset=1)
        assert [e.title for e in page] == ["U1"]


async def test_activity_prunes_beyond_cap(workspace_settings: Any) -> None:
    """Writes prune each user's log to the newest HISTORY_CAP rows."""
    from app.services import activity_service
    from app.services.activity_service import list_activities, record_activity

    factory, owner = await _make_owner(workspace_settings)
    async with factory() as session:
        old_cap, activity_service.HISTORY_CAP = activity_service.HISTORY_CAP, 3
        try:
            for i in range(5):
                await record_activity(session, owner, kind="graph", title=f"G{i}", detail="")
            await session.commit()
        finally:
            activity_service.HISTORY_CAP = old_cap

    async with factory() as session:
        items, total = await list_activities(session, owner)
        assert total == 3
        assert [e.title for e in items] == ["G4", "G3", "G2"]


async def test_activity_isolated_per_user(workspace_settings: Any) -> None:
    """Users cannot see or delete each other's events."""
    import uuid

    from app.core.exceptions import NotFoundError
    from app.services.activity_service import (
        clear_activities,
        delete_activity,
        list_activities,
        record_activity,
    )

    factory, owner = await _make_owner(workspace_settings)
    factory2, other = await _make_owner(workspace_settings, email="other@example.com")
    assert factory2 is factory
    async with factory() as session:
        event = await record_activity(session, owner, kind="comparison", title="Mine", detail="")
        await session.commit()
        event_id = event.id

    async with factory() as session:
        items, total = await list_activities(session, other)
        assert total == 0 and items == []
        with pytest.raises(NotFoundError):
            await delete_activity(session, other, activity_id=event_id)
        with pytest.raises(NotFoundError):
            await delete_activity(session, other, activity_id=uuid.uuid4())
        removed = await clear_activities(session, other)
        assert removed == 0

    async with factory() as session:
        await delete_activity(session, owner, activity_id=event_id)
        await session.commit()
        _, total = await list_activities(session, owner)
        assert total == 0


async def test_clear_returns_count(workspace_settings: Any) -> None:
    """Clearing the log reports how many rows were removed."""
    from app.services.activity_service import clear_activities, record_activity

    factory, owner = await _make_owner(workspace_settings)
    async with factory() as session:
        await record_activity(session, owner, kind="upload", title="A", detail="")
        await record_activity(session, owner, kind="upload", title="B", detail="")
        await session.commit()
        removed = await clear_activities(session, owner)
        assert removed == 2
        await session.commit()
        removed_again = await clear_activities(session, owner)
        assert removed_again == 0


async def test_preferences_defaults_and_update(workspace_settings: Any) -> None:
    """Preferences default, patch, preserve unknown keys, survive malformed data."""
    from app.services.preferences_service import get_preferences, update_preferences

    factory, owner = await _make_owner(workspace_settings)
    async with factory() as session:
        assert get_preferences(owner).theme == "light"
        assert get_preferences(owner).sidebar_collapsed is False

        updated = await update_preferences(session, owner, theme="dark", sidebar_collapsed=True)
        assert updated.theme == "dark"
        assert updated.sidebar_collapsed is True
        await session.commit()

    async with factory() as session:
        from sqlalchemy import select

        from app.models.user import User

        reloaded = (await session.execute(select(User).where(User.id == owner.id))).scalar_one()
        assert get_preferences(reloaded).theme == "dark"

        # Unknown keys are preserved; malformed known values fall back.
        reloaded.preferences = {
            "theme": "neon",
            "sidebar_collapsed": "yes",
            "custom": 42,
        }
        assert get_preferences(reloaded).theme == "light"
        assert get_preferences(reloaded).sidebar_collapsed is False
        patched = await update_preferences(session, reloaded, theme="dark")
        assert patched.theme == "dark"
        assert reloaded.preferences is not None
        assert reloaded.preferences["custom"] == 42


async def test_activity_endpoints_require_auth(
    test_settings: Any,
    mock_db_session: Any,
    mock_dependency_health_checks: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """All workspace endpoints return 401 without a bearer token."""
    from httpx import ASGITransport, AsyncClient

    from app.db.session import get_db
    from app.main import create_app

    application = create_app(settings=test_settings)

    async def _override_get_db():  # type: ignore[no-untyped-def]
        yield mock_db_session

    application.dependency_overrides[get_db] = _override_get_db
    transport = ASGITransport(app=application, raise_app_exceptions=False)
    async with AsyncClient(transport=transport, base_url="http://testserver") as client:
        assert (await client.get("/api/v1/activity")).status_code == 401
        assert (
            await client.post(
                "/api/v1/activity",
                json={"kind": "question", "title": "Q", "detail": ""},
            )
        ).status_code == 401
        assert (
            await client.delete("/api/v1/activity/00000000-0000-0000-0000-000000000000")
        ).status_code == 401
        assert (await client.delete("/api/v1/activity")).status_code == 401
        assert (await client.get("/api/v1/preferences")).status_code == 401
        assert (await client.put("/api/v1/preferences", json={"theme": "dark"})).status_code == 401


async def test_activity_preferences_http_roundtrip(workspace_settings: Any) -> None:
    """Authenticated record -> list -> delete -> clear + prefs get/put over HTTP."""
    from httpx import ASGITransport, AsyncClient

    from app.core.dependencies import get_current_user
    from app.db.session import get_db
    from app.main import create_app

    factory, owner = await _make_owner(workspace_settings, email="http@example.com")
    application = create_app(settings=workspace_settings)

    async def _override_get_db():  # type: ignore[no-untyped-def]
        session = factory()
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise
        finally:
            await session.close()

    async def _override_user() -> Any:
        return owner

    application.dependency_overrides[get_db] = _override_get_db
    application.dependency_overrides[get_current_user] = _override_user
    transport = ASGITransport(app=application, raise_app_exceptions=False)
    async with AsyncClient(transport=transport, base_url="http://testserver") as client:
        created = await client.post(
            "/api/v1/activity",
            json={"kind": "question", "title": "HTTP Q", "detail": "d"},
        )
        assert created.status_code == 201, created.text
        event_id = created.json()["id"]

        listed = await client.get("/api/v1/activity")
        assert listed.status_code == 200, listed.text
        assert listed.json()["total"] == 1

        bad_kind = await client.post(
            "/api/v1/activity", json={"kind": "nope", "title": "X", "detail": ""}
        )
        assert bad_kind.status_code == 422

        deleted = await client.delete(f"/api/v1/activity/{event_id}")
        assert deleted.status_code == 204, deleted.text
        missing = await client.delete(f"/api/v1/activity/{event_id}")
        assert missing.status_code == 404

        prefs = await client.get("/api/v1/preferences")
        assert prefs.status_code == 200, prefs.text
        assert prefs.json() == {"theme": "light", "sidebar_collapsed": False}
        saved = await client.put(
            "/api/v1/preferences", json={"theme": "dark", "sidebar_collapsed": True}
        )
        assert saved.status_code == 200, saved.text
        assert saved.json() == {"theme": "dark", "sidebar_collapsed": True}
        bad_theme = await client.put("/api/v1/preferences", json={"theme": "neon"})
        assert bad_theme.status_code == 422
