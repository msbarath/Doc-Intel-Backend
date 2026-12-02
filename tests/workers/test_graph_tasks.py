"""Tests for the extract_graph worker entrypoint with stubbed pipeline."""

from __future__ import annotations

import uuid
from typing import Any

import pytest

import app.workers.tasks as tasks_module
from app.core.exceptions import NotFoundError
from app.core.settings import Settings


class _FakeCM:
    def __init__(self, session: Any) -> None:
        self._session = session

    async def __aenter__(self) -> Any:
        """Yield the preset session."""
        return self._session

    async def __aexit__(self, *args: Any) -> None:
        """No-op exit."""
        return None


class _FakeFactory:
    def __init__(self, session: Any) -> None:
        self._session = session

    def __call__(self) -> _FakeCM:
        """Return a context manager yielding the session."""
        return _FakeCM(self._session)


class _FakeSession:
    async def commit(self) -> None:
        """No-op commit (mirrors AsyncSession.commit)."""

    async def rollback(self) -> None:
        """No-op rollback (mirrors AsyncSession.rollback)."""


@pytest.mark.asyncio
async def test_extract_graph_task_happy_path(
    monkeypatch: pytest.MonkeyPatch, test_settings: Settings
) -> None:
    """Task returns ok + counts from the stubbed service layer."""
    owner, doc = uuid.uuid4(), uuid.uuid4()
    seen: dict[str, Any] = {}

    async def _stub_extract(session: Any, **kwargs: Any) -> dict[str, int]:
        seen.update(kwargs)
        return {"entities": 4, "relationships": 2}

    monkeypatch.setattr("app.core.settings.get_settings", lambda: test_settings)
    monkeypatch.setattr(
        "app.db.session.init_db_session_factory", lambda settings: _FakeFactory(_FakeSession())
    )
    monkeypatch.setattr("app.services.graph_service.extract_and_store", _stub_extract)
    result = await tasks_module._extract_graph_async(owner, doc)
    assert result == {"ok": True, "entities": 4, "relationships": 2}
    assert seen["owner_id"] == owner and seen["document_id"] == doc


@pytest.mark.asyncio
async def test_extract_graph_task_not_found_skips(
    monkeypatch: pytest.MonkeyPatch, test_settings: Settings
) -> None:
    """Deleted/missing document gracefully skips without raising."""
    owner, doc = uuid.uuid4(), uuid.uuid4()

    async def _stub_not_found(session: Any, **kwargs: Any) -> dict[str, int]:
        raise NotFoundError(message="Document not found")

    monkeypatch.setattr("app.core.settings.get_settings", lambda: test_settings)
    monkeypatch.setattr(
        "app.db.session.init_db_session_factory", lambda settings: _FakeFactory(_FakeSession())
    )
    monkeypatch.setattr("app.services.graph_service.extract_and_store", _stub_not_found)
    result = await tasks_module._extract_graph_async(owner, doc)
    assert result == {"ok": True, "skipped": True, "reason": "document_not_found"}


@pytest.mark.asyncio
async def test_extract_graph_task_failure_reraises(
    monkeypatch: pytest.MonkeyPatch, test_settings: Settings
) -> None:
    """Unexpected service failures propagate loudly after logging (retry-safe)."""
    owner, doc = uuid.uuid4(), uuid.uuid4()

    async def _stub_fail(session: Any, **kwargs: Any) -> dict[str, int]:
        raise RuntimeError("database exploded")

    monkeypatch.setattr("app.core.settings.get_settings", lambda: test_settings)
    monkeypatch.setattr(
        "app.db.session.init_db_session_factory", lambda settings: _FakeFactory(_FakeSession())
    )
    monkeypatch.setattr("app.services.graph_service.extract_and_store", _stub_fail)
    with pytest.raises(RuntimeError, match="database exploded"):
        await tasks_module._extract_graph_async(owner, doc)


def test_extract_graph_entrypoint_parses_ids(monkeypatch: pytest.MonkeyPatch) -> None:
    """Sync entrypoint parses UUID strings and runs the coroutine."""
    owner, doc = uuid.uuid4(), uuid.uuid4()
    seen: dict[str, Any] = {}

    async def _stub_async(owner_id: uuid.UUID, document_id: uuid.UUID) -> dict[str, object]:
        seen["owner_id"] = owner_id
        seen["document_id"] = document_id
        return {"ok": True}

    monkeypatch.setattr(tasks_module, "_extract_graph_async", _stub_async)
    result = tasks_module.extract_graph(str(owner), str(doc))
    assert result == {"ok": True}
    assert seen["owner_id"] == owner and seen["document_id"] == doc


@pytest.mark.asyncio
async def test_auto_extract_enqueues_detached_job(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Auto-extract schedules the extract_graph worker task with the right args."""
    owner, doc = uuid.uuid4(), uuid.uuid4()
    seen: dict[str, Any] = {}

    def _stub_enqueue(task_name: str, args: list[str]) -> Any:
        seen["task_name"] = task_name
        seen["args"] = args
        return object()

    monkeypatch.setattr("app.workers.celery_app.enqueue_task_detached", _stub_enqueue)

    # Make asyncio.sleep effectively zero so the test runs instantly.
    async def _noop_sleep(_: float) -> None:
        return None

    monkeypatch.setattr("asyncio.sleep", _noop_sleep)
    await tasks_module._maybe_auto_extract_graph(doc, owner)
    assert seen["task_name"] == "app.workers.tasks.extract_graph"
    assert seen["args"] == [str(owner), str(doc)]


@pytest.mark.asyncio
async def test_auto_extract_swallows_failures(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Auto-extract logs but never raises on enqueue failure."""

    def _explode(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("broker is down")

    async def _noop_sleep(_: float) -> None:
        return None

    monkeypatch.setattr("app.workers.celery_app.enqueue_task_detached", _explode)
    monkeypatch.setattr("asyncio.sleep", _noop_sleep)
    # Must not raise.
    await tasks_module._maybe_auto_extract_graph(uuid.uuid4(), uuid.uuid4())
