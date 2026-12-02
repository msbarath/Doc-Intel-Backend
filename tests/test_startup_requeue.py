"""Tests for startup reconciliation of uploads stranded in 'uploaded'."""

from __future__ import annotations

import uuid
from typing import Any

import pytest


class _Rows:
    def __init__(self, ids: list[uuid.UUID]) -> None:
        self._ids = ids

    def all(self) -> list[tuple[uuid.UUID]]:
        """Return one single-column row per stranded document."""
        return [(doc_id,) for doc_id in self._ids]


class _Session:
    def __init__(self, ids: list[uuid.UUID]) -> None:
        self._ids = ids

    async def __aenter__(self) -> _Session:
        return self

    async def __aexit__(self, *args: Any) -> None:
        return None

    async def execute(self, _query: Any) -> _Rows:
        """Return preset stranded document ids."""
        return _Rows(self._ids)


def _patch(
    monkeypatch: pytest.MonkeyPatch, ids: list[uuid.UUID], calls: list[tuple[str, list[str]]]
) -> None:
    from app.db import session as session_module

    monkeypatch.setattr(session_module, "AsyncSessionLocal", lambda: _Session(ids))
    monkeypatch.setattr(session_module, "init_db_session_factory", lambda _settings: None)
    monkeypatch.setattr(
        "app.workers.celery_app.enqueue_task_detached",
        lambda name, args: calls.append((name, list(args))),
    )


@pytest.mark.asyncio
async def test_requeue_enqueues_stranded_uploads(monkeypatch: pytest.MonkeyPatch) -> None:
    """Documents left 'uploaded' by a dead process are re-enqueued by id."""
    import app.main as main_module

    doc_id = uuid.uuid4()
    calls: list[tuple[str, list[str]]] = []
    _patch(monkeypatch, [doc_id], calls)
    await main_module._requeue_stuck_uploads(object())  # type: ignore[arg-type]
    assert calls == [("app.workers.tasks.process_document", [str(doc_id)])]


@pytest.mark.asyncio
async def test_requeue_quiet_when_nothing_stranded(monkeypatch: pytest.MonkeyPatch) -> None:
    """No stranded rows means no enqueue calls."""
    import app.main as main_module

    calls: list[tuple[str, list[str]]] = []
    _patch(monkeypatch, [], calls)
    await main_module._requeue_stuck_uploads(object())  # type: ignore[arg-type]
    assert calls == []


@pytest.mark.asyncio
async def test_requeue_never_fails_startup(monkeypatch: pytest.MonkeyPatch) -> None:
    """A broken session factory is logged, never fatal to startup."""
    import app.main as main_module
    from app.db import session as session_module

    def _boom(_settings: Any) -> None:
        raise RuntimeError("no database")

    monkeypatch.setattr(session_module, "init_db_session_factory", _boom)
    await main_module._requeue_stuck_uploads(object())  # type: ignore[arg-type]
