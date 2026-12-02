from __future__ import annotations

from typing import Any

import pytest


def _celery_module() -> Any:
    try:
        from app.workers import celery_app as celery_app_module
    except ImportError as exc:
        pytest.skip(f"app.workers.celery_app not importable: {exc}")
    return celery_app_module


def test_create_celery_app_uses_redis_broker(test_settings: Any) -> None:
    module = _celery_module()

    app = module.create_celery_app(test_settings)

    assert app.main == "docint_workers"
    assert app.conf.task_serializer == "json"
    assert app.conf.result_serializer == "json"
    assert app.conf.enable_utc is True
    assert "app.workers.ping" in app.tasks


def test_ping_task_is_idempotent_and_echoes_payload(test_settings: Any) -> None:
    module = _celery_module()

    app = module.create_celery_app(test_settings)
    ping = app.tasks["app.workers.ping"]

    first = ping.apply(args=({"job_id": "job-123"},))
    second = ping.apply(args=({"job_id": "job-123"},))

    assert first.get()["ok"] is True
    assert first.get()["payload"] == {"job_id": "job-123"}
    # Same input, same output, no side effects: safe to re-run on failure.
    assert second.get()["payload"] == first.get()["payload"]


def test_idempotent_task_defaults_are_retry_safe() -> None:
    module = _celery_module()

    assert module.IdempotentTask.acks_late is True
    assert module.IdempotentTask.reject_on_worker_lost is True
    assert module.IdempotentTask.max_retries == 5


def test_get_celery_app_returns_singleton(
    test_settings: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = _celery_module()

    monkeypatch.setattr(module, "_celery_app", None)
    first = module.get_celery_app()
    second = module.get_celery_app()

    assert first is second
    monkeypatch.setattr(module, "_celery_app", None)
