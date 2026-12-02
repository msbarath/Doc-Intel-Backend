"""Celery application factory for background workers.

The API layer never runs heavy work inline (OCR, embedding, diffing,
graph extraction). It enqueues jobs here and returns a job ID
immediately; workers execute them. Every task must be idempotent and
retry-safe: safe to re-run after failure without duplicating side
effects (use deterministic job IDs and upserts downstream).

Configuration comes exclusively from the validated :class:`Settings`
object — no hardcoded broker URLs. Importing this module has no side
effects and never touches the environment.
"""

from __future__ import annotations

import logging
import threading
import uuid
from dataclasses import dataclass, field
from typing import Any

from celery import Celery, Task

from app.core.exceptions import DependencyError
from app.core.settings import Settings, get_settings

logger = logging.getLogger(__name__)

_celery_app: Celery | None = None


class IdempotentTask(Task):  # type: ignore[misc]
    """Base task enforcing retry-safe defaults for all worker jobs.

    * ``acks_late=True`` — a worker crash re-queues the job instead of
      losing it.
    * ``reject_on_worker_lost=True`` — lost workers re-queue too.
    * ``autoretry_for`` — transient errors retry with exponential
      backoff instead of failing loudly on the first attempt.
    * ``max_retries=5`` — bounded so poison jobs land in the dead
      queue instead of retrying forever.
    """

    acks_late = True
    reject_on_worker_lost = True
    # Retry only transient infra errors. ValueError/NotFound-style input
    # errors are poison jobs: retrying 5x duplicates side effects.
    autoretry_for = (ConnectionError, TimeoutError)
    max_retries = 5
    retry_backoff = True
    retry_backoff_max = 600
    retry_jitter = True
    # Explicitly never auto-retry these: bad input must fail fast.
    dont_autoretry_for = (ValueError, TypeError, KeyError)


def create_celery_app(settings: Settings | None = None) -> Celery:
    """Build a Celery app bound to the Redis broker from settings.

    Args:
        settings: Validated application settings. When omitted, settings
            are loaded from the environment (and the process exits if
            they are invalid).

    Returns:
        Configured :class:`celery.Celery` instance with JSON
        serialization and UTC timezone. Registers the ``app.workers.ping``
        liveness probe task (a pure function of its input, idempotent by
        construction).
    """
    resolved: Settings = settings or get_settings()
    if resolved.app.standalone:
        # Zero-dependency mode: jobs run inline in the API process via eager
        # execution against the in-memory broker. Uploads still return a job
        # ID immediately from the client's perspective; processing completes
        # synchronously instead of on a worker fleet.
        app = Celery(
            "docint_workers",
            broker="memory://",
            backend="cache+memory://",
            task_cls=IdempotentTask,
        )
        app.conf.update(
            task_serializer="json",
            result_serializer="json",
            accept_content=["json"],
            timezone="UTC",
            enable_utc=True,
            task_always_eager=True,
            task_store_eager_result=True,
            task_eager_propagates=False,
        )
    else:
        broker_url = str(resolved.redis.dsn)

        app = Celery(
            "docint_workers",
            broker=broker_url,
            backend=broker_url,
            task_cls=IdempotentTask,
        )
        app.conf.update(
            task_serializer="json",
            result_serializer="json",
            accept_content=["json"],
            timezone="UTC",
            enable_utc=True,
            task_track_started=True,
            task_time_limit=300,
            task_soft_time_limit=240,
            worker_prefetch_multiplier=1,
            task_acks_late=True,
            task_reject_on_worker_lost=True,
        )

    @app.task(name="app.workers.ping", bind=True, max_retries=0, autoretry_for=())  # type: ignore[untyped-decorator]
    def ping(self: Task, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        """Liveness probe task: echoes its payload with no side effects."""
        task_id = getattr(self.request, "id", None)
        logger.info("ping task executed", extra={"task_id": task_id})
        return {"ok": True, "task_id": task_id, "payload": payload or {}}

    app.autodiscover_tasks(["app.workers"], force=True)
    return app


def get_celery_app() -> Celery:
    """Return a process-wide cached Celery app instance."""
    global _celery_app
    if _celery_app is None:
        _celery_app = create_celery_app()
    return _celery_app


def _apply_inline(task_obj: Any, args: list[str]) -> Any:
    """Run a task object to completion outside any running event loop.

    Task bodies drive their own ``asyncio.run`` loop, which raises when the
    caller already runs a loop (e.g. inline execution inside an API request).
    A helper thread provides the clean loop in that case.
    """
    import asyncio

    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return task_obj.apply(args=args)
    outcome: dict[str, Any] = {}

    def _runner() -> None:
        outcome["result"] = task_obj.apply(args=args)

    thread = threading.Thread(target=_runner, daemon=True)
    thread.start()
    thread.join()
    return outcome["result"]


@dataclass(frozen=True)
class DetachedJob:
    """Handle for a fire-and-forget background job.

    Attributes:
        id: Stable job identifier returned to HTTP callers for tracing.
        task_name: Fully-qualified task name that was scheduled.
    """

    id: str
    task_name: str = field(default="")


def _run_detached(task_name: str, args: list[str], job_id: str) -> None:
    """Execute a standalone task to completion, logging loudly on failure.

    Runs in a daemon thread: task bodies mark document status
    (processing/ready/failed) themselves, so callers only need the job id.
    Exceptions are logged with a traceback — never swallowed — after the
    task has persisted its own failure state.
    """
    try:
        from app.workers import tasks as tasks_module

        task_obj = getattr(tasks_module, task_name.rsplit(".", 1)[-1], None)
        if task_obj is None or not hasattr(task_obj, "apply"):
            raise DependencyError(message=f"Unknown task: {task_name}")
        _apply_inline(task_obj, args)
    except Exception:
        logger.exception(
            "Detached background task failed",
            extra={"job_id": job_id, "task_name": task_name},
        )


def enqueue_task_detached(task_name: str, args: list[str]) -> DetachedJob:
    """Schedule a worker task WITHOUT blocking the HTTP request.

    Standalone mode runs the task on a daemon thread and returns
    immediately; callers poll the existing document-status endpoints for
    progress. Server mode publishes to Redis (already non-blocking) and
    returns the broker job id. Every task stays idempotent and retry-safe.

    Raises:
        DependencyError: If the broker is unreachable (server mode) or the
            task name is unknown (standalone mode).
    """
    resolved = get_settings()
    if resolved.app.standalone:
        from app.workers import tasks as tasks_module

        task_obj = getattr(tasks_module, task_name.rsplit(".", 1)[-1], None)
        if task_obj is None or not hasattr(task_obj, "apply"):
            raise DependencyError(message=f"Unknown task: {task_name}")
        job_id = uuid.uuid4().hex
        thread = threading.Thread(
            target=_run_detached,
            args=(task_name, args, job_id),
            name=f"docint-{task_name.rsplit('.', 1)[-1]}-{job_id[:8]}",
            daemon=True,
        )
        thread.start()
        logger.info(
            "Detached background task scheduled",
            extra={"job_id": job_id, "task_name": task_name},
        )
        return DetachedJob(id=job_id, task_name=task_name)
    try:
        result = get_celery_app().send_task(task_name, args=args)
        return DetachedJob(id=str(result.id), task_name=task_name)
    except Exception as exc:
        raise DependencyError(message="Processing queue is unavailable") from exc


def enqueue_task(task_name: str, args: list[str]) -> Any:
    """Enqueue a worker task by name, running it inline in standalone mode.

    ``Celery.send_task`` only publishes to the broker (eager mode does not
    apply to it), so standalone mode executes the registered task object
    directly via :meth:`Task.apply`, which always runs in-process. Server
    mode publishes to Redis as usual. Both paths return a result with an
    ``id``.

    Raises:
        DependencyError: If the broker is unreachable (server mode) or the
            task name is unknown (standalone mode).
    """
    resolved = get_settings()
    if resolved.app.standalone:
        from app.workers import tasks as tasks_module

        task_obj = getattr(tasks_module, task_name.rsplit(".", 1)[-1], None)
        if task_obj is None or not hasattr(task_obj, "apply"):
            raise DependencyError(message=f"Unknown task: {task_name}")
        return _apply_inline(task_obj, args)
    try:
        return get_celery_app().send_task(task_name, args=args)
    except Exception as exc:
        raise DependencyError(message="Processing queue is unavailable") from exc


# Module-level instance for the Celery CLI (`celery -A app.workers.celery_app worker`).
# Created lazily at import: in containers without configured settings (e.g. the
# API image importing this module for type checks) the import still succeeds and
# `celery` stays None; the worker entrypoint always has env configured.
celery: Celery | None
try:
    celery = get_celery_app()
except SystemExit:
    celery = None
    logger.warning("Celery CLI instance unavailable: invalid settings at import time")


__all__ = [
    "DetachedJob",
    "IdempotentTask",
    "celery",
    "create_celery_app",
    "enqueue_task",
    "enqueue_task_detached",
    "get_celery_app",
]
