from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, TypedDict, cast

from fastapi import FastAPI

from . import __version__ as APP_VERSION
from .core.exceptions import install_exception_handlers
from .core.logging import configure_logging, get_logger
from .core.middleware import install_middleware, request_id_context_var
from .core.settings import Environment, Settings, get_settings

logger = get_logger("app.main")


HealthStatus = Literal["ok", "error"]
OverallStatus = Literal["healthy", "degraded", "unhealthy"]


class DependencyHealth(TypedDict):
    status: HealthStatus
    latency_ms: float
    message: str


class DependenciesHealth(TypedDict):
    postgres: DependencyHealth
    redis: DependencyHealth
    qdrant: DependencyHealth
    s3: DependencyHealth


class HealthResponse(TypedDict):
    status: OverallStatus
    timestamp: str
    uptime_seconds: float
    version: str
    dependencies: DependenciesHealth


CRITICAL_DEPS: frozenset[str] = frozenset({"postgres", "redis"})


def _dep_ok(msg: str = "reachable") -> DependencyHealth:
    return {"status": "ok", "latency_ms": 0.0, "message": msg}


def _dep_err(msg: str) -> DependencyHealth:
    return {"status": "error", "latency_ms": 0.0, "message": msg}


async def _measure_dep(fn: Callable[[], Awaitable[DependencyHealth]]) -> DependencyHealth:
    start = time.perf_counter()
    try:
        result = await fn()
    except Exception as exc:
        logger.warning("Dependency health check raised", extra={"exc": str(exc)})
        result = _dep_err(f"check raised: {type(exc).__name__}")
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    result["latency_ms"] = round(elapsed_ms, 3)
    return result


async def _check_postgres(settings: Settings) -> DependencyHealth:
    if settings.app.standalone:
        from .db.session import check_postgres_connection

        ok, message = await check_postgres_connection(settings)
        return _dep_ok(message) if ok else _dep_err(message)
    try:
        from sqlalchemy import text
        from sqlalchemy.ext.asyncio import create_async_engine
    except Exception as exc:
        logger.warning("Postgres driver unavailable for health check", extra={"exc": str(exc)})
        return _dep_err("driver not available")
    url = str(settings.postgres.dsn)
    engine = create_async_engine(
        url,
        pool_size=1,
        max_overflow=0,
        pool_pre_ping=False,
        connect_args={"server_settings": {"jit": "off"}, "timeout": 2},
    )
    try:
        async with engine.connect() as conn:
            await conn.execute(text("SELECT 1"))
        return _dep_ok("postgresql connection ok")
    except Exception as exc:
        logger.warning("Postgres health check failed", extra={"exc": str(exc)})
        return _dep_err("connect failed")
    finally:
        try:
            await engine.dispose()
        except Exception as exc:  # pragma: no cover - defensive
            logger.debug("Failed to dispose health-check engine", extra={"exc": str(exc)})


async def _check_redis(settings: Settings) -> DependencyHealth:
    if settings.app.standalone:
        return _dep_ok("standalone mode: in-process jobs, Redis not required")
    try:
        import redis.asyncio as aioredis
    except Exception as exc:
        logger.warning("Redis driver unavailable for health check", extra={"exc": str(exc)})
        return _dep_err("driver not available")
    url = str(settings.redis.dsn)
    client: aioredis.Redis | None = None
    try:
        client = aioredis.Redis.from_url(url, socket_connect_timeout=2, socket_timeout=2)
        pong = await client.ping()
        if pong is True:
            return _dep_ok("redis connection ok")
        logger.warning("Redis health check unexpected ping value", extra={"pong": repr(pong)})
        return _dep_err("ping returned unexpected value")
    except Exception as exc:
        logger.warning("Redis health check failed", extra={"exc": str(exc)})
        return _dep_err("connect failed")
    finally:
        if client is not None:
            try:
                await client.close()
            except Exception as exc:  # pragma: no cover - defensive
                logger.debug("Failed to close health-check redis client", extra={"exc": str(exc)})


async def _check_qdrant(settings: Settings) -> DependencyHealth:
    if settings.app.standalone:
        from .db.session import check_qdrant_connection

        ok, message = await check_qdrant_connection(settings)
        return _dep_ok(message) if ok else _dep_err(message)
    try:
        from qdrant_client import QdrantClient
    except Exception as exc:
        logger.warning("Qdrant driver unavailable for health check", extra={"exc": str(exc)})
        return _dep_err("driver not available")
    scheme = "https" if settings.qdrant.https else "http"
    url = f"{scheme}://{settings.qdrant.host}:{settings.qdrant.port}"
    api_key = settings.qdrant.api_key.get_secret_value() if settings.qdrant.api_key else None
    client: Any = None
    try:
        client = QdrantClient(url=url, api_key=api_key, prefer_grpc=False, timeout=2)
        collections = await asyncio.to_thread(client.get_collections)
        _ = collections.collections
        return _dep_ok("qdrant connection ok")
    except Exception as exc:
        logger.warning("Qdrant health check failed", extra={"exc": str(exc)})
        return _dep_err("connect failed")
    finally:
        if client is not None:
            try:
                await asyncio.to_thread(client.close)
            except Exception as exc:  # pragma: no cover - defensive
                logger.debug("Qdrant health-check close failed", extra={"exc": str(exc)})


async def _check_s3(settings: Settings) -> DependencyHealth:
    if settings.app.standalone:
        from .db.session import check_s3_connection

        ok, message = await check_s3_connection(settings)
        return _dep_ok(message) if ok else _dep_err(message)
    try:
        import boto3
    except Exception as exc:
        logger.warning("S3 driver unavailable for health check", extra={"exc": str(exc)})
        return _dep_err("driver not available")
    bucket = settings.s3.bucket_name
    region = settings.s3.region
    scheme = "https" if settings.s3.secure else "http"
    endpoint = f"{scheme}://{settings.s3.endpoint}"
    ak = settings.s3.access_key.get_secret_value()
    sk = settings.s3.secret_key.get_secret_value()
    boto_kwargs: dict[str, Any] = {"service_name": "s3"}
    if endpoint:
        boto_kwargs["endpoint_url"] = endpoint
    if region:
        boto_kwargs["region_name"] = region
    if ak:
        boto_kwargs["aws_access_key_id"] = ak
    if sk:
        boto_kwargs["aws_secret_access_key"] = sk

    def _blocking_s3_check() -> DependencyHealth:
        from botocore.config import Config as BotoConfig

        s3 = boto3.client(**boto_kwargs, config=BotoConfig(signature_version="s3v4"))
        try:
            s3.head_bucket(Bucket=bucket)
        finally:
            try:
                s3.close()
            except Exception as close_exc:  # pragma: no cover - defensive
                logger.debug("S3 health-check close failed", extra={"exc": str(close_exc)})
        return _dep_ok("s3 connection ok")

    try:
        return await asyncio.to_thread(_blocking_s3_check)
    except Exception as exc:
        logger.warning("S3 health check failed", extra={"exc": str(exc)})
        return _dep_err("connect failed")


async def run_dependency_checks(settings: Settings) -> DependenciesHealth:
    results = await asyncio.gather(
        _measure_dep(lambda: _check_postgres(settings)),
        _measure_dep(lambda: _check_redis(settings)),
        _measure_dep(lambda: _check_qdrant(settings)),
        _measure_dep(lambda: _check_s3(settings)),
        return_exceptions=False,
    )
    return {
        "postgres": results[0],
        "redis": results[1],
        "qdrant": results[2],
        "s3": results[3],
    }


def _failed_deps(deps: DependenciesHealth) -> list[tuple[str, DependencyHealth]]:
    """Return ``(name, health)`` pairs for dependencies not reporting ``ok``."""
    checks: list[tuple[str, DependencyHealth]] = [
        ("postgres", deps["postgres"]),
        ("redis", deps["redis"]),
        ("qdrant", deps["qdrant"]),
        ("s3", deps["s3"]),
    ]
    return [(name, info) for name, info in checks if info["status"] != "ok"]


def _compute_overall_status(deps: DependenciesHealth) -> OverallStatus:
    errors = [name for name, _ in _failed_deps(deps)]
    if not errors:
        return "healthy"
    if any(name in CRITICAL_DEPS for name in errors):
        return "unhealthy"
    return "degraded"


_STATE_ATTR = "_docassistant_app_state"


class _AppRuntime:
    __slots__ = ("settings", "app_start_time")

    def __init__(self, settings: Settings) -> None:
        self.settings: Settings = settings
        self.app_start_time: float = 0.0


def _runtime(app: FastAPI) -> _AppRuntime:
    return cast(_AppRuntime, getattr(app.state, _STATE_ATTR))


async def _run_startup_checks(runtime: _AppRuntime, settings: Settings) -> None:
    from .db.session import init_db_session_factory, standalone_data_dir

    runtime.app_start_time = time.perf_counter()
    logger.warning(
        "Application startup",
        extra={
            "app_name": settings.app.app_name,
            "version": APP_VERSION,
            "environment": settings.app.env.value,
            "api_prefix": settings.app.api_v1_prefix,
            "debug": settings.app.debug,
            "hostname": settings.app.host,
            "port": settings.app.port,
        },
    )
    try:
        from .db.session import init_db_session_factory

        init_db_session_factory(settings)
    except Exception as exc:
        logger.exception(
            "STARTUP: database session factory init failed; DB routes will 503",
            extra={"exc": str(exc)},
        )
    if settings.app.standalone:
        # Use SQLAlchemy ``create_all`` from the SQLAlchemy ORM metadata so
        # the in-app path can drive schema initialization from inside its
        # own running event loop. The Alembic migration chain is still the
        # canonical schema definition for non-standalone deployments
        # (Postgres) — running it here requires a separate event loop and
        # nests badly with the app's loop, so we keep it for the
        # ``alembic upgrade head`` workflow only.
        try:
            from sqlalchemy.ext.asyncio import create_async_engine

            import app.models.activity  # noqa: F401 - import for side effects
            import app.models.chunk  # noqa: F401 - import for side effects
            import app.models.document  # noqa: F401 - import for side effects
            import app.models.graph  # noqa: F401 - import for side effects
            import app.models.password_reset  # noqa: F401 - import for side effects
            import app.models.refresh_token  # noqa: F401 - import for side effects
            import app.models.user  # noqa: F401 - import for side effects

            from .db.session import ensure_standalone_schema, standalone_sqlite_dsn
            from .models.base import Base

            standalone_data_dir(settings)
            engine = create_async_engine(standalone_sqlite_dsn(settings))
            async with engine.begin() as conn:
                await conn.run_sync(Base.metadata.create_all)
            # create_all never alters tables from older app versions, so
            # reconcile columns/tables added by migrations (e.g. 0007).
            upgraded = await ensure_standalone_schema(engine)
            await engine.dispose()
            logger.info(
                "STARTUP: standalone schema ready (SQLAlchemy create_all)",
                extra={"schema_upgraded": upgraded},
            )
        except Exception as exc:
            logger.exception(
                "STARTUP: standalone schema init failed",
                extra={"exc": str(exc)},
            )
    await _requeue_stuck_uploads(settings)
    try:
        deps = await run_dependency_checks(settings)
    except Exception as exc:
        logger.exception(
            "STARTUP: dependency check runner threw exception; continuing startup anyway",
            extra={"exc": str(exc)},
        )
        return
    failed: list[tuple[str, DependencyHealth]] = _failed_deps(deps)
    if failed:
        for name, info in failed:
            logger.warning(
                "STARTUP: dependency check FAILED",
                extra={
                    "dependency": name,
                    "detail": info["message"],
                    "latency_ms": info["latency_ms"],
                    "critical": name in CRITICAL_DEPS,
                },
            )
        logger.warning(
            "STARTUP: application is UP but some dependencies failed. "
            "Review previous WARNING log lines for specifics.",
            extra={
                "failed_dependencies": [n for n, _ in failed],
                "overall": _compute_overall_status(deps),
            },
        )
    else:
        logger.info("STARTUP: all dependency checks passed")


async def _requeue_stuck_uploads(settings: Settings) -> None:
    """Re-enqueue documents stranded by a previous shutdown or crash.

    Runs once at startup, so it can only observe rows left behind by an
    older process — never a just-uploaded row from this process (uploads
    enqueue their own job immediately). Both ``uploaded`` (never started)
    and ``processing`` (worker died mid-pipeline: crash, SIGKILL, deploy
    restart) rows are requeued. Processing is idempotent, so even a
    duplicate enqueue is harmless. Failures are logged, never fatal.
    """
    try:
        from sqlalchemy import select

        from .db.session import AsyncSessionLocal, init_db_session_factory
        from .models.document import Document
        from .workers.celery_app import enqueue_task_detached

        init_db_session_factory(settings)
        if AsyncSessionLocal is None:
            logger.warning("STARTUP: no session factory; skipping stuck-upload scan")
            return
        async with AsyncSessionLocal() as session:
            rows = await session.execute(
                select(Document.id).where(Document.status.in_(["uploaded", "processing"]))
            )
            stuck = [str(row[0]) for row in rows.all()]
        enqueued = 0
        for document_id in stuck:
            try:
                enqueue_task_detached("app.workers.tasks.process_document", [document_id])
                enqueued += 1
            except Exception as exc:
                logger.warning(
                    "STARTUP: stuck-upload requeue failed",
                    extra={"document_id": document_id, "exc": str(exc)},
                )
        if stuck:
            logger.warning(
                "STARTUP: requeued documents stranded in 'uploaded'/'processing'",
                extra={"found": len(stuck), "enqueued": enqueued},
            )
        else:
            logger.info("STARTUP: no stranded uploads found")
    except Exception as exc:
        logger.exception(
            "STARTUP: stuck-upload reconciliation failed; continuing startup anyway",
            extra={"exc": str(exc)},
        )


async def _run_shutdown_cleanup(app: FastAPI) -> None:
    logger.info("Application shutdown event received")
    closed: list[str] = []
    try:
        from sqlalchemy.ext.asyncio import AsyncEngine
    except Exception as exc:
        logger.debug("SQLAlchemy AsyncEngine unavailable at shutdown", extra={"exc": str(exc)})
        AsyncEngine = None  # type: ignore[assignment,misc]
    # Engines/pools live in db.session module globals (not app.state), so
    # dispose those directly; app.state lookups are kept for backwards compat.
    try:
        from .db.session import _engine as _module_engine
        from .db.session import _qdrant_client as _module_qdrant
        from .db.session import _redis_pool as _module_redis_pool
        from .db.session import _s3_client as _module_s3
    except Exception as exc:
        logger.debug("Shutdown import failed", extra={"exc": str(exc)})
        _module_engine = None
        _module_redis_pool = None
        _module_qdrant = None
        _module_s3 = None
    candidates: list[Any] = [
        getattr(app.state, "_db_engine", None),
        _module_engine,
    ]
    for maybe_engine in candidates:
        if (
            maybe_engine is not None
            and AsyncEngine is not None
            and isinstance(maybe_engine, AsyncEngine)
        ):
            try:
                await maybe_engine.dispose()
                closed.append("postgres_engine")
                break
            except Exception as exc:
                logger.warning("Failed to dispose postgres engine", extra={"exc": str(exc)})
    maybe_redis: Any = getattr(app.state, "_redis_client", None)
    if maybe_redis is None:
        maybe_redis = _module_redis_pool
    if maybe_redis is not None:
        try:
            close_fn: Any = getattr(maybe_redis, "close", None)
            if callable(close_fn):
                result: Any = close_fn()
                if hasattr(result, "__await__"):
                    await result
            disconnect_fn: Any = getattr(maybe_redis, "disconnect", None)
            if callable(disconnect_fn):
                disc: Any = disconnect_fn()
                if hasattr(disc, "__await__"):
                    await disc
            closed.append("redis_client")
        except Exception as exc:
            logger.warning("Failed to close redis client", extra={"exc": str(exc)})
    # Best-effort close of cached Qdrant/S3 singletons (sync close in thread).
    for name, client in (("qdrant", _module_qdrant), ("s3", _module_s3)):
        if client is None:
            continue
        try:
            close_fn = getattr(client, "close", None)
            if callable(close_fn):
                await asyncio.to_thread(close_fn)
            closed.append(str(name))
        except Exception as exc:
            logger.debug(f"Failed to close {name} client", extra={"exc": str(exc)})
    logger.info("Application shutdown complete", extra={"closed_resources": closed})


def _build_lifespan(
    runtime: _AppRuntime, settings: Settings
) -> Callable[[FastAPI], AbstractAsyncContextManager[None, bool | None]]:
    @asynccontextmanager
    async def _lifespan(_app: FastAPI) -> AsyncIterator[None]:
        await _run_startup_checks(runtime, settings)
        try:
            yield
        finally:
            await _run_shutdown_cleanup(_app)

    return _lifespan


def _install_health_endpoint(app: FastAPI) -> None:
    from fastapi.responses import JSONResponse

    @app.get("/health", tags=["System"], summary="Service health and dependency status")
    async def health() -> JSONResponse:
        runtime = _runtime(app)
        settings: Settings = runtime.settings
        now_perf = time.perf_counter()
        uptime = max(0.0, now_perf - runtime.app_start_time) if runtime.app_start_time else 0.0
        try:
            deps = await run_dependency_checks(settings)
        except Exception as exc:
            logger.exception("Health endpoint: dependency checks threw", extra={"exc": str(exc)})
            err = _dep_err("checks failed")
            deps = DependenciesHealth(postgres=err, redis=err, qdrant=err, s3=err)
        overall = _compute_overall_status(deps)
        # Readiness contract: 200 while serving traffic (healthy + degraded
        # both mean "up": only non-critical deps are down and requests still
        # succeed). 503 ONLY when critical deps (postgres/redis) are down
        # and the process genuinely cannot serve — load balancers must not
        # evict a working instance over a slow vector store. The body status
        # field always carries the full healthy/degraded/unhealthy detail.
        status_code = 200 if overall in ("healthy", "degraded") else 503
        return JSONResponse(
            status_code=status_code,
            content=HealthResponse(
                status=overall,
                timestamp=datetime.now(UTC).isoformat(),
                uptime_seconds=round(uptime, 3),
                version=APP_VERSION,
                dependencies=deps,
            ),
        )

    @app.get("/ready", tags=["System"], summary="Readiness probe")
    async def ready() -> JSONResponse:
        """Return 200 when critical dependencies are ready, 503 otherwise."""
        runtime = _runtime(app)
        settings: Settings = runtime.settings
        try:
            pg, rd = await asyncio.gather(
                _measure_dep(lambda: _check_postgres(settings)),
                _measure_dep(lambda: _check_redis(settings)),
                return_exceptions=False,
            )
        except Exception as exc:
            logger.exception("Ready endpoint: check threw", extra={"exc": str(exc)})
            return JSONResponse(status_code=503, content={"status": "not_ready"})
        is_ready = pg["status"] == "ok" and rd["status"] == "ok"
        return JSONResponse(
            status_code=200 if is_ready else 503,
            content={
                "status": "ready" if is_ready else "not_ready",
                "timestamp": datetime.now(UTC).isoformat(),
                "checks": {"postgres": pg, "redis": rd},
            },
        )


def _install_metrics_endpoint(app: FastAPI, settings: Settings) -> None:
    # Intentional exposure strategy: single-node local/standalone keeps
    # /metrics public for zero-config Prometheus scraping; staging/prod
    # require an admin bearer token (plus reverse-proxy IP allowlisting —
    # see docs). Emitted series carry no PII (paths normalized to {id}).
    from fastapi import Depends
    from fastapi.responses import Response as FastAPIResponse

    from .core.dependencies import require_admin
    from .core.metrics import exposition

    must_auth = (
        settings.metrics.require_auth_in_prod
        and settings.app.env in {Environment.STAGING, Environment.PROD}
        and not settings.app.standalone
    )

    @app.get(
        "/metrics",
        tags=["System"],
        summary="Prometheus metrics exposition",
        include_in_schema=False,
        dependencies=[Depends(require_admin)] if must_auth else [],
    )
    async def metrics() -> FastAPIResponse:
        """Expose Prometheus metrics (auth-gated outside local/standalone)."""
        payload, content_type = exposition()
        return FastAPIResponse(content=payload, media_type=content_type)


def create_app(settings: Settings | None = None) -> FastAPI:
    resolved: Settings = settings or get_settings()

    app_logger = configure_logging(
        level=resolved.app.log_level.value,
        request_id_getter=lambda: request_id_context_var.get(),
    )
    app_logger.info(
        "Bootstrapping FastAPI application via factory",
        extra={"environment": resolved.app.env.value, "log_level": resolved.app.log_level.value},
    )

    docs_url: str | None
    redoc_url: str | None
    if resolved.app.env in {Environment.LOCAL, Environment.DEV}:
        docs_url = "/docs"
        redoc_url = "/redoc"
    else:
        docs_url = None
        redoc_url = None

    openapi_url: str | None = f"{resolved.app.api_v1_prefix}/openapi.json" if docs_url else None

    runtime = _AppRuntime(resolved)
    app = FastAPI(
        title=resolved.app.app_name,
        version=APP_VERSION,
        debug=resolved.app.debug,
        docs_url=docs_url,
        redoc_url=redoc_url,
        openapi_url=openapi_url,
        lifespan=_build_lifespan(runtime, resolved),
    )
    setattr(app.state, _STATE_ATTR, runtime)

    install_exception_handlers(app)
    install_middleware(app, resolved)
    from .core.rate_limit import install_rate_limiting

    install_rate_limiting(app, resolved)

    from .api.v1.router import api_v1_router as _v1_router

    app.include_router(_v1_router, prefix=resolved.app.api_v1_prefix)

    _install_health_endpoint(app)
    _install_metrics_endpoint(app, resolved)

    if resolved.app.standalone:
        _install_frontend_static(app, resolved)

    return app


def _frontend_dist_dir() -> Path | None:
    """Locate the built frontend (``frontend/dist``) next to the backend package."""
    candidate = Path(__file__).resolve().parent.parent.parent / "frontend" / "dist"
    if candidate.is_dir() and (candidate / "index.html").is_file():
        return candidate
    return None


def _install_frontend_static(app: FastAPI, settings: Settings) -> None:
    """Serve the built UI from the API process (standalone single-URL mode).

    Mounted last so API routes, ``/health``, ``/metrics`` and docs keep
    precedence. ``StaticFiles(html=True)`` only resolves directory paths to
    ``index.html`` — it 404s on client-side routes such as ``/graph`` — so
    explicit SPA routes are registered first: real files inside
    ``frontend/dist`` are served directly while extension-less unknown paths
    fall back to ``index.html`` for React Router. API and system paths never
    fall back; they keep the JSON 404 envelope.
    """
    from fastapi import HTTPException
    from fastapi.responses import FileResponse
    from fastapi.staticfiles import StaticFiles

    dist = _frontend_dist_dir()
    if dist is None:
        logger.warning(
            "STANDALONE: frontend/dist not found; serving API only. "
            "Build it with the launcher or 'npm run build' in frontend/."
        )
        return
    index = dist / "index.html"
    dist_resolved = dist.resolve()
    api_prefix = settings.app.api_v1_prefix.rstrip("/") or "/api/v1"
    api_first_segment = api_prefix.strip("/").split("/", 1)[0]
    system_first_segments = frozenset(
        {"health", "metrics", "docs", "redoc", api_first_segment, "api"}
    )

    def _resolve_asset(full_path: str) -> Path | None:
        """Return the on-disk file for ``full_path`` when it stays inside dist."""
        try:
            resolved = (dist / full_path).resolve()
        except OSError:
            return None
        if resolved == dist_resolved or dist_resolved not in resolved.parents:
            return None
        return resolved if resolved.is_file() else None

    @app.get("/", include_in_schema=False)
    async def _spa_root() -> FileResponse:
        """Serve the SPA entry point at the site root."""
        return FileResponse(str(index))

    @app.get("/{full_path:path}", include_in_schema=False)
    async def _spa_fallback(full_path: str) -> FileResponse:
        """Serve static assets directly; fall back to ``index.html`` for SPA routes.

        Raises:
            HTTPException: 404 for API/system paths and for missing assets
                (preserves the JSON error envelope for those callers).
        """
        first_segment = full_path.split("/", 1)[0]
        if first_segment in system_first_segments or full_path == "openapi.json":
            raise HTTPException(status_code=404, detail="Not Found")
        if full_path == "favicon.ico":
            icon = _resolve_asset("vite.svg")
            if icon is not None:
                return FileResponse(str(icon))
            raise HTTPException(status_code=404, detail="Not Found")
        last_segment = full_path.rsplit("/", 1)[-1]
        if "." in last_segment:
            asset = _resolve_asset(full_path)
            if asset is not None:
                return FileResponse(str(asset))
            raise HTTPException(status_code=404, detail="Not Found")
        return FileResponse(str(index))

    app.mount("/", StaticFiles(directory=str(dist), html=True), name="frontend")
    logger.info("STANDALONE: serving UI from frontend/dist")


__all__ = [
    "create_app",
    "HealthResponse",
    "DependenciesHealth",
    "DependencyHealth",
    "run_dependency_checks",
]
