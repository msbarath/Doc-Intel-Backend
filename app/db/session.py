from __future__ import annotations

import asyncio
import logging
import random
from collections.abc import AsyncGenerator, Awaitable, Callable
from pathlib import Path
from typing import Any

import boto3
from botocore.client import BaseClient
from botocore.config import Config as BotoConfig
from botocore.exceptions import BotoCoreError, ClientError
from qdrant_client import QdrantClient
from qdrant_client.http.exceptions import UnexpectedResponse as QdrantUnexpectedResponse
from redis.asyncio import ConnectionPool as RedisConnectionPool
from redis.asyncio import Redis as AsyncRedis
from redis.exceptions import RedisError
from sqlalchemy import event, text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.pool import NullPool

from ..core.settings import PostgresConfig, QdrantConfig, RedisConfig, S3Config, Settings

logger = logging.getLogger(__name__)

AsyncSessionLocal: async_sessionmaker[AsyncSession] | None = None
_engine: AsyncEngine | None = None


def create_async_engine_from_settings(
    postgres: PostgresConfig,
    /,
) -> AsyncEngine:
    """Build an async SQLAlchemy engine using the provided Postgres config.

    Pool parameters (size bounds, timeout) are translated verbatim into
    SQLAlchemy's :class:`~sqlalchemy.pool.AsyncAdaptedQueuePool` keyword
    arguments and the connection URL is derived from the validated DSN.
    """

    return create_async_engine(
        str(postgres.dsn),
        pool_size=postgres.min_pool_size,
        max_overflow=max(0, postgres.max_pool_size - postgres.min_pool_size),
        pool_timeout=float(postgres.pool_timeout),
        pool_pre_ping=True,
        pool_recycle=1800,
        future=True,
        echo=False,
        connect_args={
            "server_settings": {
                "jit": "off",
            },
        },
    )


def standalone_data_dir(settings: Settings) -> Path:
    """Resolve (and create) the standalone data directory."""
    data_dir = Path(settings.app.data_dir).expanduser().resolve()
    data_dir.mkdir(parents=True, exist_ok=True)
    return data_dir


def standalone_sqlite_dsn(settings: Settings) -> str:
    """File DSN for the standalone SQLite database (no server needed)."""
    return f"sqlite+aiosqlite:///{standalone_data_dir(settings) / 'docintel.db'}"


# Production SQLite tuning, applied to every standalone connection.
# WAL lets readers proceed during writer commits (API + background threads
# share one file); busy_timeout turns instant "database is locked" failures
# into bounded waits; foreign_keys enforces relational integrity (off by
# default in SQLite); synchronous=NORMAL is WAL-safe and far faster than
# FULL. Zero configuration — same single file, no services.
_SQLITE_PRAGMAS: tuple[tuple[str, str], ...] = (
    ("journal_mode", "WAL"),
    ("busy_timeout", "10000"),
    ("synchronous", "NORMAL"),
    ("foreign_keys", "ON"),
)


def _apply_sqlite_pragmas(dbapi_connection: Any, _record: Any) -> None:
    """Set performance pragmas on each new SQLite connection (pool event)."""
    cursor = dbapi_connection.cursor()
    try:
        for key, value in _SQLITE_PRAGMAS:
            cursor.execute(f"PRAGMA {key}={value}")  # noqa: S608 - keys/values are module constants
    finally:
        cursor.close()


def create_standalone_engine(settings: Settings) -> AsyncEngine:
    """Build an async SQLite engine for zero-dependency standalone mode.

    Uses :class:`~sqlalchemy.pool.NullPool` so no connection is ever shared
    across asyncio tasks, plus ``check_same_thread=False`` (aiosqlite
    serializes access on its own worker thread). Every connection gets the
    production WAL/concurrency pragmas via a pool ``connect`` listener.
    """
    try:
        import aiosqlite  # noqa: F401
    except Exception as exc:
        raise RuntimeError(
            "Standalone mode needs the 'aiosqlite' package. "
            "Install it with: pip install -e '.[standalone]'"
        ) from exc
    engine = create_async_engine(
        standalone_sqlite_dsn(settings),
        poolclass=NullPool,
        future=True,
        echo=False,
        connect_args={"check_same_thread": False},
    )
    event.listen(engine.sync_engine, "connect", _apply_sqlite_pragmas)
    return engine


def _is_transient_lock_error(exc: BaseException) -> bool:
    """Detect retryable single-writer contention (SQLite locked/busy signals).

    Only lock/busy signals retry; constraint violations, connection losses,
    and programming errors raise immediately so poison jobs fail fast.
    """
    message = str(exc).lower()
    markers = (
        "database is locked",
        "database table is locked",
        "database schema is locked",
        "database is busy",
        "busy_snapshot",
        "database locked",
        "disk i/o error",
    )
    if any(marker in message for marker in markers):
        return True
    # sqlite3 error codes also surface wrapped inside SQLAlchemy: errcode 5
    # (SQLITE_BUSY) / 6 (SQLITE_LOCKED) on the driver exception.
    inner: BaseException | None = exc
    seen = 0
    while inner is not None and seen < 4:
        errcode = getattr(inner, "sqlite_errorcode", None)
        if errcode in (5, 6):
            return True
        inner = inner.__cause__ or inner.__context__
        seen += 1
    return False


async def run_with_db_retry[T](
    description: str,
    fn: Callable[[], Awaitable[T]],
    *,
    attempts: int = 6,
    base_delay_s: float = 0.05,
) -> T:
    """Run an async DB operation with bounded backoff on lock contention.

    SQLite is single-writer: API threads and background workers sharing one
    file can collide even with WAL + ``busy_timeout``. Transient lock
    errors retry with exponential backoff + jitter (total worst case well
    under a few seconds); every other error raises on first hit.

    Args:
        description: Human-readable label for warning logs.
        fn: Zero-arg async callable performing the DB work.
        attempts: Maximum tries (first try + retries).
        base_delay_s: Base backoff; attempt N sleeps ``base * 2**N + jitter``.

    Returns:
        Whatever ``fn`` returns.

    Raises:
        Exception: The last error when retries are exhausted or the error
            is not transient lock contention.
    """
    last_exc: BaseException | None = None
    for attempt in range(max(1, attempts)):
        try:
            return await fn()
        except Exception as exc:
            last_exc = exc
            if not _is_transient_lock_error(exc) or attempt == max(1, attempts) - 1:
                raise
            delay = base_delay_s * (2**attempt) + random.uniform(0, base_delay_s)  # noqa: S311 - backoff jitter, not cryptography
            logger.warning(
                "DB lock contention; retrying",
                extra={
                    "operation": description,
                    "attempt": attempt + 1,
                    "delay_s": round(delay, 3),
                },
            )
            await asyncio.sleep(delay)
    assert last_exc is not None  # pragma: no cover - loop always runs once
    raise last_exc


async def commit_with_retry(session: AsyncSession, *, operation: str = "commit") -> None:
    """Commit a session, retrying transient SQLite lock contention."""
    await run_with_db_retry(operation, session.commit)


def _reset_db_state() -> None:
    """Clear module-level engine/session singletons (tests only)."""
    global _engine, AsyncSessionLocal, _qdrant_client, _s3_client, _redis_pool
    if _engine is not None:
        try:
            try:
                loop = asyncio.get_running_loop()
            except RuntimeError:
                loop = None
            if loop is None:
                asyncio.run(_engine.dispose())
            else:
                logger.debug("Engine dispose deferred: event loop running during test reset")
        except Exception as exc:
            logger.debug("Engine dispose during test reset failed", extra={"exc": str(exc)})
    # Best-effort close of cached singletons; failures are debug-level only.
    for name, client in (
        ("redis_pool", _redis_pool),
        ("qdrant", _qdrant_client),
        ("s3", _s3_client),
    ):
        if client is None:
            continue
        try:
            close_fn = getattr(client, "close", None) or getattr(client, "disconnect", None)
            if callable(close_fn):
                try:
                    loop = asyncio.get_running_loop()
                except RuntimeError:
                    loop = None
                if loop is None:
                    result = close_fn()
                    if asyncio.iscoroutine(result):
                        asyncio.run(result)
                else:
                    logger.debug(f"{name} close deferred: event loop running")
        except Exception as exc:
            logger.debug(f"{name} close during test reset failed", extra={"exc": str(exc)})
    _engine = None
    AsyncSessionLocal = None
    _qdrant_client = None
    _s3_client = None
    _redis_pool = None


def init_db_session_factory(settings: Settings) -> async_sessionmaker[AsyncSession]:
    """Initialize the module-level SQLAlchemy engine and session factory.

    Safe to call more than once: the first call wins and subsequent calls
    simply return the already-configured session maker. In standalone mode
    an embedded SQLite engine is built instead of the Postgres one.
    """

    global _engine, AsyncSessionLocal
    if _engine is None:
        if settings.app.standalone:
            _engine = create_standalone_engine(settings)
        else:
            _engine = create_async_engine_from_settings(settings.postgres)
    if AsyncSessionLocal is None:
        AsyncSessionLocal = async_sessionmaker(
            bind=_engine,
            class_=AsyncSession,
            expire_on_commit=False,
            autoflush=False,
            autocommit=False,
        )
    return AsyncSessionLocal


def get_engine(settings: Settings) -> AsyncEngine:
    """Return the shared engine, initializing it from settings if needed."""
    init_db_session_factory(settings)
    assert _engine is not None
    return _engine


def _reconcile_sqlite_schema_sync(sync_conn: Any) -> list[str]:
    """Apply idempotent standalone-SQLite schema upgrades (migration 0007).

    ``Base.metadata.create_all`` creates missing *tables* but never adds
    columns to tables from an older app version, so upgrades that only ran
    ``create_all`` leave stale files behind (e.g. ``users`` without
    ``google_sub``). This closes that gap for SQLite only; PostgreSQL
    deployments use the Alembic chain (``alembic upgrade head``).

    Args:
        sync_conn: Sync SQLAlchemy connection (inside ``run_sync``).

    Returns:
        Names of schema objects that were created (empty when already current).
    """
    from typing import cast

    from sqlalchemy import Table, inspect

    from ..models.password_reset import PasswordResetToken

    applied: list[str] = []
    inspector = inspect(sync_conn)
    tables = set(inspector.get_table_names())
    if "users" in tables:
        columns = {col["name"] for col in inspector.get_columns("users")}
        if "google_sub" not in columns:
            sync_conn.execute(text("ALTER TABLE users ADD COLUMN google_sub VARCHAR(128)"))
            applied.append("users.google_sub")
        sync_conn.execute(
            text("CREATE UNIQUE INDEX IF NOT EXISTS ix_users_google_sub ON users (google_sub)")
        )
    if "password_reset_tokens" not in tables:
        cast(Table, PasswordResetToken.__table__).create(sync_conn, checkfirst=True)
        applied.append("password_reset_tokens")
    return applied


async def ensure_standalone_schema(engine: AsyncEngine) -> list[str]:
    """Reconcile an existing standalone SQLite file with current models.

    Safe to run on every startup: every statement is idempotent
    (``IF NOT EXISTS`` / ``checkfirst``), so fresh and current databases
    are untouched. Non-SQLite engines are skipped (Alembic owns them).

    Args:
        engine: Async SQLAlchemy engine (standalone SQLite).

    Returns:
        Names of schema objects that were created (empty when already current).
    """
    if engine.dialect.name != "sqlite":
        logger.debug(
            "schema reconcile skipped: non-sqlite engine",
            extra={"dialect": engine.dialect.name},
        )
        return []
    async with engine.begin() as conn:
        applied: list[str] = await conn.run_sync(_reconcile_sqlite_schema_sync)
    if applied:
        logger.warning("standalone schema upgraded", extra={"applied": applied})
    else:
        logger.debug("standalone schema already current")
    return applied


async def get_db() -> AsyncGenerator[AsyncSession, None]:
    """FastAPI dependency yielding a transaction-scoped :class:`AsyncSession`.

    * On successful iteration (handler returned without exception) the
      transaction is committed.
    * Any exception triggers a rollback.
    * The session is always released back to the pool in a ``finally``
      block.
    """

    if AsyncSessionLocal is None:
        raise RuntimeError(
            "Database session factory not initialized. "
            "Call init_db_session_factory(settings) first."
        )

    session: AsyncSession = AsyncSessionLocal()
    try:
        yield session
        # Retry lock contention here too: the per-request commit is where a
        # busy SQLite writer most often surfaces, and an unretried commit
        # turns into a 500 after a 10s stall.
        await run_with_db_retry("request commit", session.commit)
    except Exception:
        await session.rollback()
        raise
    finally:
        await session.close()


async def check_postgres_connection(settings: Settings) -> tuple[bool, str]:
    """Perform a lightweight Postgres liveness check.

    Executes ``SELECT 1`` against the configured engine and returns a
    ``(ok, message)`` tuple.  Exceptions are caught and logged; this
    helper never raises.
    """

    if _engine is None:
        try:
            init_db_session_factory(settings)
        except Exception as exc:  # pragma: no cover - defensive
            logger.error("Failed to initialize Postgres engine for health check", exc_info=exc)
            return False, f"engine init failed: {exc.__class__.__name__}: {exc}"

    assert _engine is not None
    try:
        async with _engine.connect() as conn:
            await conn.execute(text("SELECT 1"))
        return True, "PostgreSQL connection OK"
    except SQLAlchemyError as exc:
        logger.warning("PostgreSQL connection check failed", exc_info=exc)
        return False, f"{exc.__class__.__name__}: {exc}"
    except Exception as exc:  # pragma: no cover - defensive
        logger.error("Unexpected error during PostgreSQL health check", exc_info=exc)
        return False, f"{exc.__class__.__name__}: {exc}"


_redis_pool: RedisConnectionPool | None = None


def get_redis_client(settings: Settings) -> AsyncRedis:
    """Return a shared :class:`redis.asyncio.Redis` client.

    The underlying connection pool is created once and reused.
    ``decode_responses`` is disabled so callers can consistently handle
    binary-safe values such as pickled objects.
    """

    global _redis_pool
    redis_cfg: RedisConfig = settings.redis
    if _redis_pool is None:
        _redis_pool = RedisConnectionPool.from_url(
            str(redis_cfg.dsn),
            max_connections=redis_cfg.pool_size,
            decode_responses=False,
            socket_connect_timeout=5.0,
            socket_timeout=5.0,
        )
    return AsyncRedis(connection_pool=_redis_pool)


async def check_redis_connection(settings: Settings) -> tuple[bool, str]:
    """Ping Redis and return ``(ok, message)`` without raising."""

    if settings.app.standalone:
        return True, "Standalone mode: in-process jobs, Redis not required"
    try:
        client = get_redis_client(settings)
        result = await client.ping()
        if result is True:
            return True, "Redis connection OK"
        return False, f"Redis ping returned unexpected value: {result!r}"
    except RedisError as exc:
        logger.warning("Redis connection check failed", exc_info=exc)
        return False, f"{exc.__class__.__name__}: {exc}"
    except Exception as exc:  # pragma: no cover - defensive
        logger.error("Unexpected error during Redis health check", exc_info=exc)
        return False, f"{exc.__class__.__name__}: {exc}"


_qdrant_client: QdrantClient | None = None


def get_qdrant_client(settings: Settings) -> QdrantClient:
    """Return a shared :class:`QdrantClient` instance.

    Standalone mode uses Qdrant's embedded file-backed engine
    (``QdrantClient(path=...)``) so no server process is needed;
    server deployments connect to the configured host.
    """

    global _qdrant_client
    if _qdrant_client is not None:
        return _qdrant_client

    if settings.app.standalone:
        qdrant_path = str(standalone_data_dir(settings) / "qdrant")
        _qdrant_client = QdrantClient(path=qdrant_path)
        return _qdrant_client

    qdrant_cfg: QdrantConfig = settings.qdrant
    kwargs: dict[str, Any] = {
        "host": qdrant_cfg.host,
        "port": qdrant_cfg.port,
        "https": qdrant_cfg.https,
    }
    if qdrant_cfg.api_key is not None:
        kwargs["api_key"] = qdrant_cfg.api_key.get_secret_value()

    _qdrant_client = QdrantClient(**kwargs)
    return _qdrant_client


async def check_qdrant_connection(settings: Settings) -> tuple[bool, str]:
    """Verify Qdrant is reachable via its ``/collections`` endpoint.

    The callable is ``async``-compatible even though the official client
    is synchronous: the actual blocking call is wrapped with exception
    handling so failures are reported cleanly instead of propagating.
    """

    try:
        import asyncio

        client = get_qdrant_client(settings)
        collections = await asyncio.to_thread(client.get_collections)
        collection_names = [c.name for c in collections.collections]
        logger.debug(
            "Qdrant health check succeeded",
            extra={"collections_seen": collection_names},
        )
        return True, "Qdrant connection OK"
    except QdrantUnexpectedResponse as exc:
        logger.warning("Qdrant returned unexpected HTTP response", exc_info=exc)
        return False, f"QdrantUnexpectedResponse(status={getattr(exc, 'status_code', '?')}): {exc}"
    except Exception as exc:  # pragma: no cover - defensive
        logger.warning("Qdrant connection check failed", exc_info=exc)
        return False, f"{exc.__class__.__name__}: {exc}"


_s3_client: BaseClient | None = None


def get_s3_client(settings: Settings) -> BaseClient:
    """Return a shared boto3 S3 client configured for MinIO or AWS S3.

    URL scheme is derived from ``s3.secure`` (``https://`` vs ``http://``)
    and ``signature_version`` is forced to ``s3v4`` so newer S3 features
    work out of the box.
    """

    global _s3_client
    if _s3_client is not None:
        return _s3_client

    s3_cfg: S3Config = settings.s3
    scheme = "https" if s3_cfg.secure else "http"
    endpoint_url = f"{scheme}://{s3_cfg.endpoint}"

    boto_kwargs: dict[str, Any] = {
        "service_name": "s3",
        "endpoint_url": endpoint_url,
        "aws_access_key_id": s3_cfg.access_key.get_secret_value(),
        "aws_secret_access_key": s3_cfg.secret_key.get_secret_value(),
        "config": BotoConfig(
            signature_version="s3v4",
            retries={"max_attempts": 3, "mode": "standard"},
        ),
    }
    if s3_cfg.region:
        boto_kwargs["region_name"] = s3_cfg.region

    _s3_client = boto3.client(**boto_kwargs)
    return _s3_client


async def check_s3_connection(settings: Settings) -> tuple[bool, str]:
    """Verify S3/MinIO connectivity by listing objects in the configured bucket.

    Implements ``(ok, message)`` contract and never raises. In standalone
    mode the filesystem object store directory is checked instead.
    """

    if settings.app.standalone:
        try:
            objects_dir = standalone_data_dir(settings) / "objects"
            objects_dir.mkdir(parents=True, exist_ok=True)
            return True, "Standalone mode: filesystem object store OK"
        except Exception as exc:
            return False, f"{exc.__class__.__name__}: {exc}"
    s3_cfg: S3Config = settings.s3
    try:
        client = get_s3_client(settings)
        client.head_bucket(Bucket=s3_cfg.bucket_name)
        return True, "S3 connection OK"
    except ClientError as exc:
        error_code = exc.response.get("Error", {}).get("Code", "unknown")
        status = exc.response.get("ResponseMetadata", {}).get("HTTPStatusCode", "?")
        logger.warning(
            "S3 client error during health check",
            extra={"error_code": error_code, "http_status": status},
            exc_info=exc,
        )
        return False, f"ClientError({error_code}, status={status}): {exc}"
    except BotoCoreError as exc:
        logger.warning("S3 low-level error during health check", exc_info=exc)
        return False, f"{exc.__class__.__name__}: {exc}"
    except Exception as exc:  # pragma: no cover - defensive
        logger.error("Unexpected error during S3 health check", exc_info=exc)
        return False, f"{exc.__class__.__name__}: {exc}"
