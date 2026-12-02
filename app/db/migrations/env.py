"""Alembic migration environment (async).

Reads the database URL from the validated application settings at
migration time — no hardcoded DSNs. In standalone mode, the SQLite
engine produced by ``app.db.session`` is reused (instead of the
placeholder Postgres DSN) so migrations land in the same file the
running app uses. The in-app startup path for standalone mode calls
``Base.metadata.create_all`` directly to avoid nesting ``asyncio.run``
inside the FastAPI lifespan loop; this module is therefore used by the
``alembic upgrade head`` CLI path and non-standalone deployments.
"""

from __future__ import annotations

import asyncio
from logging.config import fileConfig

from alembic import context
from sqlalchemy import pool
from sqlalchemy.engine import Connection
from sqlalchemy.ext.asyncio import async_engine_from_config

import app.models.chunk  # noqa: F401,E402
import app.models.document  # noqa: F401,E402
import app.models.graph  # noqa: F401,E402
import app.models.refresh_token  # noqa: F401,E402
import app.models.user  # noqa: F401,E402
from app.core.settings import get_settings
from app.models.base import Base

config = context.config

if config.config_file_name is not None:
    fileConfig(config.config_file_name)

target_metadata = Base.metadata


def _get_database_url() -> str:
    """Resolve the live DSN: standalone SQLite when enabled, else configured Postgres."""
    settings = get_settings()
    if settings.app.standalone:
        # Defer import to avoid a hard dep on aiosqlite for non-standalone envs.
        from app.db.session import standalone_sqlite_dsn

        return standalone_sqlite_dsn(settings)
    return str(settings.postgres.dsn)


def do_run_migrations(connection: Connection) -> None:
    context.configure(
        connection=connection,
        target_metadata=target_metadata,
        # SQLite cannot ALTER widely; batch mode (copy-and-replace) makes
        # column renames/type changes work there. No-op for Postgres.
        render_batch=True,
    )
    with context.begin_transaction():
        context.run_migrations()


async def run_migrations_online() -> None:
    configuration = config.get_section(config.config_ini_section, {})
    configuration["sqlalchemy.url"] = _get_database_url()
    connectable = async_engine_from_config(
        configuration,
        prefix="sqlalchemy.",
        poolclass=pool.NullPool,
    )
    async with connectable.connect() as connection:
        await connection.run_sync(do_run_migrations)
    await connectable.dispose()


def run_migrations_offline() -> None:
    context.configure(
        url=_get_database_url(),
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
    )
    with context.begin_transaction():
        context.run_migrations()


# Alembic's ``command.upgrade`` only invokes a sync ``run_migrations_online``
# from the env module body. Our migration engine is async, so wrap the call
# in ``asyncio.run`` at module load. The in-app standalone startup path
# drives schema init through ``Base.metadata.create_all`` instead and never
# reaches this module.
if context.is_offline_mode():
    run_migrations_offline()
else:
    asyncio.run(run_migrations_online())
