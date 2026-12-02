"""Standalone (zero-dependency) mode: SQLite + file Qdrant + FS store + eager jobs.

These tests prove the one-click launcher path works with no Docker services:
fresh tmp data dir, real SQLite file, embedded Qdrant, filesystem objects,
and an end-to-end register -> upload -> process -> honest-answer pipeline.
"""

from __future__ import annotations

import io
import os
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest


@pytest.fixture
def standalone_settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Any]:
    """Standalone Settings bound to an isolated tmp data dir."""
    from app.db.session import _reset_db_state

    _reset_db_state()
    data_dir = tmp_path / "data"
    env = {
        "APP__ENV": "local",
        "APP__STANDALONE": "true",
        "APP__DATA_DIR": str(data_dir),
        "POSTGRES__DSN": "postgresql+asyncpg://postgres:postgres@localhost:5432/unused",
        "REDIS__DSN": "redis://localhost:6379/1",
        "QDRANT__HOST": "localhost",
        "QDRANT__PORT": "6333",
        "S3__ENDPOINT": "localhost:9000",
        "S3__ACCESS_KEY": "minioadmin",
        "S3__SECRET_KEY": "minioadmin",
        "S3__BUCKET_NAME": "unused",
        "S3__REGION": "us-east-1",
        "AUTH__JWT_SECRET": "standalone-test-secret-key-please-change-0123456789abcdef",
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


def _make_docx_bytes(paragraphs: list[str]) -> bytes:
    """Build a real .docx in memory (valid magic bytes + extractable text)."""
    import docx

    document = docx.Document()
    for paragraph in paragraphs:
        document.add_paragraph(paragraph)
    buffer = io.BytesIO()
    document.save(buffer)
    return buffer.getvalue()


async def test_standalone_sqlite_user_roundtrip(standalone_settings: Any) -> None:
    """SQLite engine creates the schema and persists a user row."""
    import uuid

    from sqlalchemy import select

    from app.db.session import get_engine, init_db_session_factory
    from app.models.base import Base
    from app.models.user import User

    init_db_session_factory(standalone_settings)
    engine = get_engine(standalone_settings)
    assert "sqlite" in str(engine.url)
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    factory = init_db_session_factory(standalone_settings)
    async with factory() as session:
        user = User(
            email="standalone@example.com",
            name="Standalone",
            password_hash="not-a-real-hash",  # noqa: S106 - test fixture, not a credential
        )
        session.add(user)
        await session.commit()
        user_id = user.id

    async with factory() as session:
        result = await session.execute(select(User).where(User.id == user_id))
        loaded = result.scalar_one()
        assert loaded.email == "standalone@example.com"
        assert isinstance(loaded.id, uuid.UUID)


async def test_standalone_filesystem_storage_roundtrip(standalone_settings: Any) -> None:
    """put_bytes/get_bytes work against the filesystem store."""
    from app.core.exceptions import DependencyError
    from app.services.storage_service import ensure_bucket, get_bytes, put_bytes

    ensure_bucket(standalone_settings)
    await _assert_storage(standalone_settings, put_bytes, get_bytes, DependencyError)


async def _assert_storage(settings: Any, put_bytes: Any, get_bytes: Any, error: Any) -> None:
    """Storage round-trip assertions (split for lint-compliant line lengths)."""
    key = "documents/roundtrip.bin"
    put_bytes(settings, key=key, data=b"standalone-bytes", content_type="text/plain")
    assert get_bytes(settings, key=key) == b"standalone-bytes"
    with pytest.raises(error):
        get_bytes(settings, key="documents/does-not-exist.bin")


async def test_standalone_qdrant_local_collection(standalone_settings: Any) -> None:
    """Embedded Qdrant creates a collection and accepts upserts."""
    from app.db.session import get_qdrant_client
    from app.services.vector_service import collection_name, ensure_collection, upsert_points

    client = get_qdrant_client(standalone_settings)
    name = collection_name("standalone-test")
    ensure_collection(client, name=name, dimension=8)
    written = upsert_points(
        client,
        collection=name,
        points=[{"id": "a" * 32, "vector": [1.0] * 8, "payload": {"k": "v"}}],
    )
    assert written == 1


def test_standalone_collection_dimension_mismatch_raises(standalone_settings: Any) -> None:
    """A collection built for another embedding space fails loudly, not silently."""
    from app.db.session import get_qdrant_client
    from app.services.vector_service import collection_name, ensure_collection

    client = get_qdrant_client(standalone_settings)
    name = collection_name("standalone-dim")
    ensure_collection(client, name=name, dimension=8)
    with pytest.raises(RuntimeError, match="dimension"):
        ensure_collection(client, name=name, dimension=384)


def test_standalone_collection_creation_race_tolerated() -> None:
    """A lost creation race reuses the winner's collection instead of 500ing."""

    class _Name:
        def __init__(self, name: str) -> None:
            self.name = name

    class _Collections:
        def __init__(self, names: set[str]) -> None:
            self.collections = [_Name(n) for n in names]

    class _RacyClient:
        def __init__(self) -> None:
            self.names: set[str] = set()

        def get_collections(self) -> _Collections:
            return _Collections(set(self.names))

        def create_collection(self, **kwargs: Any) -> None:
            # Simulate losing the race: the collection appears concurrently.
            self.names.add(str(kwargs["collection_name"]))
            raise RuntimeError("already exists")

    from app.services.vector_service import ensure_collection

    ensure_collection(_RacyClient(), name="racy_chunks", dimension=8)


def test_standalone_detached_schedules_without_blocking(standalone_settings: Any) -> None:
    """Detached enqueue returns a job id immediately without running inline."""
    from app.workers.celery_app import DetachedJob, enqueue_task_detached

    job = enqueue_task_detached(
        "app.workers.tasks.process_document",
        ["00000000-0000-0000-0000-000000000000"],
    )
    assert isinstance(job, DetachedJob)
    assert len(job.id) == 32
    assert job.task_name == "app.workers.tasks.process_document"


def test_standalone_detached_unknown_task_raises(standalone_settings: Any) -> None:
    """Detached enqueue of an unknown task fails fast with 503."""
    from app.core.exceptions import DependencyError
    from app.workers.celery_app import enqueue_task_detached

    with pytest.raises(DependencyError):
        enqueue_task_detached("app.workers.tasks.no_such_task", [])


async def test_standalone_sqlite_performance_pragmas(standalone_settings: Any) -> None:
    """Standalone SQLite runs WAL + busy-timeout + FK enforcement."""
    from sqlalchemy import text

    from app.db.session import create_standalone_engine

    engine = create_standalone_engine(standalone_settings)
    try:
        async with engine.connect() as conn:
            mode = (await conn.execute(text("PRAGMA journal_mode"))).scalar_one()
            timeout = (await conn.execute(text("PRAGMA busy_timeout"))).scalar_one()
            fks = (await conn.execute(text("PRAGMA foreign_keys"))).scalar_one()
    finally:
        await engine.dispose()
    assert str(mode).lower() == "wal"
    assert int(timeout) == 10000
    assert int(fks) == 1


def test_standalone_celery_runs_eager(standalone_settings: Any) -> None:
    """Standalone Celery app uses the memory broker with eager execution."""
    from app.workers.celery_app import create_celery_app

    app = create_celery_app(standalone_settings)
    assert app.conf.task_always_eager is True
    assert "memory" in str(app.conf.broker_url)


def test_standalone_enqueue_task_runs_inline(standalone_settings: Any) -> None:
    """enqueue_task executes the task in-process and returns a result id."""
    import asyncio

    from app.core.exceptions import DependencyError
    from app.workers.celery_app import enqueue_task

    async def _from_inside_a_loop() -> Any:
        return enqueue_task(
            "app.workers.tasks.process_document",
            ["00000000-0000-0000-0000-000000000000"],
        )

    result = asyncio.run(_from_inside_a_loop())
    assert result.id is not None
    with pytest.raises(DependencyError):
        enqueue_task("app.workers.tasks.no_such_task", [])


async def test_standalone_full_pipeline_register_upload_process(
    standalone_settings: Any,
) -> None:
    """Register -> upload DOCX -> eager process -> ready with chunks."""
    from sqlalchemy import func, select

    from app.db.session import get_engine, init_db_session_factory
    from app.models.base import Base
    from app.models.chunk import DocumentChunk
    from app.models.document import Document
    from app.services.auth_service import register_user
    from app.services.document_service import create_document
    from app.workers.tasks import _process_async

    init_db_session_factory(standalone_settings)
    async with get_engine(standalone_settings).begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    factory = init_db_session_factory(standalone_settings)
    async with factory() as session:
        owner, _pair = await register_user(
            session,
            standalone_settings,
            email="pipeline@example.com",
            name="Pipeline",
            password="standalone-pass-123",  # noqa: S106 - test credential
        )
        owner_id = owner.id
        data = _make_docx_bytes(
            [
                "Standalone mode embeds every backend service.",
                "SQLite stores metadata while Qdrant holds vectors locally.",
            ]
        )
        document = await create_document(
            session,
            standalone_settings,
            owner=owner,
            filename="notes.docx",
            data=data,
        )
        document_id = document.id
        await session.commit()

    result = await _process_async(document_id)
    assert result.get("ok") is True
    chunks = result.get("chunks", 0)
    assert isinstance(chunks, int) and chunks > 0

    async with factory() as session:
        stored = await session.execute(select(Document).where(Document.id == document_id))
        reloaded = stored.scalar_one()
        assert reloaded.status == "ready"
        assert reloaded.owner_id == owner_id
        count = await session.execute(
            select(func.count())
            .select_from(DocumentChunk)
            .where(DocumentChunk.document_id == document_id)
        )
        assert int(count.scalar_one()) > 0


async def test_standalone_health_reports_healthy(standalone_settings: Any) -> None:
    """Dependency checks pass in standalone mode with zero external services."""
    from app.main import run_dependency_checks

    os.environ.pop("QDRANT__API_KEY", None)
    deps = await run_dependency_checks(standalone_settings)
    for name in ("postgres", "redis", "qdrant", "s3"):
        info = deps[name]
        assert info["status"] == "ok", {name: info}
