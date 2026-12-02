"""Server-side document listing: search/filter/sort/pagination over real SQL."""

from __future__ import annotations

import uuid
from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
import pytest_asyncio
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from app.core.exceptions import ValidationError
from app.models import chunk as _chunk_models  # noqa: F401 - register tables
from app.models import document as _document_models  # noqa: F401 - register tables
from app.models import user as _user_models  # noqa: F401 - register tables
from app.models.base import Base
from app.models.document import Document
from app.models.user import User
from app.services.document_service import list_documents


@pytest_asyncio.fixture
async def db_session() -> AsyncIterator[AsyncSession]:
    """Isolated in-memory SQLite session with the full app schema."""
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    factory = async_sessionmaker(bind=engine, class_=AsyncSession, expire_on_commit=False)
    async with factory() as session:
        yield session
    await engine.dispose()


async def _seed(session: AsyncSession) -> User:
    now = datetime.now(UTC)
    user = User(
        email="lister@example.com",
        name="Lister",
        password_hash="argon2$stub",  # noqa: S106 - test fixture constant
        is_active=True,
        is_admin=False,
    )
    session.add(user)
    await session.flush()
    base = now - timedelta(days=10)
    rows = [
        ("Annual Report.pdf", "ready", 500, 0),
        ("annual summary.pdf", "processing", 100, 1),
        ("Notes.docx", "ready", 900, 2),
        ("photo.JPG", "failed", 50, 3),
        ("100%_coverage.pdf", "ready", 700, 4),
        ("archive.zip.bak", "uploaded", 50, 5),
    ]
    for i, (filename, status, size, day) in enumerate(rows):
        session.add(
            Document(
                owner_id=user.id,
                filename=filename,
                content_type="application/octet-stream",
                size_bytes=size,
                s3_key=f"documents/seed{i:02d}.bin",
                sha256=f"{i:064d}",
                status=status,
                created_at=base + timedelta(days=day),
                updated_at=base + timedelta(days=day),
            )
        )
    await session.commit()
    return user


@pytest.mark.asyncio
async def test_list_paginates_with_total(db_session: AsyncSession) -> None:
    """Limit/offset page through the library with an exact total."""
    user = await _seed(db_session)
    first = await list_documents(db_session, owner_id=user.id, limit=2, offset=0)
    assert first.total == 6
    assert [d.filename for d in first.items] == ["archive.zip.bak", "100%_coverage.pdf"]
    second = await list_documents(db_session, owner_id=user.id, limit=2, offset=2)
    assert second.total == 6
    assert [d.filename for d in second.items] == ["photo.JPG", "Notes.docx"]


@pytest.mark.asyncio
async def test_list_search_is_case_insensitive_and_literal(db_session: AsyncSession) -> None:
    """Search matches substrings case-insensitively; % and _ are literal."""
    user = await _seed(db_session)
    found = await list_documents(db_session, owner_id=user.id, limit=20, offset=0, search="annual")
    assert {d.filename for d in found.items} == {"Annual Report.pdf", "annual summary.pdf"}
    literal = await list_documents(
        db_session, owner_id=user.id, limit=20, offset=0, search="100%_coverage"
    )
    assert [d.filename for d in literal.items] == ["100%_coverage.pdf"]
    # A bare % stays literal: it matches only the filename that really
    # contains %, never the whole library (no wildcard expansion).
    wildcard = await list_documents(db_session, owner_id=user.id, limit=20, offset=0, search="%")
    assert [d.filename for d in wildcard.items] == ["100%_coverage.pdf"]


@pytest.mark.asyncio
async def test_list_status_and_sort(db_session: AsyncSession) -> None:
    """Status filters scope rows; every sort key orders deterministically."""
    user = await _seed(db_session)
    ready = await list_documents(db_session, owner_id=user.id, limit=20, offset=0, status="ready")
    assert ready.total == 3
    by_name = await list_documents(db_session, owner_id=user.id, limit=20, offset=0, sort="name")
    assert [d.filename for d in by_name.items] == sorted(d.filename for d in by_name.items)
    by_size = await list_documents(db_session, owner_id=user.id, limit=20, offset=0, sort="size")
    sizes = [d.size_bytes for d in by_size.items]
    assert sizes == sorted(sizes, reverse=True)
    oldest = await list_documents(db_session, owner_id=user.id, limit=1, offset=0, sort="oldest")
    assert oldest.items[0].filename == "Annual Report.pdf"
    with pytest.raises(ValidationError):
        await list_documents(db_session, owner_id=user.id, limit=20, offset=0, status="nope")
    with pytest.raises(ValidationError):
        await list_documents(db_session, owner_id=user.id, limit=20, offset=0, sort="nope")


@pytest.mark.asyncio
async def test_list_file_type_filter(db_session: AsyncSession) -> None:
    """Type filter maps to filename extensions, including image groups."""
    user = await _seed(db_session)
    pdfs = await list_documents(db_session, owner_id=user.id, limit=20, offset=0, file_type="pdf")
    assert {d.filename for d in pdfs.items} == {
        "Annual Report.pdf",
        "annual summary.pdf",
        "100%_coverage.pdf",
    }
    images = await list_documents(
        db_session, owner_id=user.id, limit=20, offset=0, file_type="image"
    )
    assert [d.filename for d in images.items] == ["photo.JPG"]
    other = await list_documents(
        db_session, owner_id=user.id, limit=20, offset=0, file_type="other"
    )
    assert [d.filename for d in other.items] == ["archive.zip.bak"]
    with pytest.raises(ValidationError):
        await list_documents(db_session, owner_id=user.id, limit=20, offset=0, file_type="exe")


@pytest.mark.asyncio
async def test_list_router_rejects_bad_file_type(client: Any, app: Any) -> None:
    """Unknown file_type query values fail fast with 422 (no silent ignore)."""
    from httpx import AsyncClient

    from app.core.dependencies import get_current_user

    now = datetime.now(UTC)
    user = User(
        email="router@example.com",
        name="Router",
        password_hash="argon2$stub",  # noqa: S106 - test fixture constant
        is_active=True,
        is_admin=False,
    )
    user.id = uuid.uuid4()
    user.created_at = now
    user.updated_at = now

    async def _override_user() -> User:
        return user

    app.dependency_overrides[get_current_user] = _override_user
    try:
        client_typed: AsyncClient = client
        resp = await client_typed.get("/api/v1/documents", params={"file_type": "exe"})
        assert resp.status_code == 422
    finally:
        app.dependency_overrides.pop(get_current_user, None)
