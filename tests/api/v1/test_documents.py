"""Router tests for Phase 1 document upload/list/get with stubbed services."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from typing import Any

import pytest
from httpx import AsyncClient

from app.core.dependencies import get_current_user
from app.core.exceptions import ValidationError
from app.models.document import Document
from app.models.user import User
from app.schemas.documents import DocumentList, DocumentRead


def _make_user() -> User:
    now = datetime.now(UTC)
    user = User(
        email="grace@example.com",
        name="Grace",
        password_hash="argon2$stub",  # noqa: S106 - test fixture constant
        is_active=True,
        is_admin=False,
    )
    user.id = uuid.uuid4()
    user.created_at = now
    user.updated_at = now
    return user


def _make_document(owner_id: uuid.UUID) -> Document:
    now = datetime.now(UTC)
    doc = Document(
        owner_id=owner_id,
        filename="report.pdf",
        content_type="application/pdf",
        size_bytes=128,
        s3_key="documents/abc123.pdf",
        sha256="0" * 64,
        status="uploaded",
    )
    doc.id = uuid.uuid4()
    doc.created_at = now
    doc.updated_at = now
    return doc


@pytest.mark.asyncio
async def test_upload_list_get_documents(
    client: AsyncClient, app: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Upload returns 201, list returns items, get returns one document."""
    import app.api.v1.documents as v1

    user = _make_user()
    doc = _make_document(user.id)

    async def _override_user() -> User:
        return user

    async def _stub_create(*args: Any, **kwargs: Any) -> Document:
        return doc

    async def _stub_list(*args: Any, **kwargs: Any) -> DocumentList:
        return DocumentList(
            items=[DocumentRead.model_validate(doc)],
            total=1,
            limit=20,
            offset=0,
        )

    async def _stub_get(*args: Any, **kwargs: Any) -> Document | None:
        return doc

    app.dependency_overrides[get_current_user] = _override_user
    monkeypatch.setattr(v1, "store_streamed_upload", _stub_create)
    monkeypatch.setattr(v1, "list_documents", _stub_list)
    monkeypatch.setattr(v1, "get_document", _stub_get)
    # Keep the test hermetic: never run a real background worker inline.
    monkeypatch.setattr(v1, "enqueue_task_detached", lambda *args, **kwargs: None)
    try:
        upload = await client.post(
            "/api/v1/documents",
            files={"file": ("report.pdf", b"%PDF-1.7 body", "application/pdf")},
        )
        assert upload.status_code == 201
        assert upload.json()["filename"] == "report.pdf"

        listing = await client.get("/api/v1/documents")
        assert listing.status_code == 200
        assert listing.json()["total"] == 1

        single = await client.get(f"/api/v1/documents/{doc.id}")
        assert single.status_code == 200
        assert single.json()["sha256"] == "0" * 64
    finally:
        app.dependency_overrides.pop(get_current_user, None)


@pytest.mark.asyncio
async def test_documents_meta_not_swallowed_by_id_route(client: AsyncClient) -> None:
    """GET /documents/meta must hit the meta endpoint, not /{document_id}."""
    response = await client.get("/api/v1/documents/meta")
    assert response.status_code == 200
    assert response.json()["name"] == "documents"


@pytest.mark.asyncio
async def test_upload_oversize_body_rejected_before_buffering(
    client: AsyncClient, app: Any, test_settings: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Bodies past the size policy are rejected 413 without full buffering."""
    import app.api.v1.documents as v1
    from app.core.settings import FileUploadConfig, get_settings_cached

    user = _make_user()

    async def _override_user() -> User:
        return user

    small = test_settings.model_copy(update={"file_upload": FileUploadConfig(max_upload_size_mb=1)})
    app.dependency_overrides[get_current_user] = _override_user
    app.dependency_overrides[get_settings_cached] = lambda: small
    monkeypatch.setattr(v1, "enqueue_task_detached", lambda *args, **kwargs: None)
    try:
        big = b"%PDF-" + b"\x00" * (1024 * 1024 + 1)
        response = await client.post(
            "/api/v1/documents",
            files={"file": ("big.pdf", big, "application/pdf")},
        )
        assert response.status_code == 413
        assert response.json()["detail"]["code"] == "payload_too_large"
    finally:
        app.dependency_overrides.pop(get_current_user, None)
        app.dependency_overrides.pop(get_settings_cached, None)


@pytest.mark.asyncio
async def test_upload_requires_auth(client: AsyncClient) -> None:
    """Unauthenticated uploads are rejected with 401."""
    response = await client.post(
        "/api/v1/documents",
        files={"file": ("report.pdf", b"%PDF-1.7 body", "application/pdf")},
    )
    assert response.status_code == 401


@pytest.mark.asyncio
async def test_upload_validation_error_surfaces_422(
    client: AsyncClient, app: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Service ValidationError maps to HTTP 422 with a typed envelope."""
    import app.api.v1.documents as v1

    user = _make_user()

    async def _override_user() -> User:
        return user

    async def _stub_bad(*args: Any, **kwargs: Any) -> Document:
        raise ValidationError(message="File content does not match '.pdf' signature")

    app.dependency_overrides[get_current_user] = _override_user
    monkeypatch.setattr(v1, "store_streamed_upload", _stub_bad)
    try:
        response = await client.post(
            "/api/v1/documents",
            files={"file": ("evil.pdf", b"not-a-pdf", "application/pdf")},
        )
        assert response.status_code == 422
    finally:
        app.dependency_overrides.pop(get_current_user, None)


@pytest.mark.asyncio
async def test_delete_document_cascades_and_returns_204(
    client: AsyncClient, app: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """DELETE removes the document, chunks, graph rows, qdrant points, and bytes."""
    import app.api.v1.documents as v1
    from app.db import session as db_session

    user = _make_user()
    doc = _make_document(user.id)

    async def _override_user() -> User:
        return user

    class _StubQdrant:
        def __init__(self) -> None:
            self.calls: list[dict[str, object]] = []

        def delete(self, **kwargs: object) -> object:
            self.calls.append(kwargs)
            return None

    captured: dict[str, object] = {}

    async def _stub_delete(
        session: Any,
        settings: Any,
        *,
        owner_id: Any,
        document_id: Any,
        qdrant: Any = None,
    ) -> None:
        captured["owner_id"] = owner_id
        captured["document_id"] = document_id
        captured["qdrant_provided"] = qdrant is not None

    app.dependency_overrides[get_current_user] = _override_user
    monkeypatch.setattr(v1, "delete_document", _stub_delete)
    monkeypatch.setattr(db_session, "get_qdrant_client", lambda settings: _StubQdrant())
    try:
        response = await client.delete(f"/api/v1/documents/{doc.id}")
        assert response.status_code == 204
        assert response.content == b""
        assert captured["owner_id"] == user.id
        assert captured["document_id"] == doc.id
        assert captured["qdrant_provided"] is True
    finally:
        app.dependency_overrides.pop(get_current_user, None)


@pytest.mark.asyncio
async def test_delete_document_unauthorized_without_owner(
    client: AsyncClient, app: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """DELETE is a no-op for documents the caller does not own (404)."""
    import app.api.v1.documents as v1
    from app.core.exceptions import NotFoundError

    user = _make_user()
    doc = _make_document(user.id)

    async def _override_user() -> User:
        return user

    async def _stub_not_found(
        session: Any,
        settings: Any,
        *,
        owner_id: Any,
        document_id: Any,
        qdrant: Any = None,
    ) -> None:
        raise NotFoundError(message="Document not found")

    app.dependency_overrides[get_current_user] = _override_user
    monkeypatch.setattr(v1, "delete_document", _stub_not_found)
    try:
        response = await client.delete(f"/api/v1/documents/{doc.id}")
        assert response.status_code == 404
        assert response.json()["detail"]["code"] == "not_found"
    finally:
        app.dependency_overrides.pop(get_current_user, None)
