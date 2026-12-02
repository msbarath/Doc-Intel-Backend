"""Critical user journey smoke path (deterministic, CI-safe, no live services).

register -> login -> me -> upload -> process -> ask (cited) -> inspect
chunks/status -> delete -> logout. Service boundaries are stubbed so the
test proves routing, contracts, and auth wiring end to end without
Postgres/Redis/Qdrant/S3.
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from typing import Any

import pytest
from httpx import AsyncClient

from app.core.dependencies import get_current_user
from app.models.document import Document
from app.models.user import User
from app.schemas.auth import TokenPair
from app.schemas.chunks import ChunkList, DocumentStatusRead
from app.schemas.documents import DocumentList, DocumentRead
from app.schemas.query import CitationRead, QueryResponse


def _make_user() -> User:
    now = datetime.now(UTC)
    user = User(
        email="journey@example.com",
        name="Journey",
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
        filename="journey.pdf",
        content_type="application/pdf",
        size_bytes=128,
        s3_key="documents/journey.pdf",
        sha256="1" * 64,
        status="ready",
    )
    doc.id = uuid.uuid4()
    doc.created_at = now
    doc.updated_at = now
    return doc


def _pair() -> TokenPair:
    return TokenPair(access_token="access-stub", refresh_token="refresh-stub")  # noqa: S106


@pytest.mark.asyncio
async def test_critical_journey_register_to_logout(
    client: AsyncClient, app: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Full session lifecycle returns the documented statuses and shapes."""
    import app.api.v1.auth as auth_v1
    import app.api.v1.documents as docs_v1
    import app.api.v1.query as query_v1

    user = _make_user()
    doc = _make_document(user.id)
    chunk_id = uuid.uuid4()

    async def _stub_register(*args: Any, **kwargs: Any) -> tuple[User, TokenPair]:
        return user, _pair()

    async def _stub_auth(*args: Any, **kwargs: Any) -> tuple[User, TokenPair]:
        return user, _pair()

    async def _stub_rotate(*args: Any, **kwargs: Any) -> tuple[User, TokenPair]:
        return user, _pair()

    async def _stub_revoke(*args: Any, **kwargs: Any) -> None:
        return None

    async def _override_user() -> User:
        return user

    async def _stub_store(*args: Any, **kwargs: Any) -> Document:
        return doc

    async def _stub_list(*args: Any, **kwargs: Any) -> DocumentList:
        return DocumentList(items=[DocumentRead.model_validate(doc)], total=1, limit=20, offset=0)

    async def _stub_get(*args: Any, **kwargs: Any) -> Document | None:
        return doc

    async def _stub_status(*args: Any, **kwargs: Any) -> DocumentStatusRead:
        return DocumentStatusRead(document_id=doc.id, status="ready", chunk_count=1)

    async def _stub_chunks(*args: Any, **kwargs: Any) -> ChunkList:
        return ChunkList(items=[], total=0, limit=20, offset=0)

    async def _stub_delete(*args: Any, **kwargs: Any) -> None:
        return None

    async def _stub_ask(*args: Any, **kwargs: Any) -> QueryResponse:
        return QueryResponse(
            answer="The report states revenue grew.",
            citations=[
                CitationRead(
                    chunk_id=chunk_id,
                    document_id=doc.id,
                    page_number=2,
                    section="Results",
                    quote="revenue grew 12%",
                )
            ],
            confidence=0.9,
            model="test-double",
        )

    class _Job:
        id = "job-stub"

    monkeypatch.setattr(auth_v1, "register_user", _stub_register)
    monkeypatch.setattr(auth_v1, "authenticate_user", _stub_auth)
    monkeypatch.setattr(auth_v1, "rotate_refresh_token", _stub_rotate)
    monkeypatch.setattr(auth_v1, "revoke_refresh_token", _stub_revoke)
    monkeypatch.setattr(docs_v1, "store_streamed_upload", _stub_store)
    monkeypatch.setattr(docs_v1, "list_documents", _stub_list)
    monkeypatch.setattr(docs_v1, "get_document", _stub_get)
    monkeypatch.setattr(docs_v1, "svc_get_document_status", _stub_status)
    monkeypatch.setattr(docs_v1, "svc_list_document_chunks", _stub_chunks)
    monkeypatch.setattr(docs_v1, "delete_document", _stub_delete)
    monkeypatch.setattr(docs_v1, "enqueue_task_detached", lambda *a, **k: _Job())
    monkeypatch.setattr(query_v1, "answer_question", _stub_ask)
    app.dependency_overrides[get_current_user] = _override_user
    try:
        reg = await client.post(
            "/api/v1/auth/register",
            json={"email": "journey@example.com", "name": "Journey", "password": "password123"},
        )
        assert reg.status_code == 201
        assert reg.json()["access_token"] == "access-stub"  # noqa: S105

        login = await client.post(
            "/api/v1/auth/login",
            json={"email": "journey@example.com", "password": "password123"},
        )
        assert login.status_code == 200

        me = await client.get("/api/v1/auth/me")
        assert me.status_code == 200
        assert me.json()["email"] == "journey@example.com"

        upload = await client.post(
            "/api/v1/documents",
            files={"file": ("journey.pdf", b"%PDF-1.7 body", "application/pdf")},
        )
        assert upload.status_code == 201
        assert upload.json()["id"] == str(doc.id)

        process = await client.post(f"/api/v1/documents/{doc.id}/process")
        assert process.status_code == 202
        assert process.json()["job_id"] == "job-stub"

        ask = await client.post("/api/v1/query/ask", json={"question": "What grew?"})
        assert ask.status_code == 200
        body = ask.json()
        assert len(body["citations"]) == 1
        assert body["citations"][0]["document_id"] == str(doc.id)
        assert body["citations"][0]["chunk_id"] == str(chunk_id)

        status = await client.get(f"/api/v1/documents/{doc.id}/status")
        assert status.status_code == 200
        assert status.json()["chunk_count"] == 1

        one = await client.get(f"/api/v1/documents/{doc.id}")
        assert one.status_code == 200
        assert one.json()["filename"] == "journey.pdf"

        delete = await client.delete(f"/api/v1/documents/{doc.id}")
        assert delete.status_code == 204

        logout = await client.post("/api/v1/auth/logout")
        assert logout.status_code == 204
    finally:
        app.dependency_overrides.pop(get_current_user, None)
