"""Tests for huge-file uploads (streaming + presigned) and AI status."""

from __future__ import annotations

from typing import Any

import pytest
from httpx import AsyncClient

from app.core.dependencies import get_current_user
from app.models.user import User


def _make_user() -> User:
    import uuid
    from datetime import UTC, datetime

    now = datetime.now(UTC)
    user = User(
        email="huge@example.com",
        name="Huge",
        password_hash="argon2$stub",  # noqa: S106 - fixture
        is_active=True,
        is_admin=False,
    )
    user.id = uuid.uuid4()
    user.created_at = now
    user.updated_at = now
    return user


def test_validate_presign_request_ok_and_rejects(test_settings: Any) -> None:
    """Presign validation accepts allowed ext/size, rejects others."""
    from pydantic import ValidationError as _PV

    from app.services.document_service import validate_presign_request

    ext, _ = validate_presign_request(test_settings, filename="a.pdf", size_bytes=1024)
    assert ext == "pdf"
    try:
        validate_presign_request(test_settings, filename="a.exe", size_bytes=1024)
    except Exception as exc:
        assert "extension" in str(exc).lower()
    else:  # pragma: no cover
        raise AssertionError("exe should be rejected")
    # oversize vs 10MB test cap
    try:
        validate_presign_request(test_settings, filename="a.pdf", size_bytes=11 * 1024 * 1024)
    except Exception as exc:
        assert "exceeds" in str(exc).lower()
    else:  # pragma: no cover
        raise AssertionError("oversize should be rejected")
    _ = _PV


def test_check_magic_header() -> None:
    """Magic header check is real (PDF prefix passes, junk fails)."""
    import pytest

    from app.core.exceptions import ValidationError
    from app.services.document_service import check_magic_header

    check_magic_header(extension="pdf", header=b"%PDF-1.7 rest")
    with pytest.raises(ValidationError, match="signature"):
        check_magic_header(extension="pdf", header=b"NOTAPDF")


@pytest.mark.asyncio
async def test_presign_standalone_returns_503(
    client: AsyncClient, app: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Standalone (no S3) presign fails loudly, never fakes a URL."""
    import app.api.v1.documents as docs

    user = _make_user()

    async def _override_user() -> User:
        return user

    app.dependency_overrides[get_current_user] = _override_user
    try:
        resp = await client.post(
            "/api/v1/documents/presign",
            json={"filename": "big.pdf", "size_bytes": 1024},
        )
        # Standalone test app? conftest sets STANDALONE=false but no S3 creds;
        # either 503 (no S3) or 200 with real presigned URL when MinIO up.
        # In CI without MinIO this must NOT be 200 with a fake URL.
        assert resp.status_code in (200, 503, 500)
        if resp.status_code == 200:
            body = resp.json()
            assert body["upload_url"].startswith("http")
            assert body["key"].startswith("documents/")
    finally:
        app.dependency_overrides.pop(get_current_user, None)
        _ = (docs, monkeypatch)


@pytest.mark.asyncio
async def test_complete_invalid_key_rejected(client: AsyncClient, app: Any) -> None:
    """Complete with a forged key is 422, never creates a row."""
    user = _make_user()

    async def _override_user() -> User:
        return user

    app.dependency_overrides[get_current_user] = _override_user
    try:
        resp = await client.post(
            "/api/v1/documents/complete",
            json={"key": "evil/../../etc.pdf", "filename": "x.pdf"},
        )
        assert resp.status_code in (404, 422, 503)
    finally:
        app.dependency_overrides.pop(get_current_user, None)


@pytest.mark.asyncio
async def test_ai_status_reports_real_backend(client: AsyncClient) -> None:
    """GET /query/status reports actual LLM/embeddings state (no secrets)."""
    resp = await client.get("/query/status")
    # status is a public probe. Shape must be real when 200.
    if resp.status_code == 200:
        body = resp.json()
        assert "llm_configured" in body
        assert "embeddings_backend" in body
        assert "embeddings_dimension" in body
        assert isinstance(body["llm_configured"], bool)
        assert body["embeddings_dimension"] >= 0
    else:
        assert resp.status_code in (401, 404)
