"""Router tests for POST /query/ask with stubbed answering service."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from typing import Any

import pytest
from httpx import AsyncClient

from app.core.dependencies import get_current_user
from app.models.user import User
from app.schemas.query import CitationRead, QueryResponse


def _make_user() -> User:
    now = datetime.now(UTC)
    user = User(
        email="alan@example.com",
        name="Alan",
        password_hash="argon2$stub",  # noqa: S106 - test fixture constant
        is_active=True,
        is_admin=False,
    )
    user.id = uuid.uuid4()
    user.created_at = now
    user.updated_at = now
    return user


@pytest.mark.asyncio
async def test_ask_requires_auth(client: AsyncClient) -> None:
    """Unauthenticated ask is rejected with 401."""
    response = await client.post("/api/v1/query/ask", json={"question": "What fell?"})
    assert response.status_code == 401


@pytest.mark.asyncio
async def test_ask_returns_cited_answer(
    client: AsyncClient, app: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Ask returns the service answer verbatim with citations."""
    import app.api.v1.query as v1

    user = _make_user()
    chunk_id = uuid.uuid4()

    async def _override_user() -> User:
        return user

    async def _stub_answer(*args: Any, **kwargs: Any) -> QueryResponse:
        assert kwargs.get("question") == "By how much did emissions fall?"
        return QueryResponse(
            answer="Emissions fell [1].",
            citations=[
                CitationRead(
                    chunk_id=chunk_id,
                    document_id=uuid.uuid4(),
                    page_number=2,
                    section="Results",
                    quote="Emissions fell",
                )
            ],
            confidence=0.9,
            model="stub-model",
        )

    app.dependency_overrides[get_current_user] = _override_user
    monkeypatch.setattr(v1, "answer_question", _stub_answer)
    try:
        response = await client.post(
            "/api/v1/query/ask",
            json={"question": "By how much did emissions fall?"},
        )
        assert response.status_code == 200
        body = response.json()
        assert body["answer"] == "Emissions fell [1]."
        assert body["citations"][0]["page_number"] == 2
        assert body["confidence"] == 0.9
    finally:
        app.dependency_overrides.pop(get_current_user, None)


@pytest.mark.asyncio
async def test_ask_short_question_rejected(client: AsyncClient, app: Any) -> None:
    """Schema-level min_length rejects trivial questions with 422."""
    user = _make_user()

    async def _override_user() -> User:
        return user

    app.dependency_overrides[get_current_user] = _override_user
    try:
        response = await client.post("/api/v1/query/ask", json={"question": "Hi"})
        assert response.status_code == 422
    finally:
        app.dependency_overrides.pop(get_current_user, None)
