"""Tests for metrics normalization, observation, and the /metrics endpoint."""

from __future__ import annotations

import pytest
from httpx import AsyncClient

from app.core.metrics import exposition, normalize_path, observe_request
from app.core.settings import Settings


def test_normalize_path_collapses_ids() -> None:
    """UUID, numeric, and long-hex segments collapse to {id}."""
    assert normalize_path("/api/v1/documents") == "/api/v1/documents"
    assert (
        normalize_path("/api/v1/documents/123e4567-e89b-12d3-a456-426614174000")
        == "/api/v1/documents/{id}"
    )
    assert normalize_path("/api/v1/documents/42/chunks") == "/api/v1/documents/{id}/chunks"
    assert normalize_path("/api/v1/graph/abcdef0123456789abcdef") == "/api/v1/graph/{id}"
    assert normalize_path("/") == "/"


def test_observe_request_skips_metrics_scrape() -> None:
    """Self-scrapes never create a /metrics counter series."""
    observe_request("GET", "/metrics", 200, 0.001)
    observe_request("GET", "/metrics", 200, 0.002)
    payload, content_type = exposition()
    assert content_type.startswith("text/plain")
    assert 'path="/metrics"' not in payload.decode("utf-8")


async def test_metrics_endpoint_reports_traffic(client: AsyncClient) -> None:
    """Hitting /health then /metrics shows the health line in exposition."""
    await client.get("/health")
    response = await client.get("/metrics")
    assert response.status_code == 200
    assert "docint_http_requests_total" in response.text
    assert "docint_http_request_duration_seconds" in response.text
    assert 'path="/health"' in response.text


@pytest.mark.asyncio
async def test_metrics_gated_in_prod_for_non_admin(test_settings: Settings) -> None:
    """In staging/prod, /metrics requires admin; local stays public."""
    import uuid
    from collections.abc import AsyncGenerator
    from datetime import UTC, datetime

    from httpx import ASGITransport

    from app.core.dependencies import get_current_user
    from app.core.settings import Environment, Settings
    from app.db.session import get_db
    from app.main import create_app
    from app.models.user import User

    assert isinstance(test_settings, Settings)
    settings = test_settings
    prod_settings = settings.model_copy(
        update={
            "app": settings.app.model_copy(update={"env": Environment.PROD}),
        }
    )
    prod_app = create_app(prod_settings)

    async def _override_get_db() -> AsyncGenerator[object, None]:
        yield object()

    def _user(*, admin: bool) -> User:
        now = datetime.now(UTC)
        user = User(
            email="metrics@example.com",
            name="Metrics",
            password_hash="argon2$stub",  # noqa: S106 - test fixture constant
            is_active=True,
            is_admin=admin,
        )
        user.id = uuid.uuid4()
        user.created_at = now
        user.updated_at = now
        return user

    prod_app.dependency_overrides[get_db] = _override_get_db
    transport = ASGITransport(app=prod_app, raise_app_exceptions=False)
    async with AsyncClient(transport=transport, base_url="http://testserver") as prod_client:
        # Anonymous scrape is refused in prod.
        denied = await prod_client.get("/metrics")
        assert denied.status_code in (401, 403)

        async def _override_plain_user() -> User:
            return _user(admin=False)

        prod_app.dependency_overrides[get_current_user] = _override_plain_user
        try:
            forbidden = await prod_client.get("/metrics")
            assert forbidden.status_code == 403
        finally:
            prod_app.dependency_overrides.pop(get_current_user, None)

        async def _override_admin() -> User:
            return _user(admin=True)

        prod_app.dependency_overrides[get_current_user] = _override_admin
        try:
            allowed = await prod_client.get("/metrics")
            assert allowed.status_code == 200
            assert "docint_http_requests_total" in allowed.text
        finally:
            prod_app.dependency_overrides.pop(get_current_user, None)
