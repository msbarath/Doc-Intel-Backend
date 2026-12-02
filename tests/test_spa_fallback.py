"""Tests for the standalone SPA fallback (deep links like /graph serve index.html)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from httpx import ASGITransport, AsyncClient


def _frontend_dist_dir() -> Path | None:
    """Locate the built frontend the same way app.main does."""
    from app.main import _frontend_dist_dir as resolve_dist

    return resolve_dist()


@pytest.fixture
async def standalone_client(
    test_env_vars: dict[str, str],
    mock_dependency_health_checks: None,
    monkeypatch: pytest.MonkeyPatch,
) -> Any:
    """HTTP client for a standalone-mode app (serves API + UI from one origin)."""
    for key, value in test_env_vars.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setenv("APP__STANDALONE", "true")

    from app.main import create_app

    application = create_app()
    transport = ASGITransport(app=application, raise_app_exceptions=False)
    async with AsyncClient(transport=transport, base_url="http://testserver") as ac:
        yield ac


@pytest.mark.asyncio
async def test_spa_routes_serve_index_html(standalone_client: AsyncClient) -> None:
    if _frontend_dist_dir() is None:
        pytest.skip("frontend/dist not built; run 'npm run build' in frontend/")
    for path in (
        "/",
        "/graph",
        "/documents",
        "/documents/some-doc-id",
        "/query",
        "/settings",
        "/login",
    ):
        response = await standalone_client.get(path)
        assert response.status_code == 200, f"GET {path} must serve the SPA"
        assert "text/html" in response.headers.get("content-type", "")
        assert 'id="root"' in response.text, f"GET {path} must return index.html"


@pytest.mark.asyncio
async def test_unknown_api_path_keeps_json_404(standalone_client: AsyncClient) -> None:
    response = await standalone_client.get("/api/v1/definitely-not-a-route")
    assert response.status_code == 404
    assert response.json()["detail"]["code"] == "http_404"


@pytest.mark.asyncio
async def test_missing_asset_keeps_json_404(standalone_client: AsyncClient) -> None:
    response = await standalone_client.get("/assets-missing-xyz123.js")
    assert response.status_code == 404
    assert response.json()["detail"]["code"] == "http_404"


@pytest.mark.asyncio
async def test_system_routes_unaffected(standalone_client: AsyncClient) -> None:
    health = await standalone_client.get("/health")
    assert health.status_code in {200, 503}
    assert "status" in health.json()
