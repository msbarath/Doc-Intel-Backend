from __future__ import annotations

import time
from typing import Any

import pytest
from httpx import AsyncClient


@pytest.mark.asyncio
async def test_health_endpoint_returns_200(client: AsyncClient) -> None:
    response = await client.get("/health")

    assert response.status_code == 200

    body = response.json()
    assert "status" in body
    assert "timestamp" in body
    assert "uptime_seconds" in body
    assert "version" in body
    assert "dependencies" in body

    assert body["version"] == "0.1.0"
    assert isinstance(body["uptime_seconds"], (int, float))
    assert body["uptime_seconds"] >= 0

    assert body["status"] in {"healthy", "degraded", "unhealthy"}, (
        f"Overall health status must be one of healthy/degraded/unhealthy, got {body['status']!r}"
    )


@pytest.mark.asyncio
async def test_health_endpoint_structure_valid(client: AsyncClient) -> None:
    response = await client.get("/health")

    assert response.status_code == 200
    body = response.json()

    dependencies = body["dependencies"]
    assert set(dependencies.keys()) == {"postgres", "redis", "qdrant", "s3"}, (
        f"Expected dependency keys postgres,redis,qdrant,s3, got {set(dependencies.keys())}"
    )

    for dep_name, dep_info in dependencies.items():
        dep_type = type(dep_info).__name__
        assert isinstance(dep_info, dict), f"{dep_name} value must be dict, got {dep_type}"
        assert "status" in dep_info, f"{dep_name} missing status key"
        assert "latency_ms" in dep_info, f"{dep_name} missing latency_ms key"
        assert "message" in dep_info, f"{dep_name} missing message key"

        assert isinstance(dep_info["status"], str)
        assert dep_info["status"] in {"ok", "error"}, (
            f"Individual dependency {dep_name} status must be 'ok' or 'error', "
            f"got {dep_info['status']!r}. Note: only the TOP-LEVEL 'status' field uses "
            f"healthy/degraded/unhealthy."
        )
        assert isinstance(dep_info["latency_ms"], (int, float))
        assert dep_info["latency_ms"] >= 0
        assert isinstance(dep_info["message"], str)
        assert len(dep_info["message"]) > 0


@pytest.mark.asyncio
async def test_health_endpoint_handles_dep_failure_gracefully(
    client: AsyncClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    try:
        from app import main as main_module
    except ImportError:
        pytest.skip("app.main module not importable")

    if not hasattr(main_module, "_check_redis"):
        pytest.skip("_check_redis function not yet implemented in app.main")

    async def _failing_check(*args: Any, **kwargs: Any) -> dict[str, Any]:
        return {
            "status": "error",
            "latency_ms": 5000.0,
            "message": "redis connection failed: timeout after 5s (mocked failure)",
        }

    monkeypatch.setattr(main_module, "_check_redis", _failing_check)

    before = time.time()
    response = await client.get("/health")
    elapsed = time.time() - before

    assert response.status_code == 503, (
        "Health endpoint must return HTTP 503 when dependencies are unhealthy so "
        "monitors/load balancers see failure via status code. "
        "The overall status is also conveyed via the body's 'status' field."
    )
    assert elapsed < 30.0, "Health check must not hang on dependency failure"

    body = response.json()
    assert body["status"] in {"degraded", "unhealthy"}, (
        "When a dependency reports error status, overall status must reflect it, "
        f"got '{body['status']}'. redis is a critical dep so overall should be 'unhealthy'."
    )
    assert body["dependencies"]["redis"]["status"] == "error"
    assert "timeout" in body["dependencies"]["redis"]["message"].lower()


@pytest.mark.asyncio
async def test_health_degraded_stays_200_when_only_noncritical_down(
    client: AsyncClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Non-critical dep failure (qdrant) is degraded but still serving: 200.

    Load balancers must not evict a working instance over a slow vector
    store; only critical (postgres/redis) outages go 503.
    """
    try:
        from app import main as main_module
    except ImportError:
        pytest.skip("app.main module not importable")

    if not hasattr(main_module, "_check_qdrant"):
        pytest.skip("_check_qdrant function not yet implemented in app.main")

    async def _failing_check(*args: Any, **kwargs: Any) -> dict[str, Any]:
        return {
            "status": "error",
            "latency_ms": 12.0,
            "message": "qdrant connection failed (mocked failure)",
        }

    monkeypatch.setattr(main_module, "_check_qdrant", _failing_check)

    response = await client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "degraded"
    assert body["dependencies"]["qdrant"]["status"] == "error"


@pytest.mark.asyncio
async def test_health_request_id_header_present(client: AsyncClient) -> None:
    response = await client.get("/health")

    assert response.status_code == 200
    assert "x-request-id" in response.headers, (
        "Every response must include X-Request-ID header for request tracing "
        "(see RequestIdMiddleware in app/core/middleware.py)"
    )

    request_id = response.headers["x-request-id"]
    assert isinstance(request_id, str)
    assert len(request_id) > 0, "X-Request-ID must be non-empty"
    assert request_id.strip() == request_id, (
        "X-Request-ID must not have leading/trailing whitespace"
    )
    assert len(request_id) <= 256, "X-Request-ID middleware caps length at 256 chars"


@pytest.mark.asyncio
async def test_startup_checks_with_failed_deps_do_not_crash() -> None:
    """Startup logging with failed deps must not raise (LogRecord key safety)."""
    from app import main as main_module
    from app.core.settings import get_settings

    settings = get_settings()
    runtime = main_module._AppRuntime(settings)
    # All four deps are down in this environment; this must log warnings
    # and return without raising (previously crashed on extra={"message": ...}).
    await main_module._run_startup_checks(runtime, settings)
    assert runtime.app_start_time > 0.0
