from __future__ import annotations

import asyncio
import os
from collections.abc import AsyncGenerator, Generator
from typing import Any

import pytest
from dotenv import load_dotenv
from httpx import ASGITransport, AsyncClient

load_dotenv(".env.test", override=False)
load_dotenv(".env", override=False)

os.environ.setdefault("APP__ENV", "local")
os.environ.setdefault("TESTING", "1")


@pytest.fixture(scope="session")
def event_loop() -> Generator[asyncio.AbstractEventLoop, None, None]:
    loop = asyncio.new_event_loop()
    try:
        yield loop
    finally:
        loop.close()


@pytest.fixture(scope="session")
def test_env_vars() -> dict[str, str]:
    return {
        "TESTING": "1",
        "APP__APP_NAME": "docintel-backend-test",
        "APP__ENV": "local",
        "APP__DEBUG": "true",
        "APP__LOG_LEVEL": "DEBUG",
        "APP__API_V1_PREFIX": "/api/v1",
        "APP__STANDALONE": "false",
        "POSTGRES__DSN": "postgresql+asyncpg://postgres:postgres@localhost:5432/docintel_test",
        "POSTGRES__MIN_POOL_SIZE": "2",
        "POSTGRES__MAX_POOL_SIZE": "5",
        "POSTGRES__POOL_TIMEOUT": "10",
        "REDIS__DSN": "redis://localhost:6379/1",
        "REDIS__POOL_SIZE": "10",
        "QDRANT__HOST": "localhost",
        "QDRANT__PORT": "6333",
        "QDRANT__HTTPS": "false",
        "S3__ENDPOINT": "localhost:9000",
        "S3__ACCESS_KEY": "minioadmin",
        "S3__SECRET_KEY": "minioadmin",
        "S3__BUCKET_NAME": "docintel-test",
        "S3__REGION": "us-east-1",
        "S3__SECURE": "false",
        "AUTH__JWT_SECRET": (
            "test-secret-key-please-change-in-production-super-long-value-1234567890"
        ),
        "AUTH__ACCESS_TOKEN_EXPIRE_MINUTES": "30",
        "AUTH__REFRESH_TOKEN_EXPIRE_DAYS": "7",
        "AUTH__ALGORITHM": "HS256",
        "AUTH__ARGON2_TIME_COST": "1",
        "AUTH__ARGON2_MEMORY_COST_KIB": "8192",
        "AUTH__ARGON2_PARALLELISM": "1",
        "CORS__ALLOWED_ORIGINS": '["http://localhost:3000","http://localhost:8080","http://127.0.0.1:3000"]',
        "RATE_LIMIT__DEFAULT_REQUESTS_PER_MINUTE": "60",
        "RATE_LIMIT__UPLOAD_REQUESTS_PER_MINUTE": "10",
        "RATE_LIMIT__AUTH_REQUESTS_PER_MINUTE": "20",
        "FILE_UPLOAD__MAX_UPLOAD_SIZE_MB": "10",
        "FILE_UPLOAD__ALLOWED_EXTENSIONS": '["pdf","docx","png","jpg","jpeg"]',
    }


@pytest.fixture
def test_settings(test_env_vars: dict[str, str], monkeypatch: pytest.MonkeyPatch) -> Any:
    """Build validated Settings with isolated test env vars."""
    for key, value in test_env_vars.items():
        monkeypatch.setenv(key, value)

    from app.core.settings import Settings

    return Settings()


@pytest.fixture
def mock_dependency_health_checks(monkeypatch: pytest.MonkeyPatch) -> None:
    try:
        from app import main as main_module
    except ImportError:
        return

    async def _mock_check_ok(*args: Any, **kwargs: Any) -> dict[str, Any]:
        return {
            "status": "ok",
            "latency_ms": 1.23,
            "message": "connection OK (mocked)",
        }

    checks = [
        "_check_postgres",
        "_check_redis",
        "_check_qdrant",
        "_check_s3",
    ]
    for check_name in checks:
        if hasattr(main_module, check_name):
            monkeypatch.setattr(main_module, check_name, _mock_check_ok)


@pytest.fixture
def mock_db_session() -> Any:
    """Provide a no-op async session double for API tests."""

    class MockAsyncSession:
        async def execute(self, *args: Any, **kwargs: Any) -> Any:
            return None

        async def scalar(self, *args: Any, **kwargs: Any) -> Any:
            return None

        async def scalars(self, *args: Any, **kwargs: Any) -> Any:
            return None

        async def add(self, *args: Any, **kwargs: Any) -> None:
            return None

        async def commit(self) -> None:
            return None

        async def rollback(self) -> None:
            return None

        async def flush(self) -> None:
            return None

        async def close(self) -> None:
            return None

        async def __aenter__(self) -> MockAsyncSession:
            return self

        async def __aexit__(self, *args: Any) -> None:
            return None

    return MockAsyncSession()


@pytest.fixture
def mock_redis_client() -> Any:
    """Provide a no-op Redis double for API tests."""

    class MockRedis:
        async def ping(self) -> bool:
            return True

        async def set(self, *args: Any, **kwargs: Any) -> Any:
            return True

        async def get(self, *args: Any, **kwargs: Any) -> Any:
            return None

        async def delete(self, *args: Any, **kwargs: Any) -> Any:
            return 0

        async def exists(self, *args: Any, **kwargs: Any) -> int:
            return 0

        async def expire(self, *args: Any, **kwargs: Any) -> Any:
            return True

        async def incr(self, *args: Any, **kwargs: Any) -> int:
            return 1

        async def close(self) -> None:
            return None

    return MockRedis()


@pytest.fixture
def mock_qdrant_client() -> Any:
    """Provide a no-op Qdrant double for API tests."""

    class MockQdrant:
        async def get_collections(self, *args: Any, **kwargs: Any) -> Any:
            return None

        async def create_collection(self, *args: Any, **kwargs: Any) -> None:
            return None

        async def delete_collection(self, *args: Any, **kwargs: Any) -> None:
            return None

        async def upsert(self, *args: Any, **kwargs: Any) -> None:
            return None

        async def search(self, *args: Any, **kwargs: Any) -> list[Any]:
            return []

        async def close(self) -> None:
            return None

    return MockQdrant()


@pytest.fixture
def mock_s3_client() -> Any:
    """Provide a no-op S3 double for API tests."""

    class MockS3:
        async def head_bucket(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
            return {"ResponseMetadata": {"HTTPStatusCode": 200}}

        async def create_bucket(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
            return {}

        async def put_object(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
            return {}

        async def get_object(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
            return {"Body": None}

        async def delete_object(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
            return {}

        async def list_objects_v2(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
            return {"Contents": []}

        async def close(self) -> None:
            return None

        async def __aenter__(self) -> MockS3:
            return self

        async def __aexit__(self, *args: Any) -> None:
            return None

    return MockS3()


@pytest.fixture
async def app(
    test_settings: Any,
    mock_db_session: Any,
    mock_redis_client: Any,
    mock_qdrant_client: Any,
    mock_s3_client: Any,
    mock_dependency_health_checks: None,
    monkeypatch: pytest.MonkeyPatch,
):
    from app.main import create_app

    application = create_app(settings=test_settings)

    try:
        from app.db.session import get_db
    except ImportError:
        return application

    async def _override_get_db() -> AsyncGenerator[Any, None]:
        yield mock_db_session

    application.dependency_overrides[get_db] = _override_get_db

    return application


@pytest.fixture
async def client(app: Any) -> AsyncGenerator[AsyncClient, None]:
    transport = ASGITransport(app=app, raise_app_exceptions=False)
    async with AsyncClient(transport=transport, base_url="http://testserver") as ac:
        yield ac
