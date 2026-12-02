from __future__ import annotations

import os

import pytest
from pydantic import ValidationError

BASE_ENV: dict[str, str] = {
    "APP__APP_NAME": "docintel-backend-test",
    "APP__ENV": "local",
    "APP__DEBUG": "false",
    "APP__LOG_LEVEL": "INFO",
    "APP__API_V1_PREFIX": "/api/v1",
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
    "AUTH__JWT_SECRET": "test-secret-key-please-change-in-production-super-long-value-1234567890",
    "AUTH__ACCESS_TOKEN_EXPIRE_MINUTES": "30",
    "AUTH__REFRESH_TOKEN_EXPIRE_DAYS": "7",
    "AUTH__ALGORITHM": "HS256",
    "AUTH__ARGON2_TIME_COST": "1",
    "AUTH__ARGON2_MEMORY_COST_KIB": "8192",
    "AUTH__ARGON2_PARALLELISM": "1",
    "CORS__ALLOWED_ORIGINS": '["http://localhost:3000","http://localhost:8080"]',
    "RATE_LIMIT__DEFAULT_REQUESTS_PER_MINUTE": "60",
    "RATE_LIMIT__UPLOAD_REQUESTS_PER_MINUTE": "10",
    "RATE_LIMIT__AUTH_REQUESTS_PER_MINUTE": "20",
    "FILE_UPLOAD__MAX_UPLOAD_SIZE_MB": "10",
    "FILE_UPLOAD__ALLOWED_EXTENSIONS": '["pdf","docx","png","jpg","jpeg"]',
}


def _apply_env(monkeypatch: pytest.MonkeyPatch, overrides: dict[str, str]) -> None:
    for key in list(BASE_ENV.keys()) + list(overrides.keys()):
        monkeypatch.delenv(key, raising=False)

    merged = {**BASE_ENV, **overrides}
    for key, value in merged.items():
        monkeypatch.setenv(key, value)


def _clear_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in list(BASE_ENV.keys()):
        monkeypatch.delenv(key, raising=False)


@pytest.fixture(autouse=True)
def _reset_env(monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_env(monkeypatch)
    yield
    _clear_env(monkeypatch)


def test_valid_settings_load(monkeypatch: pytest.MonkeyPatch) -> None:
    try:
        from app.core.settings import Settings
    except ImportError:
        pytest.skip("app.core.settings module not importable")

    _apply_env(
        monkeypatch,
        {
            "APP__ENV": "local",
            "APP__DEBUG": "true",
            "CORS__ALLOWED_ORIGINS": '["http://localhost:3000","http://localhost:8080","http://127.0.0.1:3000"]',
        },
    )

    settings = Settings()

    assert settings.app.env.value == "local"
    assert settings.app.app_name == "docintel-backend-test"
    assert settings.app.debug is True
    assert "http://localhost:3000" in settings.cors.allowed_origins
    assert "http://localhost:8080" in settings.cors.allowed_origins
    assert "postgres" in str(settings.postgres.dsn)
    assert settings.auth.jwt_secret.get_secret_value().startswith("test-secret-key")


def test_missing_required_env_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    try:
        from app.core.settings import Settings
    except ImportError:
        pytest.skip("app.core.settings module not importable")

    _apply_env(monkeypatch, {})
    monkeypatch.delenv("POSTGRES__DSN", raising=False)
    assert "POSTGRES__DSN" not in os.environ

    with pytest.raises(ValidationError) as exc_info:
        # _env_file=None isolates the test from backend/.env on dev machines.
        Settings(_env_file=None)  # type: ignore[call-arg]

    errors = exc_info.value.errors()
    assert len(errors) >= 1
    error_locs: list[str] = []
    for err in errors:
        loc = err.get("loc", ())
        error_locs.extend(str(part).lower() for part in loc)
    joined = " ".join(error_locs)
    assert "postgres" in joined or "dsn" in joined or "url" in joined, (
        f"Expected POSTGRES__DSN error, got error locations: {error_locs}, full errors: {errors}"
    )


def test_invalid_postgres_dsn_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    try:
        from app.core.settings import Settings
    except ImportError:
        pytest.skip("app.core.settings module not importable")

    _apply_env(
        monkeypatch,
        {"POSTGRES__DSN": "this-is-not-a-valid-dsn-://absolute-garbage-value"},
    )

    with pytest.raises(ValidationError) as exc_info:
        Settings()

    errors = exc_info.value.errors()
    assert len(errors) >= 1

    combined_text = str(errors).lower()
    assert (
        "url" in combined_text
        or "dsn" in combined_text
        or "postgres" in combined_text
        or "parse" in combined_text
        or "uri" in combined_text
        or "scheme" in combined_text
    ), f"Expected DSN parsing/validation error, got errors: {errors}"


def test_debug_blocked_in_production(monkeypatch: pytest.MonkeyPatch) -> None:
    try:
        from app.core.settings import Settings
    except ImportError:
        pytest.skip("app.core.settings module not importable")

    _apply_env(
        monkeypatch,
        {
            "APP__ENV": "prod",
            "APP__DEBUG": "true",
            "CORS__ALLOWED_ORIGINS": '["https://app.example.com"]',
        },
    )

    with pytest.raises(ValidationError) as exc_info:
        Settings()

    errors = exc_info.value.errors()
    combined_text = str(errors).lower()
    assert "debug" in combined_text or "production" in combined_text or "prod" in combined_text, (
        "Expected ValidationError mentioning debug/production because "
        "app.debug=True is forbidden when app.env='prod'. "
        f"Got errors: {errors}"
    )


def test_cors_wildcard_blocked_in_prod(monkeypatch: pytest.MonkeyPatch) -> None:
    try:
        from app.core.settings import Settings
    except ImportError:
        pytest.skip("app.core.settings module not importable")

    _apply_env(
        monkeypatch,
        {
            "APP__ENV": "prod",
            "APP__DEBUG": "false",
            "CORS__ALLOWED_ORIGINS": '["*"]',
        },
    )

    with pytest.raises(ValidationError) as exc_info:
        Settings()

    errors = exc_info.value.errors()
    combined_text = str(errors).lower()
    assert (
        "origin" in combined_text
        or "cors" in combined_text
        or "wildcard" in combined_text
        or "*" in combined_text
        or "allowed" in combined_text
    ), (
        "Expected ValidationError rejecting wildcard CORS origin in production. "
        "Security contract: CORS allowed_origins must not contain '*' in "
        "staging/production - every allowed origin must be explicitly enumerated. "
        f"Got errors: {errors}"
    )
