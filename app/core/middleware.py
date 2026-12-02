from __future__ import annotations

import time
import uuid
from contextvars import ContextVar
from dataclasses import dataclass

from fastapi import FastAPI
from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint
from starlette.middleware.cors import CORSMiddleware
from starlette.requests import Request
from starlette.responses import Response

from .logging import get_logger
from .settings import Environment, Settings

logger = get_logger(__name__)

_REQUEST_ID_HEADER = "X-Request-ID"
request_id_context_var: ContextVar[str | None] = ContextVar("request_id", default=None)


@dataclass
class _SecurityPolicy:
    frame_options: str = "DENY"
    x_content_type_options: str = "nosniff"
    referrer_policy: str = "strict-origin-when-cross-origin"
    permissions_policy: str = (
        "geolocation=(), microphone=(), camera=(), payment=(), "
        "usb=(), bluetooth=(), magnetometer=(), gyroscope=()"
    )
    strict_transport_security: str = "max-age=31536000; includeSubDomains"
    content_security_policy: str = (
        "default-src 'self'; "
        "base-uri 'self'; "
        "frame-ancestors 'none'; "
        "form-action 'self'; "
        "img-src 'self' data: https:; "
        "style-src 'self' 'unsafe-inline'; "
        "script-src 'self'; "
        "connect-src 'self'"
    )


class RequestIdMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next: RequestResponseEndpoint) -> Response:
        incoming: str | None = request.headers.get(_REQUEST_ID_HEADER)
        rid: str = (
            incoming
            if incoming
            and len(incoming) <= 128
            and incoming.strip() == incoming
            and len(incoming) > 0
            else uuid.uuid4().hex
        )
        token = request_id_context_var.set(rid)
        request.state.request_id = rid
        request.state.request_started_at = time.perf_counter()
        try:
            response = await call_next(request)
        finally:
            request_id_context_var.reset(token)
        if _REQUEST_ID_HEADER not in response.headers:
            response.headers[_REQUEST_ID_HEADER] = rid
        return response


class SecurityHeadersMiddleware(BaseHTTPMiddleware):
    def __init__(
        self,
        app: FastAPI,
        hsts_enabled: bool = True,
        policy: _SecurityPolicy | None = None,
    ) -> None:
        super().__init__(app)
        self._hsts = hsts_enabled
        self._policy = policy or _SecurityPolicy()

    async def dispatch(self, request: Request, call_next: RequestResponseEndpoint) -> Response:
        response = await call_next(request)
        headers = response.headers
        headers.setdefault("X-Frame-Options", self._policy.frame_options)
        headers.setdefault("X-Content-Type-Options", self._policy.x_content_type_options)
        headers.setdefault("Referrer-Policy", self._policy.referrer_policy)
        headers.setdefault("Permissions-Policy", self._policy.permissions_policy)
        headers.setdefault("Content-Security-Policy", self._policy.content_security_policy)
        if self._hsts:
            headers.setdefault("Strict-Transport-Security", self._policy.strict_transport_security)
        return response


_SENSITIVE_QUERY_KEYS = frozenset(
    {
        "token",
        "access_token",
        "refresh_token",
        "code",
        "state",
        "password",
        "api_key",
        "key",
        "secret",
    }
)


def _redact_query(raw_query: str) -> str:
    """Redact sensitive query parameter values before structured logging."""
    if not raw_query:
        return ""
    from urllib.parse import parse_qsl, urlencode

    pairs = parse_qsl(raw_query, keep_blank_values=True)
    redacted = [(k, "[REDACTED]" if k.lower() in _SENSITIVE_QUERY_KEYS else v) for k, v in pairs]
    return urlencode(redacted)


class RequestLoggingMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next: RequestResponseEndpoint) -> Response:
        rid = getattr(request.state, "request_id", "no-request-id")
        started = getattr(request.state, "request_started_at", time.perf_counter())
        client = request.client.host if request.client else "unknown"
        logger.info(
            "Request started",
            extra={
                "request_id": rid,
                "method": request.method,
                "path": request.url.path,
                "query": _redact_query(str(request.url.query)),
                "client": client,
            },
        )
        try:
            response = await call_next(request)
        except Exception:
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            logger.exception(
                "Request failed",
                extra={
                    "request_id": rid,
                    "method": request.method,
                    "path": request.url.path,
                    "duration_ms": elapsed_ms,
                },
            )
            raise
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        logger.info(
            "Request completed",
            extra={
                "request_id": rid,
                "method": request.method,
                "path": request.url.path,
                "status_code": response.status_code,
                "duration_ms": elapsed_ms,
            },
        )
        return response


class MetricsMiddleware(BaseHTTPMiddleware):
    """Record Prometheus count + latency per request (path labels normalized)."""

    async def dispatch(self, request: Request, call_next: RequestResponseEndpoint) -> Response:
        from .metrics import observe_request

        started = time.perf_counter()
        try:
            response = await call_next(request)
        except Exception:
            observe_request(request.method, request.url.path, 500, time.perf_counter() - started)
            raise
        observe_request(
            request.method, request.url.path, response.status_code, time.perf_counter() - started
        )
        return response


def _build_cors_origins(settings: Settings) -> list[str]:
    origins: list[str] = []
    for origin in settings.cors.allowed_origins:
        origins.append(str(origin).rstrip("/"))
    if settings.app.env == Environment.LOCAL and not origins:
        origins.extend(
            [
                # Vite dev server
                "http://localhost:3000",
                "http://localhost:5173",
                "http://localhost:8080",
                "http://127.0.0.1:3000",
                "http://127.0.0.1:5173",
                "http://127.0.0.1:8080",
                # Standalone mode: UI served from the API port itself
                "http://localhost:8000",
                "http://127.0.0.1:8000",
            ]
        )
    return origins


def install_middleware(app: FastAPI, settings: Settings) -> None:
    # NOTE: Starlette executes last-added middleware first, so RequestId is
    # added last to run first and guarantee trace IDs for logging.
    hsts_enabled = settings.app.env not in {Environment.LOCAL, Environment.DEV}
    app.add_middleware(MetricsMiddleware)
    app.add_middleware(RequestLoggingMiddleware)
    # Starlette's add_middleware types only cover (class, **kwargs) factories
    # without custom __init__ params; SecurityHeadersMiddleware is a valid
    # BaseHTTPMiddleware subclass so this ignore is safe by construction.
    app.add_middleware(SecurityHeadersMiddleware, hsts_enabled=hsts_enabled)  # type: ignore[arg-type]
    app.add_middleware(
        CORSMiddleware,
        allow_origins=_build_cors_origins(settings),
        allow_credentials=True,
        allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
        allow_headers=["Authorization", "Content-Type", "Accept", "X-Request-ID"],
    )
    app.add_middleware(RequestIdMiddleware)


__all__ = [
    "RequestIdMiddleware",
    "SecurityHeadersMiddleware",
    "RequestLoggingMiddleware",
    "MetricsMiddleware",
    "request_id_context_var",
    "install_middleware",
]
