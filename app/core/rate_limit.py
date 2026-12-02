"""Enforced rate limiting via slowapi (previously config-only).

Limits come from Settings.rate_limit so operators tune without code changes:
default 60/min, uploads 10/min, auth 5/min. Exceeded requests return the
canonical 429 envelope {"detail": {"code": "rate_limit_exceeded", ...}}.

There is exactly ONE limiter instance in the process (``shared_limiter``).
Every router imports it; :func:`install_rate_limiting` installs that same
object on ``app.state`` so SlowAPI actually enforces the decorators.
Creating per-router ``Limiter()`` instances silently disables enforcement
(SlowAPI only consults ``app.state.limiter``), so do not do that.
"""

from __future__ import annotations

import logging
from collections.abc import Callable

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from slowapi import Limiter
from slowapi.errors import RateLimitExceeded
from slowapi.middleware import SlowAPIMiddleware
from slowapi.util import get_remote_address

from .settings import Settings

logger = logging.getLogger(__name__)

_FALLBACK_DEFAULT_PER_MINUTE = 60
_FALLBACK_UPLOAD_PER_MINUTE = 10
_FALLBACK_AUTH_PER_MINUTE = 5
_FALLBACK_STANDARD_PER_MINUTE = 30


def build_limiter(settings: Settings) -> Limiter:
    """Build a Limiter configured from settings.

    Args:
        settings: Validated app settings carrying rate-limit quotas.

    Returns:
        Configured slowapi Limiter using client IP as key.
    """
    return Limiter(
        key_func=get_remote_address,
        default_limits=[f"{settings.rate_limit.default_requests_per_minute}/minute"],
        headers_enabled=True,
    )


# The single process-wide limiter. Routers MUST import this instead of
# constructing their own Limiter (see module docstring).
#
# IMPORTANT: headers are enabled, so every @limiter.limit-decorated
# endpoint MUST declare a `response: Response` parameter (FastAPI injects
# it). SlowAPI injects rate-limit headers into that object; without it the
# endpoint 500s with "parameter `response` must be an instance of
# starlette.responses.Response".
limiter = Limiter(
    key_func=get_remote_address,
    default_limits=[f"{_FALLBACK_DEFAULT_PER_MINUTE}/minute"],
    headers_enabled=True,
)


def _quota_from_settings(kind: str, fallback: int) -> Callable[[], str]:
    """Return a zero-arg limit string resolved from cached settings per hit.

    SlowAPI evaluates the callable on every request, so operators can tune
    quotas via environment without code changes. Any failure falls back to
    the compiled-in default (fail closed, never unlimited).
    """

    def _resolve() -> str:
        try:
            from .settings import get_settings_cached

            settings = get_settings_cached()
            if kind == "auth":
                value = int(settings.rate_limit.auth_requests_per_minute)
            elif kind == "upload":
                value = int(settings.rate_limit.upload_requests_per_minute)
            elif kind == "standard":
                value = _FALLBACK_STANDARD_PER_MINUTE
            else:
                value = int(settings.rate_limit.default_requests_per_minute)
            return f"{max(1, value)}/minute"
        except Exception as exc:  # pragma: no cover - defensive
            logger.debug("Rate-limit quota lookup failed; using fallback", extra={"exc": str(exc)})
            return f"{fallback}/minute"

    _resolve.__name__ = f"{kind}_requests_per_minute_limit"
    return _resolve


auth_limit = _quota_from_settings("auth", _FALLBACK_AUTH_PER_MINUTE)
upload_limit = _quota_from_settings("upload", _FALLBACK_UPLOAD_PER_MINUTE)
standard_limit = _quota_from_settings("standard", _FALLBACK_STANDARD_PER_MINUTE)


def install_rate_limiting(app: FastAPI, settings: Settings) -> Limiter:
    """Install SlowAPI middleware + 429 handler on the app.

    Installs the shared :data:`limiter` (the same object routers decorate
    with) and refreshes its default quota from settings so undecorated
    routes inherit the operator-configured default.

    Args:
        app: FastAPI application to protect.
        settings: Validated app settings.

    Returns:
        The installed (shared) Limiter.
    """
    try:
        fresh_defaults = build_limiter(settings)._default_limits
        limiter._default_limits = fresh_defaults
    except Exception as exc:  # pragma: no cover - defensive
        logger.warning(
            "Could not refresh limiter defaults; keeping built-ins", extra={"exc": str(exc)}
        )
    app.state.limiter = limiter
    app.add_middleware(SlowAPIMiddleware)

    async def _rate_limit_handler(_request: Request, _exc: RateLimitExceeded) -> JSONResponse:
        return JSONResponse(
            status_code=429,
            content={
                "detail": {
                    "code": "rate_limit_exceeded",
                    "message": "Too many requests; please slow down and try again later",
                }
            },
        )

    # slowapi's exception handler signature is sync in types; wrap async explicitly.
    app.add_exception_handler(RateLimitExceeded, _rate_limit_handler)  # type: ignore[arg-type]
    return limiter


__all__ = [
    "auth_limit",
    "build_limiter",
    "install_rate_limiting",
    "limiter",
    "standard_limit",
    "upload_limit",
]
