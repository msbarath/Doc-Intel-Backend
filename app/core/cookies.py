"""httpOnly refresh-cookie transport: the refresh JWT never touches page JS.

Access tokens stay short-lived in frontend memory (Authorization header);
the long-lived refresh token lives in an httpOnly cookie the browser sends
automatically (`withCredentials`). XSS JavaScript cannot read httpOnly
cookies, so a token-theft XSS yields at most a 15-minute access token —
and the rotation family still detects reuse.

CSRF is handled in two layers: SameSite (`lax` same-origin, `none`+Secure
for split Netlify+Render hosting) plus an Origin/Referer allowlist check on
the cookie-replayable endpoints (`POST /auth/refresh`, `POST /auth/logout`).
"""

from __future__ import annotations

from typing import Literal
from urllib.parse import urlparse

from fastapi import Request, Response

from .exceptions import AuthorizationError
from .settings import Environment, Settings

SameSiteMode = Literal["lax", "strict", "none"]


def refresh_cookie_name(settings: Settings) -> str:
    """Return the configured refresh-cookie name.

    Args:
        settings: Validated app settings.

    Returns:
        Cookie name (default ``docintel_refresh``).
    """
    return settings.auth.refresh_cookie_name


def cookie_path(settings: Settings) -> str:
    """Scope the cookie to the auth router so it is not sent elsewhere.

    Args:
        settings: Validated app settings.

    Returns:
        Path of the form ``<api_v1_prefix>/auth``.
    """
    prefix = settings.app.api_v1_prefix.rstrip("/") or "/api/v1"
    return f"{prefix}/auth"


def cookie_secure_effective(settings: Settings) -> bool:
    """Resolve the Secure flag: explicit override wins, else env-based.

    Args:
        settings: Validated app settings.

    Returns:
        True in staging/prod (HTTPS) unless explicitly overridden.
    """
    if settings.auth.cookie_secure is not None:
        return settings.auth.cookie_secure
    return settings.app.env in {Environment.STAGING, Environment.PROD}


def cookie_samesite(settings: Settings) -> SameSiteMode:
    """Return the configured SameSite mode.

    Args:
        settings: Validated app settings.

    Returns:
        ``lax`` (same-origin default), ``strict``, or ``none`` (split hosting).
    """
    return settings.auth.cookie_samesite


def cookie_max_age(settings: Settings) -> int:
    """Refresh-cookie lifetime in seconds (mirrors the refresh JWT TTL).

    Args:
        settings: Validated app settings.

    Returns:
        Max-Age seconds.
    """
    return settings.auth.refresh_token_expire_days * 24 * 60 * 60


def set_refresh_cookie(
    response: Response,
    token: str,
    settings: Settings,
    *,
    max_age_seconds: int | None = None,
    persistent: bool = True,
) -> None:
    """Attach the refresh JWT as an httpOnly cookie on the response.

    Args:
        response: Outgoing FastAPI response.
        token: Refresh JWT to store (never returned in JSON bodies).
        settings: Validated app settings.
        max_age_seconds: Cookie Max-Age in seconds; defaults to the
            Remember-Me TTL. Must mirror the refresh JWT lifetime so the
            cookie and the token expire together.
        persistent: When False, issue a browser session cookie (no Max-Age /
            Expires) so closing the browser ends the session; the JWT expiry
            remains the server-side backstop. This is the Remember-Me
            unchecked behavior.
    """
    resolved_max_age = cookie_max_age(settings) if max_age_seconds is None else max_age_seconds
    cookie_kwargs: dict[str, object] = {
        "key": refresh_cookie_name(settings),
        "value": token,
        "path": cookie_path(settings),
        "domain": settings.auth.cookie_domain,
        "secure": cookie_secure_effective(settings),
        "httponly": True,
        "samesite": cookie_samesite(settings),
    }
    if persistent:
        cookie_kwargs["max_age"] = resolved_max_age
        cookie_kwargs["expires"] = resolved_max_age
    response.set_cookie(**cookie_kwargs)  # type: ignore[arg-type]


def cookie_params_for_refresh_token(token: str, settings: Settings) -> tuple[int, bool]:
    """Derive cookie ``(max_age_seconds, persistent)`` from a refresh JWT.

    Reads the ``remember`` claim embedded at issuance so rotation preserves
    the session class without extra database reads. Undecodable or legacy
    tokens (no claim) fall back to the persistent Remember-Me TTL, matching
    pre-feature session behavior.

    Args:
        token: Freshly-issued refresh JWT.
        settings: Validated app settings.

    Returns:
        ``(max_age_seconds, persistent)`` for :func:`set_refresh_cookie`.
    """
    from .security import decode_token

    try:
        claims = decode_token(token, settings.auth)
    except Exception:
        return cookie_max_age(settings), True
    remember = claims.get("remember", True)
    remember_me = remember if isinstance(remember, bool) else True
    if remember_me:
        return cookie_max_age(settings), True
    session_days = settings.auth.refresh_token_expire_days_session
    return session_days * 24 * 60 * 60, False


def clear_refresh_cookie(response: Response, settings: Settings) -> None:
    """Expire the refresh cookie (logout / rotation hygiene).

    Args:
        response: Outgoing FastAPI response.
        settings: Validated app settings.
    """
    response.delete_cookie(
        key=refresh_cookie_name(settings),
        path=cookie_path(settings),
        domain=settings.auth.cookie_domain,
        secure=cookie_secure_effective(settings),
        httponly=True,
        samesite=cookie_samesite(settings),
    )


def resolve_refresh_token(
    request: Request, settings: Settings, body_token: str | None
) -> str | None:
    """Resolve the refresh token using the configured cookie name.

    Args:
        request: Incoming FastAPI request.
        settings: Validated app settings.
        body_token: Optional JSON-body token (non-browser clients).

    Returns:
        The presented token, or None.
    """
    cookie_token = request.cookies.get(refresh_cookie_name(settings))
    if cookie_token:
        return cookie_token
    return body_token or None


def enforce_browser_origin(request: Request, settings: Settings) -> None:
    """Reject cross-site cookie-replayable calls (CSRF second layer).

    Allows requests with no Origin/Referer (curl, mobile, tests) and requests
    whose Origin/Referer host matches the configured CORS origins. In
    local/dev, any localhost/loopback origin is additionally allowed so the
    Vite dev server (any port) keeps working.

    Args:
        request: Incoming FastAPI request.
        settings: Validated app settings.

    Raises:
        AuthorizationError: If a browser Origin/Referer is present but foreign.
    """
    origin = request.headers.get("origin") or request.headers.get("referer")
    if not origin:
        return
    try:
        host = (urlparse(origin).hostname or "").lower()
    except Exception:
        raise AuthorizationError(message="Cross-origin request forbidden") from None
    if not host:
        return
    allowed_hosts = set()
    for entry in settings.cors.allowed_origins:
        text = str(entry)
        if "://" not in text:
            continue
        parsed_host = (urlparse(text).hostname or "").lower()
        if parsed_host:
            allowed_hosts.add(parsed_host)
    if settings.app.env in {Environment.LOCAL, Environment.DEV} and host in {
        "localhost",
        "127.0.0.1",
        "::1",
    }:
        return
    if host not in allowed_hosts:
        raise AuthorizationError(message="Cross-origin request forbidden")


__all__ = [
    "clear_refresh_cookie",
    "cookie_max_age",
    "cookie_params_for_refresh_token",
    "cookie_path",
    "cookie_samesite",
    "cookie_secure_effective",
    "enforce_browser_origin",
    "refresh_cookie_name",
    "resolve_refresh_token",
    "set_refresh_cookie",
]
