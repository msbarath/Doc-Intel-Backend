"""Google OAuth2 sign-in: authorization URL, callback, find-or-create login.

Flow:
  ``GET /auth/google/url`` → Google authorization URL (signed ``state``)
  → Google → ``GET /auth/google/callback?code&state``
  → state validation (CSRF) → code exchange → ``tokeninfo`` validation
  (``aud`` == our client ID, unexpired, verified email) → find user by
  ``google_sub``, else link-or-create by verified email → session pair.

When ``GOOGLE__*`` credentials are unset the router returns 501 with a
clear message; no fake login is ever possible. The ``state`` JWT is signed
with the app JWT secret and expires in 10 minutes (CSRF protection). The
Google ``code`` itself is single-use (Google enforces that).

HTTP calls go through the module-level ``_exchange_code`` /
``_fetch_tokeninfo`` functions so tests can monkeypatch them without
touching the network.
"""

from __future__ import annotations

import logging
import secrets
from datetime import UTC, datetime, timedelta
from typing import Any

import httpx
import jwt

from ..core.exceptions import AuthenticationError, DependencyError
from ..core.security import decode_token
from ..core.settings import Settings

logger = logging.getLogger(__name__)

_GOOGLE_AUTH_URL = "https://accounts.google.com/o/oauth2/v2/auth"
_GOOGLE_TOKEN_URL = "https://oauth2.googleapis.com/token"  # noqa: S105 - Google endpoint URL, not a credential
_GOOGLE_TOKENINFO_URL = "https://oauth2.googleapis.com/tokeninfo"
_STATE_TTL = timedelta(minutes=10)
_HTTP_TIMEOUT = 15.0


def _utcnow() -> datetime:
    return datetime.now(UTC)


def _require_enabled(settings: Settings) -> None:
    """Raise 503 when Google credentials are not configured."""
    if not settings.google.enabled:
        raise DependencyError(
            message=(
                "Google sign-in is not configured on this server "
                "(GOOGLE__CLIENT_ID/CLIENT_SECRET/REDIRECT_URI unset)"
            )
        )


def build_authorization_url(settings: Settings, *, next_path: str = "/") -> str:
    """Build the Google authorization URL with a signed state token.

    Args:
        settings: Validated app settings (Google must be enabled).
        next_path: Same-origin post-login destination embedded in state.

    Raises:
        DependencyError: If Google OAuth is not configured.
        AuthenticationError: If ``next_path`` is not a safe same-origin path.
    """
    _require_enabled(settings)
    clean_next = (next_path or "/").strip() or "/"
    if not clean_next.startswith("/") or clean_next.startswith("//"):
        raise AuthenticationError(message="Invalid post-login destination")
    now = _utcnow()
    state = jwt.encode(
        {
            "type": "oauth_state",
            "nonce": secrets.token_hex(16),
            "next": clean_next,
            "iat": now,
            "exp": now + _STATE_TTL,
        },
        settings.auth.jwt_secret.get_secret_value(),
        algorithm=settings.auth.algorithm.value,
    )
    params = httpx.QueryParams(
        {
            "client_id": settings.google.client_id or "",
            "redirect_uri": settings.google.redirect_uri or "",
            "response_type": "code",
            "scope": "openid email profile",
            "state": state,
            "access_type": "online",
            "prompt": "select_account",
        }
    )
    return f"{_GOOGLE_AUTH_URL}?{params}"


def validate_state(settings: Settings, *, state: str) -> str:
    """Validate the OAuth ``state`` token and return the ``next`` path.

    Raises:
        AuthenticationError: If state is missing, forged, expired, or wrong-typed.
    """
    if not state:
        raise AuthenticationError(message="Missing OAuth state (CSRF check failed)")
    try:
        payload = decode_token(state, settings.auth)
    except jwt.PyJWTError as exc:
        raise AuthenticationError(
            message="Invalid or expired OAuth state (CSRF check failed)"
        ) from exc
    if payload.get("type") != "oauth_state":
        raise AuthenticationError(message="Invalid OAuth state (CSRF check failed)")
    next_path = str(payload.get("next", "/") or "/")
    if not next_path.startswith("/") or next_path.startswith("//"):
        raise AuthenticationError(message="Invalid post-login destination")
    return next_path


async def _exchange_code(
    *, code: str, redirect_uri: str, client_id: str, client_secret: str
) -> dict[str, Any]:
    """Exchange an authorization code for Google tokens (network I/O)."""
    async with httpx.AsyncClient(timeout=_HTTP_TIMEOUT) as client:
        response = await client.post(
            _GOOGLE_TOKEN_URL,
            data={
                "code": code,
                "client_id": client_id,
                "client_secret": client_secret,
                "redirect_uri": redirect_uri,
                "grant_type": "authorization_code",
            },
        )
    if response.status_code != 200:
        logger.warning("google token exchange failed", extra={"status": response.status_code})
        raise AuthenticationError(message="Google authorization failed; try again")
    data: dict[str, Any] = response.json()
    if not data.get("id_token"):
        raise AuthenticationError(message="Google authorization failed; try again")
    return data


async def _fetch_tokeninfo(*, id_token: str) -> dict[str, Any]:
    """Validate an ID token via Google tokeninfo (network I/O)."""
    async with httpx.AsyncClient(timeout=_HTTP_TIMEOUT) as client:
        response = await client.get(_GOOGLE_TOKENINFO_URL, params={"id_token": id_token})
    if response.status_code != 200:
        logger.warning("google tokeninfo rejected", extra={"status": response.status_code})
        raise AuthenticationError(message="Google identity verification failed")
    data: dict[str, Any] = response.json()
    return data


def verify_tokeninfo(settings: Settings, *, tokeninfo: dict[str, Any]) -> tuple[str, str, str]:
    """Verify tokeninfo claims against our client ID.

    Args:
        settings: Validated app settings.
        tokeninfo: Google tokeninfo response body.

    Returns:
        ``(google_sub, email, name)`` for a verified account.

    Raises:
        AuthenticationError: On audience mismatch, expiry, or unverified email.
    """
    expected_aud = settings.google.client_id or ""
    if not expected_aud or tokeninfo.get("aud") != expected_aud:
        raise AuthenticationError(message="Google identity verification failed")
    try:
        if int(tokeninfo.get("exp", 0)) <= int(_utcnow().timestamp()):
            raise AuthenticationError(message="Google identity verification failed")
    except (TypeError, ValueError) as exc:
        raise AuthenticationError(message="Google identity verification failed") from exc
    email = str(tokeninfo.get("email", "") or "").strip().lower()
    sub = str(tokeninfo.get("sub", "") or "").strip()
    if not email or not sub or str(tokeninfo.get("email_verified", "")) != "true":
        raise AuthenticationError(
            message="Google account email is not verified; use another account"
        )
    name = str(tokeninfo.get("name", "") or "").strip() or email.split("@")[0]
    return sub, email, name


__all__ = [
    "build_authorization_url",
    "validate_state",
    "verify_tokeninfo",
]
