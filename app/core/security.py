"""Password hashing (argon2) and JWT issuance/verification for Phase 1."""

from __future__ import annotations

import secrets
import uuid
from datetime import UTC, datetime, timedelta
from typing import Any, Literal

import jwt
from argon2 import PasswordHasher
from argon2.exceptions import InvalidHash, VerifyMismatchError

from .settings import AuthConfig

TokenType = Literal["access", "refresh"]

_phasher: PasswordHasher | None = None
_phasher_params: tuple[int, int, int] | None = None


def _get_hasher(auth_cfg: AuthConfig) -> PasswordHasher:
    """Return a process-wide argon2 hasher configured from settings."""
    global _phasher, _phasher_params
    params = (
        auth_cfg.argon2_time_cost,
        auth_cfg.argon2_memory_cost_kib,
        auth_cfg.argon2_parallelism,
    )
    if _phasher is None or _phasher_params != params:
        _phasher = PasswordHasher(
            time_cost=auth_cfg.argon2_time_cost,
            memory_cost=auth_cfg.argon2_memory_cost_kib,
            parallelism=auth_cfg.argon2_parallelism,
        )
        _phasher_params = params
    return _phasher


def hash_password(password: str, auth_cfg: AuthConfig) -> str:
    """Hash a raw password with argon2id.

    Args:
        password: Raw user password (8-128 chars, validated by schema).
        auth_cfg: Auth settings carrying argon2 cost parameters.

    Returns:
        Encoded argon2 hash for storage.
    """
    return _get_hasher(auth_cfg).hash(password)


def verify_password(password: str, password_hash: str, auth_cfg: AuthConfig) -> bool:
    """Verify a raw password against a stored argon2 hash without raising."""
    import logging

    try:
        return _get_hasher(auth_cfg).verify(password_hash, password)
    except (VerifyMismatchError, InvalidHash):
        return False
    except Exception as exc:
        logging.getLogger(__name__).warning("argon2 verify failed unexpectedly", exc_info=exc)
        return False


def _base_claims(
    *,
    subject: str,
    token_type: TokenType,
    expires: datetime,
    jti: str,
    family: str | None = None,
) -> dict[str, Any]:
    """Build the minimal JWT claim set for access/refresh tokens.

    Args:
        subject: User UUID string (sub).
        token_type: "access" or "refresh" discriminator.
        expires: Absolute expiry (exp); iat is set to now (UTC).
        jti: Unique token ID for rotation tracking.
        family: Refresh-token family ID (refresh tokens only).

    Returns:
        Claim dict ready for jwt.encode.
    """
    claims: dict[str, Any] = {
        "sub": subject,
        "type": token_type,
        "exp": expires,
        "iat": datetime.now(UTC),
        "jti": jti,
    }
    if family is not None:
        claims["family"] = family
    return claims


def create_access_token(*, user_id: uuid.UUID, auth_cfg: AuthConfig) -> tuple[str, str]:
    """Create a short-lived access JWT.

    Returns:
        Tuple of (token, jti).
    """
    jti = secrets.token_hex(16)
    expires = datetime.now(UTC) + timedelta(minutes=auth_cfg.access_token_expire_minutes)
    payload = _base_claims(subject=str(user_id), token_type="access", expires=expires, jti=jti)  # noqa: S106 - JWT type claim, not a password
    token = jwt.encode(
        payload,
        auth_cfg.jwt_secret.get_secret_value(),
        algorithm=auth_cfg.algorithm.value,
    )
    return token, jti


def create_refresh_token(
    *,
    user_id: uuid.UUID,
    family: str | None,
    auth_cfg: AuthConfig,
    expires_in: timedelta | None = None,
    remember_me: bool = True,
) -> tuple[str, str, str]:
    """Create a rotating refresh JWT bound to a token family.

    Args:
        user_id: Owner UUID (sub claim).
        family: Rotation family ID (a new one is minted when None).
        auth_cfg: Auth settings carrying the default (Remember-Me) TTL.
        expires_in: Lifetime override for Remember-Me unchecked sessions;
            defaults to ``refresh_token_expire_days``.
        remember_me: Embedded as the ``remember`` claim so rotation preserves
            the session class and the cookie layer can mirror it.

    Returns:
        Tuple of (token, jti, family).
    """
    jti = secrets.token_hex(16)
    resolved_family = family or secrets.token_hex(16)
    lifetime = expires_in or timedelta(days=auth_cfg.refresh_token_expire_days)
    expires = datetime.now(UTC) + lifetime
    payload = _base_claims(
        subject=str(user_id),
        token_type="refresh",  # noqa: S106 - JWT type claim, not a password
        expires=expires,
        jti=jti,
        family=resolved_family,
    )
    payload["remember"] = bool(remember_me)
    token = jwt.encode(
        payload,
        auth_cfg.jwt_secret.get_secret_value(),
        algorithm=auth_cfg.algorithm.value,
    )
    return token, jti, resolved_family


def decode_token(token: str, auth_cfg: AuthConfig) -> dict[str, Any]:
    """Decode and verify a JWT signature and expiry.

    Raises:
        jwt.PyJWTError: If the token is invalid or expired.
    """
    payload: dict[str, Any] = jwt.decode(
        token,
        auth_cfg.jwt_secret.get_secret_value(),
        algorithms=[auth_cfg.algorithm.value],
    )
    return payload


__all__ = [
    "TokenType",
    "hash_password",
    "verify_password",
    "create_access_token",
    "create_refresh_token",
    "decode_token",
]
