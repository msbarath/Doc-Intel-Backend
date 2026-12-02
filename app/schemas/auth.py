"""Pydantic contracts for Phase 1 authentication."""

from __future__ import annotations

import uuid
from datetime import datetime

from pydantic import BaseModel, ConfigDict, EmailStr, Field, field_validator


def _check_password_complexity(value: str) -> str:
    """Require at least one letter and one digit to block trivial passwords."""
    if not any(c.isalpha() for c in value) or not any(c.isdigit() for c in value):
        raise ValueError("Password must contain at least one letter and one digit")
    return value


class RegisterRequest(BaseModel):
    """User registration payload."""

    model_config = ConfigDict(extra="forbid")

    email: EmailStr = Field(..., description="Unique user email address.")
    name: str = Field(..., min_length=1, max_length=200, description="Display name.")
    password: str = Field(..., min_length=8, max_length=128, description="Raw password.")
    remember_me: bool = Field(
        default=False,
        description=(
            "Persistent login when true (full refresh TTL + persistent "
            "cookie); short session TTL + session cookie when false."
        ),
    )

    @field_validator("password")
    @classmethod
    def _require_complexity(cls, v: str) -> str:
        """Require at least one letter and one digit to block trivial passwords."""
        return _check_password_complexity(v)


class LoginRequest(BaseModel):
    """User login payload."""

    model_config = ConfigDict(extra="forbid")

    email: EmailStr = Field(..., description="Registered email address.")
    password: str = Field(..., min_length=1, max_length=128, description="Raw password.")
    remember_me: bool = Field(
        default=False,
        description=(
            "Persistent login when true (full refresh TTL + persistent "
            "cookie); short session TTL + session cookie when false."
        ),
    )


class RefreshRequest(BaseModel):
    """Refresh-token rotation payload.

    The browser flow sends no body: the httpOnly refresh cookie carries the
    token automatically. The JSON field remains for non-browser API clients.
    """

    model_config = ConfigDict(extra="forbid")

    refresh_token: str | None = Field(
        default=None, min_length=1, description="Opaque refresh JWT (non-browser clients)."
    )


class TokenPair(BaseModel):
    """Access + refresh token pair (service layer; transport strips refresh to a cookie)."""

    model_config = ConfigDict(extra="forbid")

    access_token: str = Field(..., description="Short-lived JWT access token.")
    refresh_token: str = Field(..., description="Rotating refresh JWT.")
    token_type: str = Field(default="bearer", description="OAuth2 token type.")


class TokenResponse(BaseModel):
    """Browser-facing auth response: access token only.

    The refresh JWT is delivered exclusively as an httpOnly cookie
    (``Set-Cookie``) so page JavaScript can never read or persist it.
    """

    model_config = ConfigDict(extra="forbid")

    access_token: str = Field(..., description="Short-lived JWT access token.")
    token_type: str = Field(default="bearer", description="OAuth2 token type.")


class ForgotPasswordRequest(BaseModel):
    """Password-reset request payload (response is enumeration-safe)."""

    model_config = ConfigDict(extra="forbid")

    email: EmailStr = Field(..., description="Account email address.")


class ForgotPasswordResponse(BaseModel):
    """Enumeration-safe reset response (identical for known/unknown emails)."""

    model_config = ConfigDict(extra="forbid")

    status: str = Field(default="ok", description="Always 'ok' when delivery exists.")
    delivery: str = Field(
        ...,
        description="'email' when a real message was sent, 'dev-inbox' when the "
        "reset artifact was recorded in the server development inbox (no "
        "external email is ever claimed in that case).",
    )
    detail: str = Field(..., description="Human-readable delivery explanation.")


class ResetPasswordRequest(BaseModel):
    """Password-reset completion payload (single-use token)."""

    model_config = ConfigDict(extra="forbid")

    token: str = Field(..., min_length=16, max_length=256, description="Raw reset token.")
    new_password: str = Field(
        ..., min_length=8, max_length=128, description="Replacement password."
    )

    @field_validator("new_password")
    @classmethod
    def _require_complexity(cls, v: str) -> str:
        """Apply the same complexity rule as registration."""
        return _check_password_complexity(v)


class ChangePasswordRequest(BaseModel):
    """Authenticated password-change payload."""

    model_config = ConfigDict(extra="forbid")

    current_password: str = Field(
        ..., min_length=1, max_length=128, description="Current password."
    )
    new_password: str = Field(
        ..., min_length=8, max_length=128, description="Replacement password."
    )

    @field_validator("new_password")
    @classmethod
    def _require_complexity(cls, v: str) -> str:
        """Apply the same complexity rule as registration."""
        return _check_password_complexity(v)


class SessionRead(BaseModel):
    """One refresh-token session (no token material, ever)."""

    model_config = ConfigDict(from_attributes=True, extra="forbid")

    id: uuid.UUID = Field(..., description="Session UUID.")
    created_at: datetime = Field(..., description="Session creation timestamp (UTC).")
    expires_at: datetime = Field(..., description="Refresh-token expiry (UTC).")
    revoked_at: datetime | None = Field(
        default=None, description="Revocation timestamp, if revoked."
    )
    is_current: bool = Field(default=False, description="True for the session behind this request.")
    ip_address: str | None = Field(default=None, description="Last-seen IP, if recorded.")
    user_agent: str | None = Field(
        default=None, description="User agent recorded at issuance, if any."
    )


class SessionList(BaseModel):
    """The caller's sessions, newest first."""

    model_config = ConfigDict(extra="forbid")

    items: list[SessionRead] = Field(..., description="Sessions, newest first.")


class OAuthStatusResponse(BaseModel):
    """Public OAuth provider availability (configuration only, no secrets)."""

    model_config = ConfigDict(extra="forbid")

    google_enabled: bool = Field(
        ..., description="True when Google sign-in is configured on the server."
    )


class GoogleAuthUrlResponse(BaseModel):
    """Google authorization URL for the frontend redirect."""

    model_config = ConfigDict(extra="forbid")

    authorization_url: str = Field(..., description="Google consent URL.")


class UserRead(BaseModel):
    """Public user representation."""

    model_config = ConfigDict(from_attributes=True, extra="forbid")

    id: uuid.UUID = Field(..., description="User UUID.")
    email: EmailStr = Field(..., description="User email.")
    name: str = Field(..., description="Display name.")
    is_active: bool = Field(..., description="Whether the account is active.")
    is_admin: bool = Field(..., description="Whether the account has admin rights.")
    created_at: datetime = Field(..., description="Account creation timestamp.")
    last_login: datetime | None = Field(
        default=None, description="Last successful login (UTC), if ever."
    )


__all__ = [
    "ChangePasswordRequest",
    "ForgotPasswordRequest",
    "ForgotPasswordResponse",
    "GoogleAuthUrlResponse",
    "LoginRequest",
    "OAuthStatusResponse",
    "RefreshRequest",
    "RegisterRequest",
    "ResetPasswordRequest",
    "SessionList",
    "SessionRead",
    "TokenPair",
    "TokenResponse",
    "UserRead",
]
