"""Unit tests for argon2 password hashing and JWT issuance."""

from __future__ import annotations

import uuid

import pytest

from app.core.security import (
    create_access_token,
    create_refresh_token,
    decode_token,
    hash_password,
    verify_password,
)
from app.core.settings import Settings


def test_hash_and_verify_password_roundtrip(test_settings: Settings) -> None:
    """A freshly hashed password must verify; a wrong one must not."""
    settings = test_settings
    digest = hash_password("correct-horse-123", settings.auth)
    assert digest != "correct-horse-123"
    assert verify_password("correct-horse-123", digest, settings.auth) is True
    assert verify_password("wrong-password", digest, settings.auth) is False


def test_verify_password_rejects_garbage_hash(test_settings: Settings) -> None:
    """Corrupt hashes must return False, never raise."""
    settings = test_settings
    assert verify_password("anything", "not-a-valid-hash", settings.auth) is False


def test_access_token_roundtrip(test_settings: Settings) -> None:
    """Access tokens decode with type=access and matching subject."""
    settings = test_settings
    user_id = uuid.uuid4()
    token, jti = create_access_token(user_id=user_id, auth_cfg=settings.auth)
    assert token and jti
    payload = decode_token(token, settings.auth)
    assert payload["sub"] == str(user_id)
    assert payload["type"] == "access"
    assert payload["jti"] == jti


def test_refresh_token_carries_family(test_settings: Settings) -> None:
    """Refresh tokens carry a stable family across rotation chains."""
    settings = test_settings
    user_id = uuid.uuid4()
    token, _, family = create_refresh_token(user_id=user_id, family=None, auth_cfg=settings.auth)
    payload = decode_token(token, settings.auth)
    assert payload["type"] == "refresh"
    assert payload["family"] == family


def test_decode_rejects_tampered_token(test_settings: Settings) -> None:
    """Tampered tokens must raise, never decode silently."""
    import jwt as pyjwt

    settings = test_settings
    user_id = uuid.uuid4()
    token, _ = create_access_token(user_id=user_id, auth_cfg=settings.auth)
    with pytest.raises(pyjwt.PyJWTError):
        decode_token(token + "tampered", settings.auth)
