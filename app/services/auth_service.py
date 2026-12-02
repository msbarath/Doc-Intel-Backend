"""Authentication business logic: register, login, refresh rotation, logout."""

from __future__ import annotations

import hashlib
import hmac
import secrets
import uuid
from datetime import UTC, datetime, timedelta

import jwt
from sqlalchemy import delete, desc, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from ..core.exceptions import (
    AuthenticationError,
    ConflictError,
    NotFoundError,
    ValidationError,
)
from ..core.security import (
    create_access_token,
    create_refresh_token,
    decode_token,
    hash_password,
    verify_password,
)
from ..core.settings import Settings
from ..models.password_reset import PasswordResetToken
from ..models.refresh_token import RefreshToken
from ..models.user import User
from ..schemas.auth import TokenPair


def _utcnow() -> datetime:
    return datetime.now(UTC)


def _as_aware(value: datetime) -> datetime:
    """Treat naive datetimes (SQLite round-trip) as UTC for safe comparison."""
    if value.tzinfo is None:
        return value.replace(tzinfo=UTC)
    return value


def refresh_ttl_for(remember_me: bool, settings: Settings) -> timedelta:
    """Resolve the refresh-token lifetime for a login choice.

    Args:
        remember_me: True (persistent login, full TTL) or False (short
            session TTL; the cookie is additionally issued without Max-Age
            so closing the browser ends the session).
        settings: Application settings.

    Returns:
        Refresh-token lifetime.
    """
    if remember_me:
        return timedelta(days=settings.auth.refresh_token_expire_days)
    return timedelta(days=settings.auth.refresh_token_expire_days_session)


async def _issue_pair(
    session: AsyncSession,
    user: User,
    settings: Settings,
    family: str | None = None,
    *,
    user_agent: str | None = None,
    ip_address: str | None = None,
    device_info: str | None = None,
    refresh_ttl: timedelta | None = None,
    remember_me: bool = True,
) -> TokenPair:
    """Persist a refresh token and return an access+refresh pair.

    The chosen lifetime is embedded in the refresh JWT ``remember`` claim
    so rotation can preserve it and the cookie layer can mirror it.
    """
    lifetime = refresh_ttl or timedelta(days=settings.auth.refresh_token_expire_days)
    access_token, _ = create_access_token(user_id=user.id, auth_cfg=settings.auth)
    refresh_token, jti, resolved_family = create_refresh_token(
        user_id=user.id,
        family=family,
        auth_cfg=settings.auth,
        expires_in=lifetime,
        remember_me=remember_me,
    )
    expires_at = _utcnow() + lifetime
    session.add(
        RefreshToken(
            user_id=user.id,
            jti=jti,
            family=resolved_family,
            expires_at=expires_at,
            user_agent=(user_agent or "")[:512] or None,
            ip_address=(ip_address or "")[:45] or None,
            device_info=(device_info or "")[:256] or None,
        )
    )
    await session.flush()
    return TokenPair(access_token=access_token, refresh_token=refresh_token)


async def register_user(
    session: AsyncSession,
    settings: Settings,
    *,
    email: str,
    name: str,
    password: str,
    user_agent: str | None = None,
    ip_address: str | None = None,
    device_info: str | None = None,
    remember_me: bool = False,
) -> tuple[User, TokenPair]:
    """Register a new user and issue the first token pair.

    Args:
        remember_me: Persistent login (full TTL + persistent cookie) when
            True; short session TTL + session cookie when False.

    Raises:
        ConflictError: If the email is already registered.
        ValidationError: If the display name is blank after trimming.
    """
    normalized = email.strip().lower()
    clean_name = name.strip()
    if not clean_name:
        raise ValidationError(message="Display name must not be blank")
    existing = await session.execute(select(User).where(User.email == normalized))
    if existing.scalar_one_or_none() is not None:
        raise ConflictError(message="Email is already registered")
    now = _utcnow()
    user = User(
        email=normalized,
        name=clean_name,
        password_hash=hash_password(password, settings.auth),
        is_active=True,
        is_admin=False,
        last_login=now,
    )
    session.add(user)
    try:
        await session.flush()
    except IntegrityError as exc:
        raise ConflictError(message="Email is already registered") from exc
    pair = await _issue_pair(
        session,
        user,
        settings,
        user_agent=user_agent,
        ip_address=ip_address,
        device_info=device_info,
        refresh_ttl=refresh_ttl_for(remember_me, settings),
        remember_me=remember_me,
    )
    return user, pair


async def authenticate_user(
    session: AsyncSession,
    settings: Settings,
    *,
    email: str,
    password: str,
    user_agent: str | None = None,
    ip_address: str | None = None,
    device_info: str | None = None,
    remember_me: bool = False,
) -> tuple[User, TokenPair]:
    """Validate credentials and issue a fresh token pair.

    Args:
        remember_me: Persistent login (full TTL + persistent cookie) when
            True; short session TTL + session cookie when False.

    Raises:
        AuthenticationError: If credentials are invalid or user inactive.
    """
    normalized = email.strip().lower()
    result = await session.execute(select(User).where(User.email == normalized))
    user = result.scalar_one_or_none()
    if user is None or not verify_password(password, user.password_hash, settings.auth):
        raise AuthenticationError(message="Invalid email or password")
    if not user.is_active:
        raise AuthenticationError(message="User account is inactive")
    user.last_login = _utcnow()
    pair = await _issue_pair(
        session,
        user,
        settings,
        user_agent=user_agent,
        ip_address=ip_address,
        device_info=device_info,
        refresh_ttl=refresh_ttl_for(remember_me, settings),
        remember_me=remember_me,
    )
    return user, pair


#: Seconds after a legitimate rotation during which replaying the replaced
#: token is treated as an innocent race (second tab, double-mount) rather
#: than theft. The replay continues the rotation from the replacement;
#: anything older, or anything without a recorded replacement, still kills
#: the family. Expired tokens never qualify (that would extend sessions
#: beyond their TTL by replaying dead tokens).
REUSE_GRACE_SECONDS = 30


async def _grace_successor(
    session: AsyncSession, stored: RefreshToken, *, user_id: uuid.UUID
) -> RefreshToken | None:
    """Return the live replacement for a recently-rotated token, if any.

    Args:
        session: Transaction-scoped async session.
        stored: Revoked (rotated, not expired) token row being replayed.
        user_id: Owner from the presented JWT (must match the replacement).

    Returns:
        The unrevoked, unexpired replacement row, or None when the replay
        does not qualify for the grace window.
    """
    if stored.revoked_at is None or not stored.replaced_by:
        return None
    age = (_utcnow() - _as_aware(stored.revoked_at)).total_seconds()
    if age < 0 or age > REUSE_GRACE_SECONDS:
        return None
    result = await session.execute(
        select(RefreshToken).where(RefreshToken.jti == stored.replaced_by)
    )
    successor = result.scalar_one_or_none()
    if (
        successor is None
        or successor.user_id != user_id
        or successor.revoked_at is not None
        or _as_aware(successor.expires_at) <= _utcnow()
    ):
        return None
    return successor


async def rotate_refresh_token(
    session: AsyncSession,
    settings: Settings,
    *,
    refresh_token: str,
    user_agent: str | None = None,
    ip_address: str | None = None,
    device_info: str | None = None,
) -> tuple[User, TokenPair]:
    """Rotate a refresh token, revoking the presented one.

    Raises:
        AuthenticationError: If the token is invalid, expired, revoked,
            or has no matching stored record.
    """
    try:
        payload = decode_token(refresh_token, settings.auth)
    except jwt.PyJWTError as exc:
        raise AuthenticationError(message="Invalid or expired refresh token") from exc
    if payload.get("type") != "refresh":
        raise AuthenticationError(message="Invalid token type for refresh")
    jti = str(payload.get("jti", ""))
    family = str(payload.get("family", ""))
    try:
        user_id = uuid.UUID(str(payload.get("sub")))
    except (ValueError, TypeError) as exc:
        raise AuthenticationError(message="Invalid token subject") from exc
    result = await session.execute(select(RefreshToken).where(RefreshToken.jti == jti))
    stored = result.scalar_one_or_none()
    if stored is None or stored.user_id != user_id:
        raise AuthenticationError(message="Refresh token not recognized")
    if stored.revoked_at is not None or _as_aware(stored.expires_at) <= _utcnow():
        # Concurrent legitimate use (second tab, StrictMode double-mount, boot
        # double-fire) replays an already-rotated cookie within milliseconds.
        # Grant a short grace window: if this row was rotated (not expired)
        # moments ago and names its replacement, continue the rotation from
        # the replacement instead of treating it as theft. Without this, the
        # loser of any innocent race murders the winner's fresh token and the
        # user is logged out of every feature at once.
        graced = False
        if stored.revoked_at is not None and _as_aware(stored.expires_at) > _utcnow():
            successor = await _grace_successor(session, stored, user_id=user_id)
            if successor is not None:
                import logging as _logging

                _logging.getLogger(__name__).info(
                    "refresh replay inside grace window; continuing from replacement",
                    extra={"jti": jti},
                )
                stored = successor
                graced = True
        if not graced:
            # Reuse of a rotated/revoked token signals possible theft: revoke the
            # entire family best-effort so stolen siblings cannot be replayed.
            # NOTE: this commits before raising. get_db rolls back on ANY
            # exception, which would silently undo the revocations and leave
            # a stolen family alive. The request itself still fails (401), so
            # there is nothing else in this transaction worth preserving.
            family_to_kill = stored.family or family
            if family_to_kill:
                import logging as _logging

                try:
                    fam_result = await session.execute(
                        select(RefreshToken).where(
                            RefreshToken.family == family_to_kill,
                            RefreshToken.revoked_at.is_(None),
                        )
                    )
                    for sibling in fam_result.scalars().all():
                        sibling.revoked_at = _utcnow()
                    await session.flush()
                    await session.commit()
                except Exception as exc:
                    _logging.getLogger(__name__).warning(
                        "Refresh family revocation failed", exc_info=exc
                    )
                    await session.rollback()
            raise AuthenticationError(message="Refresh token is no longer valid")
    user_result = await session.execute(select(User).where(User.id == user_id))
    user = user_result.scalar_one_or_none()
    if user is None or not user.is_active:
        raise AuthenticationError(message="User not found or inactive")
    stored.revoked_at = _utcnow()
    # Preserve the session class chosen at login: Remember-Me sessions keep
    # the full TTL (+ persistent cookie); unchecked sessions keep the short
    # TTL (+ session cookie). Legacy tokens without the claim default to
    # persistent so pre-feature sessions keep their behavior.
    remember_me = payload.get("remember", True)
    remember_me = remember_me if isinstance(remember_me, bool) else True
    pair = await _issue_pair(
        session,
        user,
        settings,
        family=family or stored.family,
        user_agent=user_agent,
        ip_address=ip_address,
        device_info=device_info,
        refresh_ttl=refresh_ttl_for(remember_me, settings),
        remember_me=remember_me,
    )
    # Link rotation chain for audit.
    try:
        new_payload = decode_token(pair.refresh_token, settings.auth)
        stored.replaced_by = str(new_payload.get("jti", ""))
    except jwt.PyJWTError:
        stored.replaced_by = None
    await session.flush()
    return user, pair


async def revoke_refresh_token(
    session: AsyncSession, *, refresh_token: str, settings: Settings
) -> None:
    """Revoke a single refresh token; unknown tokens are ignored."""
    try:
        payload = decode_token(refresh_token, settings.auth)
    except jwt.PyJWTError:
        return
    jti = str(payload.get("jti", ""))
    result = await session.execute(select(RefreshToken).where(RefreshToken.jti == jti))
    stored = result.scalar_one_or_none()
    if stored is not None and stored.revoked_at is None:
        stored.revoked_at = _utcnow()
        await session.flush()


def hash_reset_token(raw_token: str) -> str:
    """Hash a raw reset token for storage (SHA-256 hex, never reversible)."""
    return hashlib.sha256(raw_token.encode("utf-8")).hexdigest()


async def revoke_all_refresh_tokens(session: AsyncSession, *, user_id: uuid.UUID) -> int:
    """Revoke every active refresh token for ``user_id`` (password events).

    Args:
        session: Transaction-scoped async session.
        user_id: Owner whose sessions are revoked.

    Returns:
        Number of tokens revoked.
    """
    result = await session.execute(
        select(RefreshToken).where(
            RefreshToken.user_id == user_id,
            RefreshToken.revoked_at.is_(None),
        )
    )
    tokens = result.scalars().all()
    now = _utcnow()
    for token in tokens:
        token.revoked_at = now
    await session.flush()
    return len(tokens)


async def request_password_reset(
    session: AsyncSession, settings: Settings, *, email: str
) -> tuple[User, str] | None:
    """Create a single-use reset token for ``email`` (hash-only storage).

    Previous outstanding tokens for the user are revoked (deleted) so only
    the newest link works. Returns None for unknown emails so callers can
    respond identically (no account enumeration).

    Args:
        session: Transaction-scoped async session.
        settings: Application settings (reset TTL).
        email: Raw email address from the request.

    Returns:
        ``(user, raw_token)`` for delivery, or None when unknown/inactive.
    """
    normalized = email.strip().lower()
    result = await session.execute(select(User).where(User.email == normalized))
    user = result.scalar_one_or_none()
    if user is None or not user.is_active:
        return None
    await session.execute(delete(PasswordResetToken).where(PasswordResetToken.user_id == user.id))
    raw_token = secrets.token_urlsafe(32)
    session.add(
        PasswordResetToken(
            user_id=user.id,
            token_hash=hash_reset_token(raw_token),
            expires_at=_utcnow() + timedelta(minutes=settings.auth.password_reset_expire_minutes),
        )
    )
    await session.flush()
    return user, raw_token


async def consume_password_reset(
    session: AsyncSession,
    settings: Settings,
    *,
    raw_token: str,
    new_password: str,
) -> User:
    """Validate a reset token and set the new password (single-use).

    On success the token is marked used and every refresh session of the
    user is revoked, forcing re-authentication everywhere.

    Raises:
        AuthenticationError: If the token is unknown, expired, or used.
    """
    candidate = hash_reset_token(raw_token)
    result = await session.execute(
        select(PasswordResetToken).where(PasswordResetToken.token_hash == candidate)
    )
    stored = result.scalar_one_or_none()
    if stored is None or not hmac.compare_digest(stored.token_hash, candidate):
        raise AuthenticationError(message="Invalid or expired reset token")
    if stored.used_at is not None or _as_aware(stored.expires_at) <= _utcnow():
        raise AuthenticationError(message="Invalid or expired reset token")
    user_result = await session.execute(select(User).where(User.id == stored.user_id))
    user = user_result.scalar_one_or_none()
    if user is None or not user.is_active:
        raise AuthenticationError(message="Invalid or expired reset token")
    stored.used_at = _utcnow()
    user.password_hash = hash_password(new_password, settings.auth)
    await revoke_all_refresh_tokens(session, user_id=user.id)
    await session.flush()
    return user


async def change_password(
    session: AsyncSession,
    settings: Settings,
    *,
    user: User,
    current_password: str,
    new_password: str,
) -> None:
    """Change ``user``'s password after verifying the current one.

    Revokes every refresh session (including the caller's): the frontend
    signs out locally and asks for fresh credentials.

    Raises:
        AuthenticationError: If the current password is wrong.
    """
    if not verify_password(current_password, user.password_hash, settings.auth):
        raise AuthenticationError(message="Current password is incorrect")
    user.password_hash = hash_password(new_password, settings.auth)
    await revoke_all_refresh_tokens(session, user_id=user.id)
    await session.flush()


async def find_or_create_oauth_user(
    session: AsyncSession,
    settings: Settings,
    *,
    google_sub: str,
    email: str,
    name: str,
    avatar_url: str | None = None,
) -> tuple[User, bool]:
    """Find or create a user for a verified Google identity.

    Lookup order: ``google_sub`` first, then verified ``email`` (links the
    Google subject to the existing account). New accounts get an unusable
    random password hash — the owner can set a real password later via the
    password-reset flow, which proves email control.

    Args:
        session: Transaction-scoped async session.
        settings: Application settings (argon2 params).
        google_sub: Google ``sub`` claim (stable account ID).
        email: Verified Google email (lowercased).
        name: Display name from Google (falls back to the email local part).
        avatar_url: Google profile picture URL, if provided.

    Returns:
        ``(user, created)`` where ``created`` is True for new accounts.
    """
    result = await session.execute(select(User).where(User.google_sub == google_sub))
    user = result.scalar_one_or_none()
    if user is not None:
        if not user.is_active:
            raise AuthenticationError(message="User account is inactive")
        user.last_login = _utcnow()
        await session.flush()
        return user, False
    normalized = email.strip().lower()
    email_result = await session.execute(select(User).where(User.email == normalized))
    user = email_result.scalar_one_or_none()
    if user is not None:
        if not user.is_active:
            raise AuthenticationError(message="User account is inactive")
        user.google_sub = google_sub
        if avatar_url and not user.avatar_url:
            user.avatar_url = avatar_url[:512]
        user.last_login = _utcnow()
        try:
            await session.flush()
        except IntegrityError as exc:
            raise ConflictError(message="Google account is already linked to another user") from exc
        return user, False
    clean_name = name.strip() or normalized.split("@")[0]
    user = User(
        email=normalized,
        name=clean_name[:200],
        password_hash=hash_password(secrets.token_hex(32), settings.auth),
        is_active=True,
        is_admin=False,
        last_login=_utcnow(),
        avatar_url=(avatar_url[:512] if avatar_url else None),
        google_sub=google_sub,
    )
    session.add(user)
    try:
        await session.flush()
    except IntegrityError as exc:
        raise ConflictError(message="Email is already registered") from exc
    return user, True


async def list_sessions(session: AsyncSession, *, user: User) -> list[RefreshToken]:
    """List ``user``'s refresh-token sessions, newest first (incl. revoked)."""
    result = await session.execute(
        select(RefreshToken)
        .where(RefreshToken.user_id == user.id)
        .order_by(desc(RefreshToken.created_at), desc(RefreshToken.id))
    )
    return list(result.scalars().all())


async def revoke_session(session: AsyncSession, *, user: User, session_id: uuid.UUID) -> None:
    """Revoke one of ``user``'s sessions (404 when unknown or not owned)."""
    result = await session.execute(
        select(RefreshToken).where(
            RefreshToken.id == session_id,
            RefreshToken.user_id == user.id,
        )
    )
    stored = result.scalar_one_or_none()
    if stored is None:
        raise NotFoundError(message="Session not found")
    if stored.revoked_at is None:
        stored.revoked_at = _utcnow()
        await session.flush()


async def revoke_other_sessions(
    session: AsyncSession, *, user: User, except_jti: str | None
) -> int:
    """Revoke all of ``user``'s sessions except ``except_jti`` (sign-out-others).

    Args:
        session: Transaction-scoped async session.
        user: Owner scope.
        except_jti: Refresh-token jti to keep (from the caller's cookie);
            None revokes everything.

    Returns:
        Number of sessions revoked.
    """
    result = await session.execute(
        select(RefreshToken).where(
            RefreshToken.user_id == user.id,
            RefreshToken.revoked_at.is_(None),
        )
    )
    now = _utcnow()
    revoked = 0
    for token in result.scalars().all():
        if except_jti is not None and token.jti == except_jti:
            continue
        token.revoked_at = now
        revoked += 1
    await session.flush()
    return revoked


__all__ = [
    "change_password",
    "consume_password_reset",
    "find_or_create_oauth_user",
    "hash_reset_token",
    "list_sessions",
    "refresh_ttl_for",
    "register_user",
    "authenticate_user",
    "request_password_reset",
    "revoke_all_refresh_tokens",
    "revoke_other_sessions",
    "revoke_refresh_token",
    "revoke_session",
    "rotate_refresh_token",
]
