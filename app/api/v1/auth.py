"""Authentication router: register, login, refresh, logout, profile.

Transport: the refresh JWT lives ONLY in an httpOnly cookie (`Set-Cookie`
on register/login/refresh, cleared on logout). JSON bodies never carry it
for browsers; the optional body field remains for non-browser API clients.
Access tokens stay short-lived in frontend memory (Authorization header).
"""

from __future__ import annotations

import logging
import uuid
from typing import Annotated, TypedDict

import jwt
from fastapi import APIRouter, Depends, Query, Request, Response, status
from fastapi.responses import RedirectResponse
from sqlalchemy.ext.asyncio import AsyncSession

from ...core.cookies import (
    clear_refresh_cookie,
    cookie_params_for_refresh_token,
    enforce_browser_origin,
    resolve_refresh_token,
    set_refresh_cookie,
)
from ...core.dependencies import get_current_user
from ...core.exceptions import AuthenticationError, DependencyError
from ...core.rate_limit import auth_limit, limiter
from ...core.security import decode_token
from ...core.settings import Settings, get_settings_cached
from ...db.session import get_db
from ...models.user import User
from ...schemas.auth import (
    ChangePasswordRequest,
    ForgotPasswordRequest,
    ForgotPasswordResponse,
    GoogleAuthUrlResponse,
    LoginRequest,
    OAuthStatusResponse,
    RefreshRequest,
    RegisterRequest,
    ResetPasswordRequest,
    SessionList,
    SessionRead,
    TokenResponse,
    UserRead,
)
from ...services.auth_service import (
    _issue_pair,
    authenticate_user,
    change_password,
    consume_password_reset,
    find_or_create_oauth_user,
    list_sessions,
    refresh_ttl_for,
    register_user,
    request_password_reset,
    revoke_other_sessions,
    revoke_refresh_token,
    revoke_session,
    rotate_refresh_token,
)
from ...services.google_oauth import (
    _exchange_code,
    _fetch_tokeninfo,
    build_authorization_url,
    validate_state,
    verify_tokeninfo,
)
from ...services.mail_service import (
    MailDeliveryError,
    get_mail_provider,
)
from .common import meta_response

logger = logging.getLogger(__name__)

auth_router = APIRouter(tags=["Authentication"])


class _AuditKwargs(TypedDict):
    """Audit keyword bundle for auth service calls (never secrets/tokens)."""

    user_agent: str | None
    ip_address: str | None
    device_info: None


def _request_audit(request: Request) -> _AuditKwargs:
    """Extract non-sensitive request audit context (never secrets/tokens).

    The client IP comes from ``request.client.host`` only — uvicorn already
    applies ``X-Forwarded-For`` solely for explicitly trusted proxies (see
    ``run.py``), so reading the raw header here would let untrusted clients
    spoof audit logs and must not happen.
    """
    ip: str | None = request.client.host if request.client is not None else None
    user_agent = request.headers.get("user-agent")
    return _AuditKwargs(
        user_agent=(user_agent or "")[:512] or None,
        ip_address=(ip or "")[:45] or None,
        device_info=None,
    )


@auth_router.post(
    "/register",
    response_model=TokenResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Register a new user",
)
@limiter.limit(auth_limit)
async def auth_register(
    request: Request,
    response: Response,
    payload: RegisterRequest,
    session: Annotated[AsyncSession, Depends(get_db)],
    settings: Annotated[Settings, Depends(get_settings_cached)],
) -> TokenResponse:
    """Register a user; access token in body, refresh token in httpOnly cookie."""
    remember_me = payload.remember_me is True
    user, pair = await register_user(
        session,
        settings,
        email=str(payload.email),
        name=payload.name,
        password=payload.password,
        remember_me=remember_me,
        **_request_audit(request),
    )
    lifetime = refresh_ttl_for(remember_me, settings)
    set_refresh_cookie(
        response,
        pair.refresh_token,
        settings,
        max_age_seconds=int(lifetime.total_seconds()),
        persistent=remember_me,
    )
    logger.info(
        "auth.register",
        extra={"user_id": str(user.id), "remember_me": remember_me},
    )
    return TokenResponse(access_token=pair.access_token)


@auth_router.post("/login", response_model=TokenResponse, summary="Log in with email")
@limiter.limit(auth_limit)
async def auth_login(
    request: Request,
    response: Response,
    payload: LoginRequest,
    session: Annotated[AsyncSession, Depends(get_db)],
    settings: Annotated[Settings, Depends(get_settings_cached)],
) -> TokenResponse:
    """Authenticate credentials; access token in body, refresh in httpOnly cookie.

    Remember Me unchecked (default) issues a short session TTL with a
    browser session cookie (closing the browser ends the session); checked
    issues the full TTL with a persistent cookie. The access token always
    stays short-lived in frontend memory.
    """
    remember_me = payload.remember_me is True
    user, pair = await authenticate_user(
        session,
        settings,
        email=str(payload.email),
        password=payload.password,
        remember_me=remember_me,
        **_request_audit(request),
    )
    lifetime = refresh_ttl_for(remember_me, settings)
    set_refresh_cookie(
        response,
        pair.refresh_token,
        settings,
        max_age_seconds=int(lifetime.total_seconds()),
        persistent=remember_me,
    )
    logger.info(
        "auth.login",
        extra={"user_id": str(user.id), "remember_me": remember_me},
    )
    return TokenResponse(access_token=pair.access_token)


@auth_router.post("/refresh", response_model=TokenResponse, summary="Rotate refresh token")
@limiter.limit("10/minute")
async def auth_refresh(
    request: Request,
    response: Response,
    session: Annotated[AsyncSession, Depends(get_db)],
    settings: Annotated[Settings, Depends(get_settings_cached)],
    payload: RefreshRequest | None = None,
) -> TokenResponse:
    """Rotate via the httpOnly cookie (or JSON body for non-browser clients).

    The presented token is revoked and a new pair issued: fresh access token
    in the body, replacement refresh token in a new cookie (rotation chain
    via ``family``/``replaced_by``).
    """
    enforce_browser_origin(request, settings)
    presented = resolve_refresh_token(request, settings, payload.refresh_token if payload else None)
    if not presented:
        raise AuthenticationError(message="Missing refresh token")
    user, pair = await rotate_refresh_token(
        session, settings, refresh_token=presented, **_request_audit(request)
    )
    # Preserve the session class chosen at login (Remember-Me or short
    # session) by mirroring the new token's embedded lifetime in the cookie.
    max_age_seconds, persistent = cookie_params_for_refresh_token(pair.refresh_token, settings)
    set_refresh_cookie(
        response,
        pair.refresh_token,
        settings,
        max_age_seconds=max_age_seconds,
        persistent=persistent,
    )
    logger.info("auth.refresh", extra={"user_id": str(user.id)})
    return TokenResponse(access_token=pair.access_token)


@auth_router.post("/logout", status_code=status.HTTP_204_NO_CONTENT, summary="Revoke refresh token")
async def auth_logout(
    request: Request,
    response: Response,
    session: Annotated[AsyncSession, Depends(get_db)],
    settings: Annotated[Settings, Depends(get_settings_cached)],
    payload: RefreshRequest | None = None,
) -> Response:
    """Revoke the presented token and expire the cookie; unknown tokens ignored."""
    enforce_browser_origin(request, settings)
    presented = resolve_refresh_token(request, settings, payload.refresh_token if payload else None)
    if presented:
        await revoke_refresh_token(session, refresh_token=presented, settings=settings)
    clear_refresh_cookie(response, settings)
    logger.info("auth.logout")
    response.status_code = status.HTTP_204_NO_CONTENT
    return response


@auth_router.post(
    "/forgot-password",
    response_model=ForgotPasswordResponse,
    summary="Request a password-reset link",
)
@limiter.limit(auth_limit)
async def auth_forgot_password(
    request: Request,
    response: Response,
    payload: ForgotPasswordRequest,
    session: Annotated[AsyncSession, Depends(get_db)],
    settings: Annotated[Settings, Depends(get_settings_cached)],
) -> ForgotPasswordResponse:
    """Create a single-use reset token and deliver it (enumeration-safe).

    The response is identical for known and unknown emails. When mail
    delivery is disabled (``MAIL__PROVIDER=none``) this returns 503 instead
    of pretending an email was sent.
    """
    provider = get_mail_provider(settings)
    if provider is None:
        raise DependencyError(
            message="Password reset is unavailable: mail delivery is not configured"
        )
    found = await request_password_reset(session, settings, email=str(payload.email))
    if found is not None:
        user, raw_token = found
        reset_url = f"{settings.mail.reset_url_base}?token={raw_token}"
        try:
            delivery = await provider.send_password_reset(
                to_email=user.email,
                reset_url=reset_url,
                expires_minutes=settings.auth.password_reset_expire_minutes,
            )
        except MailDeliveryError as exc:
            raise DependencyError(message=str(exc)) from exc
        logger.info("auth.forgot_password", extra={"user_id": str(user.id)})
        channel = delivery.channel
    else:
        channel = settings.mail.provider
    if channel == "smtp":
        detail = "If an account exists with this email, a password-reset email has been sent."
    else:
        detail = (
            "Development mode: if an account exists with this email, the reset "
            "link was recorded in the server development inbox; no external "
            "email was sent."
        )
    delivery_name = "email" if channel == "smtp" else "dev-inbox"
    return ForgotPasswordResponse(delivery=delivery_name, detail=detail)


@auth_router.post(
    "/reset-password",
    response_model=ForgotPasswordResponse,
    summary="Complete a password reset with a single-use token",
)
@limiter.limit(auth_limit)
async def auth_reset_password(
    request: Request,
    response: Response,
    payload: ResetPasswordRequest,
    session: Annotated[AsyncSession, Depends(get_db)],
    settings: Annotated[Settings, Depends(get_settings_cached)],
) -> ForgotPasswordResponse:
    """Consume a reset token, set the new password, revoke all sessions."""
    user = await consume_password_reset(
        session, settings, raw_token=payload.token, new_password=payload.new_password
    )
    logger.info("auth.reset_password", extra={"user_id": str(user.id)})
    return ForgotPasswordResponse(
        delivery="email",
        detail="Password has been reset. Sign in with your new password.",
    )


@auth_router.post(
    "/change-password",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Change password (revokes all sessions)",
)
@limiter.limit(auth_limit)
async def auth_change_password(
    request: Request,
    payload: ChangePasswordRequest,
    response: Response,
    current: Annotated[User, Depends(get_current_user)],
    session: Annotated[AsyncSession, Depends(get_db)],
    settings: Annotated[Settings, Depends(get_settings_cached)],
) -> Response:
    """Verify the current password, set the new one, revoke every session.

    The caller must sign in again afterwards (all refresh tokens revoked).
    """
    await change_password(
        session,
        settings,
        user=current,
        current_password=payload.current_password,
        new_password=payload.new_password,
    )
    clear_refresh_cookie(response, settings)
    logger.info("auth.change_password", extra={"user_id": str(current.id)})
    response.status_code = status.HTTP_204_NO_CONTENT
    return response


@auth_router.get("/sessions", response_model=SessionList, summary="List my sign-in sessions")
async def auth_list_sessions(
    request: Request,
    current: Annotated[User, Depends(get_current_user)],
    session: Annotated[AsyncSession, Depends(get_db)],
    settings: Annotated[Settings, Depends(get_settings_cached)],
) -> SessionList:
    """List the caller's refresh-token sessions, newest first.

    The session behind this request (resolved via the refresh cookie) is
    flagged ``is_current``; non-browser clients see no current flag.
    """
    current_jti: str | None = None
    presented = resolve_refresh_token(request, settings, None)
    if presented:
        try:
            current_jti = str(decode_token(presented, settings.auth).get("jti", ""))
        except jwt.PyJWTError:
            current_jti = None
    records = await list_sessions(session, user=current)
    items = [
        SessionRead(
            id=record.id,
            created_at=record.created_at,
            expires_at=record.expires_at,
            revoked_at=record.revoked_at,
            is_current=current_jti is not None and record.jti == current_jti,
            ip_address=record.ip_address,
            user_agent=record.user_agent,
        )
        for record in records
    ]
    return SessionList(items=items)


@auth_router.delete(
    "/sessions/{session_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Revoke one session",
)
async def auth_revoke_session(
    session_id: uuid.UUID,
    current: Annotated[User, Depends(get_current_user)],
    session: Annotated[AsyncSession, Depends(get_db)],
) -> None:
    """Revoke one of the caller's sessions (404 when unknown or not owned)."""
    await revoke_session(session, user=current, session_id=session_id)


@auth_router.delete(
    "/sessions",
    response_model=dict[str, int],
    summary="Sign out all other sessions",
)
async def auth_revoke_other_sessions(
    request: Request,
    current: Annotated[User, Depends(get_current_user)],
    session: Annotated[AsyncSession, Depends(get_db)],
    settings: Annotated[Settings, Depends(get_settings_cached)],
) -> dict[str, int]:
    """Revoke every session except the one behind this request."""
    except_jti: str | None = None
    presented = resolve_refresh_token(request, settings, None)
    if presented:
        try:
            except_jti = str(decode_token(presented, settings.auth).get("jti", ""))
        except jwt.PyJWTError:
            except_jti = None
    revoked = await revoke_other_sessions(session, user=current, except_jti=except_jti)
    logger.info(
        "auth.revoke_other_sessions",
        extra={"user_id": str(current.id), "revoked": revoked},
    )
    return {"revoked": revoked}


@auth_router.get(
    "/oauth-status",
    response_model=OAuthStatusResponse,
    summary="OAuth provider availability",
)
async def auth_oauth_status(
    settings: Annotated[Settings, Depends(get_settings_cached)],
) -> OAuthStatusResponse:
    """Report whether Google sign-in is configured (public config, no secrets)."""
    return OAuthStatusResponse(google_enabled=settings.google.enabled)


@auth_router.get(
    "/google/url",
    response_model=GoogleAuthUrlResponse,
    summary="Start Google sign-in",
)
@limiter.limit(auth_limit)
async def auth_google_url(
    request: Request,
    response: Response,
    settings: Annotated[Settings, Depends(get_settings_cached)],
    next: Annotated[str, Query(description="Same-origin post-login path.")] = "/",
) -> GoogleAuthUrlResponse:
    """Return the Google consent URL (501 when Google OAuth is unconfigured)."""
    _ = (request, response)  # Required by the rate-limit decorator.
    url = build_authorization_url(settings, next_path=next)
    return GoogleAuthUrlResponse(authorization_url=url)


def _frontend_base(settings: Settings, request: Request) -> str:
    """Resolve the frontend origin for OAuth redirects (split vs same-origin)."""
    if settings.app.frontend_url:
        return settings.app.frontend_url
    return str(request.base_url).rstrip("/")


@auth_router.get("/google/callback", summary="Google OAuth callback", include_in_schema=False)
@limiter.limit(auth_limit)
async def auth_google_callback(
    request: Request,
    response: Response,
    session: Annotated[AsyncSession, Depends(get_db)],
    settings: Annotated[Settings, Depends(get_settings_cached)],
    code: Annotated[str | None, Query()] = None,
    state: Annotated[str | None, Query()] = None,
) -> RedirectResponse:
    """Complete Google sign-in: validate state, exchange code, redirect.

    Success sets the httpOnly refresh cookie and redirects (302) to the
    validated ``next`` path. Failures redirect to the login page with an
    ``oauth_error`` code — raw provider errors are never exposed.
    """
    base = _frontend_base(settings, request)

    def _fail(error_code: str) -> RedirectResponse:
        return RedirectResponse(url=f"{base}/login?oauth_error={error_code}", status_code=302)

    if not settings.google.enabled:
        return _fail("google_not_configured")
    try:
        next_path = validate_state(settings, state=state or "")
    except AuthenticationError:
        return _fail("invalid_state")
    if not code:
        return _fail("google_denied")
    try:
        tokens = await _exchange_code(
            code=code,
            redirect_uri=settings.google.redirect_uri or "",
            client_id=settings.google.client_id or "",
            client_secret=(
                settings.google.client_secret.get_secret_value()
                if settings.google.client_secret
                else ""
            ),
        )
        tokeninfo = await _fetch_tokeninfo(id_token=str(tokens["id_token"]))
        google_sub, email, name = verify_tokeninfo(settings, tokeninfo=tokeninfo)
    except AuthenticationError as exc:
        logger.warning("auth.google_callback_failed", extra={"reason": exc.message})
        message = (exc.message or "").lower()
        if "not verified" in message:
            return _fail("unverified_email")
        return _fail("google_failed")
    except Exception as exc:
        logger.warning("auth.google_callback_error", exc_info=exc)
        return _fail("google_failed")
    try:
        user, created = await find_or_create_oauth_user(
            session,
            settings,
            google_sub=google_sub,
            email=email,
            name=name,
            avatar_url=str(tokeninfo.get("picture", "") or "") or None,
        )
        pair = await _issue_pair(
            session,
            user,
            settings,
            remember_me=True,
            refresh_ttl=refresh_ttl_for(True, settings),
            **_request_audit(request),
        )
    except Exception as exc:
        logger.warning("auth.google_provision_failed", exc_info=exc)
        return _fail("google_failed")
    redirect = RedirectResponse(url=f"{base}{next_path}", status_code=302)
    max_age_seconds, persistent = cookie_params_for_refresh_token(pair.refresh_token, settings)
    set_refresh_cookie(
        redirect,
        pair.refresh_token,
        settings,
        max_age_seconds=max_age_seconds,
        persistent=persistent,
    )
    logger.info(
        "auth.google_login",
        extra={"user_id": str(user.id), "is_new_account": created},
    )
    return redirect


@auth_router.get("/me", response_model=UserRead, summary="Current user profile")
async def auth_me(current: Annotated[User, Depends(get_current_user)]) -> UserRead:
    """Return the authenticated user's profile."""
    return UserRead.model_validate(current)


@auth_router.get("/meta", summary="Authentication router metadata")
async def auth_meta() -> dict[str, str]:
    """Router metadata endpoint."""
    return meta_response("auth")


__all__ = ["auth_router"]
