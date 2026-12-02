"""FastAPI auth dependencies protecting Phase 1 routes."""

from __future__ import annotations

import uuid
from typing import Annotated

import jwt
from fastapi import Depends, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from ..db.session import get_db
from ..llm.provider import LLMProvider
from ..models.user import User
from ..rag.embeddings import EmbeddingsProvider
from .exceptions import AuthenticationError, AuthorizationError
from .security import decode_token
from .settings import Settings, get_settings_cached

_bearer = HTTPBearer(auto_error=False)


async def get_current_user(
    request: Request,
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(_bearer)],
    session: Annotated[AsyncSession, Depends(get_db)],
    settings: Annotated[Settings, Depends(get_settings_cached)],
) -> User:
    """Resolve the caller from a Bearer access JWT.

    Raises:
        AuthenticationError: If the token is missing, invalid, expired,
            of the wrong type, or the user is unknown/inactive.
    """
    _ = request
    if credentials is None or not credentials.credentials:
        raise AuthenticationError(message="Missing bearer access token")
    try:
        payload = decode_token(credentials.credentials, settings.auth)
    except jwt.PyJWTError as exc:
        raise AuthenticationError(message="Invalid or expired access token") from exc
    if payload.get("type") != "access":
        raise AuthenticationError(message="Invalid token type for this resource")
    try:
        user_id = uuid.UUID(str(payload.get("sub")))
    except (ValueError, TypeError) as exc:
        raise AuthenticationError(message="Invalid token subject") from exc
    result = await session.execute(select(User).where(User.id == user_id))
    user = result.scalar_one_or_none()
    if user is None or not user.is_active:
        raise AuthenticationError(message="User not found or inactive")
    return user


async def require_admin(
    current: Annotated[User, Depends(get_current_user)],
) -> User:
    """Require the caller to have admin rights.

    Raises:
        AuthorizationError: If the user is not an admin.
    """
    if not current.is_admin:
        raise AuthorizationError(message="Admin privileges required")
    return current


_embeddings_provider: EmbeddingsProvider | None = None


def get_embeddings_provider() -> EmbeddingsProvider:
    """Return the query-time embedding backend (sentence-transformers default).

    Falls back to deterministic hash embeddings (with a loud warning) when
    the ML backend is unavailable, mirroring the worker-side fallback so
    indexed and query vectors always share the same space.

    The provider is cached process-wide to avoid reloading the transformer
    model on every request (latency/OOM risk).
    """
    global _embeddings_provider
    if _embeddings_provider is not None:
        return _embeddings_provider
    import logging

    from ..rag.embeddings import HashEmbeddings, SentenceTransformerEmbeddings

    logger = logging.getLogger(__name__)
    try:
        provider = SentenceTransformerEmbeddings()
        _ = provider.dimension
        _embeddings_provider = provider
        return provider
    except Exception as exc:
        logger.warning(
            "sentence-transformers unavailable for queries; using HashEmbeddings",
            extra={"exc": str(exc)},
        )
        fallback = HashEmbeddings()
        _embeddings_provider = fallback
        return fallback


def get_llm_provider(settings: Settings) -> LLMProvider | None:
    """Return the configured Groq provider, or None when no API key is set."""
    if settings.llm.api_key is None:
        return None
    from ..llm.groq import GroqProvider

    return GroqProvider(
        api_key=settings.llm.api_key.get_secret_value(),
        model=settings.llm.model,
        base_url=settings.llm.base_url,
        timeout_seconds=settings.llm.timeout_seconds,
    )


__all__ = [
    "get_current_user",
    "require_admin",
    "get_embeddings_provider",
    "get_llm_provider",
]
