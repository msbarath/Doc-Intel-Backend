"""Single-use password-reset token model (hash-only storage)."""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import TYPE_CHECKING

from sqlalchemy import DateTime, ForeignKey, String, Uuid
from sqlalchemy.orm import Mapped, mapped_column, relationship

from .base import Base, TimestampMixin, UUIDPrimaryKeyMixin

if TYPE_CHECKING:
    from .user import User


class PasswordResetToken(Base, UUIDPrimaryKeyMixin, TimestampMixin):
    """High-entropy reset token; only the SHA-256 hash is persisted.

    The raw token is delivered once (email or dev inbox) and never stored.
    Tokens are single-use (``used_at``) and expire
    (``AUTH__PASSWORD_RESET_EXPIRE_MINUTES``).
    """

    __tablename__ = "password_reset_tokens"

    user_id: Mapped[uuid.UUID] = mapped_column(
        Uuid,
        ForeignKey("users.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    token_hash: Mapped[str] = mapped_column(String(64), unique=True, nullable=False, index=True)
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    used_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    user: Mapped[User] = relationship("User", back_populates="password_reset_tokens")


__all__ = ["PasswordResetToken"]
