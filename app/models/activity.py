"""Activity event ORM model: server-side workspace history.

Replaces the former browser-only activity log (IndexedDB ``docintel-history``).
Every row belongs to exactly one user and is isolated by ``user_id`` in every
query. The table lives in the same database as everything else — the
zero-setup standalone SQLite file (``data/docintel.db``) or PostgreSQL when
``POSTGRES__DSN`` is configured — so no extra service is ever required.
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from typing import TYPE_CHECKING

from sqlalchemy import DateTime, ForeignKey, Index, String, Text, Uuid
from sqlalchemy.orm import Mapped, mapped_column, relationship

from .base import Base, TimestampMixin, UUIDPrimaryKeyMixin

if TYPE_CHECKING:
    from .user import User


class ActivityEvent(Base, UUIDPrimaryKeyMixin, TimestampMixin):
    """One recorded workspace action (question, upload, comparison, ...)."""

    __tablename__ = "activity_events"
    __table_args__ = (
        Index("ix_activity_user_created", "user_id", "created_at"),
        Index("ix_activity_user_kind", "user_id", "kind"),
    )

    # Python-side default (microsecond precision) instead of the
    # second-resolution ``CURRENT_TIMESTAMP`` server default: rapid successive
    # actions must keep a stable newest-first order on SQLite, where ties
    # would otherwise shuffle the history randomly.
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(UTC),
        nullable=False,
    )

    user_id: Mapped[uuid.UUID] = mapped_column(
        Uuid,
        ForeignKey("users.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    kind: Mapped[str] = mapped_column(String(32), nullable=False)
    title: Mapped[str] = mapped_column(String(500), nullable=False)
    detail: Mapped[str] = mapped_column(Text, nullable=False, default="")

    user: Mapped[User] = relationship("User", back_populates="activity_events")


__all__ = ["ActivityEvent"]
