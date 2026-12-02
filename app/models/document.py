"""Document ORM model for Phase 1 ingestion metadata."""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import TYPE_CHECKING, Literal

from sqlalchemy import BigInteger, DateTime, ForeignKey, String, Uuid
from sqlalchemy.orm import Mapped, mapped_column, relationship

from .base import Base, TimestampMixin, UUIDPrimaryKeyMixin

if TYPE_CHECKING:
    from .chunk import DocumentChunk
    from .graph import GraphEntity, GraphRelationship
    from .user import User

DocumentStatus = Literal["uploaded", "processing", "ready", "failed"]
ProcessingStatus = Literal[
    "pending",
    "extracting",
    "chunking",
    "embedding",
    "graph_extract",
    "completed",
    "failed",
]


class Document(Base, UUIDPrimaryKeyMixin, TimestampMixin):
    """Uploaded document metadata; bytes live in S3/MinIO under ``s3_key``."""

    __tablename__ = "documents"
    __table_args__ = (
        # Indexes created via migration 0004
    )

    owner_id: Mapped[uuid.UUID] = mapped_column(
        Uuid,
        ForeignKey("users.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    filename: Mapped[str] = mapped_column(String(255), nullable=False)
    content_type: Mapped[str] = mapped_column(String(127), nullable=False)
    size_bytes: Mapped[int] = mapped_column(BigInteger, nullable=False)
    s3_key: Mapped[str] = mapped_column(String(512), unique=True, nullable=False)
    sha256: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="uploaded")

    # Processing pipeline tracking (migration 0004)
    processing_status: Mapped[ProcessingStatus | None] = mapped_column(
        String(32), nullable=True, default="pending"
    )
    processing_error: Mapped[str | None] = mapped_column(String(4096), nullable=True)
    processing_started_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    processing_completed_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )

    # Document metadata
    page_count: Mapped[int | None] = mapped_column(nullable=True)
    language: Mapped[str | None] = mapped_column(String(8), nullable=True)

    # Embedding provenance (for re-embedding migrations)
    embedding_model: Mapped[str | None] = mapped_column(String(128), nullable=True)
    embedding_dimension: Mapped[int | None] = mapped_column(nullable=True)

    owner: Mapped[User] = relationship("User", back_populates="documents")
    chunks: Mapped[list[DocumentChunk]] = relationship(
        "DocumentChunk",
        back_populates="document",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )
    graph_entities: Mapped[list[GraphEntity]] = relationship(
        "GraphEntity",
        back_populates="document",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )
    graph_relationships: Mapped[list[GraphRelationship]] = relationship(
        "GraphRelationship",
        back_populates="document",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )


__all__ = ["Document", "DocumentStatus", "ProcessingStatus"]
