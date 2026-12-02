"""Knowledge-graph ORM models for Phase 5."""

from __future__ import annotations

import uuid
from typing import TYPE_CHECKING

from sqlalchemy import ForeignKey, Integer, String, Text, UniqueConstraint, Uuid
from sqlalchemy.orm import Mapped, mapped_column, relationship

from .base import Base, TimestampMixin, UUIDPrimaryKeyMixin

if TYPE_CHECKING:
    from .document import Document


class GraphEntity(Base, UUIDPrimaryKeyMixin, TimestampMixin):
    """A named entity extracted from a document chunk."""

    __tablename__ = "graph_entities"
    __table_args__ = (UniqueConstraint("document_id", "name", name="uq_graph_entity_doc_name"),)

    document_id: Mapped[uuid.UUID] = mapped_column(
        Uuid,
        ForeignKey("documents.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    name: Mapped[str] = mapped_column(String(255), nullable=False, index=True)
    entity_type: Mapped[str] = mapped_column(String(64), nullable=False, default="concept")
    chunk_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid, ForeignKey("document_chunks.id", ondelete="SET NULL"), nullable=True
    )
    page_number: Mapped[int | None] = mapped_column(Integer, nullable=True)
    mention_count: Mapped[int] = mapped_column(Integer, nullable=False, default=1)

    document: Mapped[Document] = relationship("Document", back_populates="graph_entities")
    outgoing: Mapped[list[GraphRelationship]] = relationship(
        "GraphRelationship",
        back_populates="source",
        foreign_keys="GraphRelationship.source_entity_id",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )
    incoming: Mapped[list[GraphRelationship]] = relationship(
        "GraphRelationship",
        back_populates="target",
        foreign_keys="GraphRelationship.target_entity_id",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )


class GraphRelationship(Base, UUIDPrimaryKeyMixin, TimestampMixin):
    """A directed relation between two entities with chunk evidence."""

    __tablename__ = "graph_relationships"

    document_id: Mapped[uuid.UUID] = mapped_column(
        Uuid,
        ForeignKey("documents.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    source_entity_id: Mapped[uuid.UUID] = mapped_column(
        Uuid,
        ForeignKey("graph_entities.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    target_entity_id: Mapped[uuid.UUID] = mapped_column(
        Uuid,
        ForeignKey("graph_entities.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    relation: Mapped[str] = mapped_column(String(128), nullable=False)
    evidence: Mapped[str] = mapped_column(Text, nullable=False)
    chunk_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid, ForeignKey("document_chunks.id", ondelete="SET NULL"), nullable=True
    )
    page_number: Mapped[int | None] = mapped_column(Integer, nullable=True)

    document: Mapped[Document] = relationship("Document", back_populates="graph_relationships")
    source: Mapped[GraphEntity] = relationship(
        "GraphEntity", back_populates="outgoing", foreign_keys=[source_entity_id]
    )
    target: Mapped[GraphEntity] = relationship(
        "GraphEntity", back_populates="incoming", foreign_keys=[target_entity_id]
    )


__all__ = ["GraphEntity", "GraphRelationship"]
