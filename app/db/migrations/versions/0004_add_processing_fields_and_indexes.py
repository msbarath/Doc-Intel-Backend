"""Add processing fields, embedding provenance, user profile fields,
refresh token audit, and indexes.

Revision ID: 0004_add_processing_fields_and_indexes
Revises: 0003_phase5_knowledge_graph
Create Date: 2026-09-07
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision: str = "0004_add_processing_fields_and_indexes"
down_revision: str | None = "0003_phase5_knowledge_graph"
branch_labels: str | tuple[str, ...] | None = None
depends_on: str | tuple[str, ...] | None = None


def upgrade() -> None:
    # Document: processing tracking fields
    op.add_column(
        "documents",
        sa.Column("processing_status", sa.String(32), nullable=True),
    )
    op.add_column(
        "documents",
        sa.Column("processing_error", sa.Text(), nullable=True),
    )
    op.add_column(
        "documents",
        sa.Column("processing_started_at", sa.DateTime(timezone=True), nullable=True),
    )
    op.add_column(
        "documents",
        sa.Column("processing_completed_at", sa.DateTime(timezone=True), nullable=True),
    )
    op.add_column(
        "documents",
        sa.Column("page_count", sa.Integer(), nullable=True),
    )
    op.add_column(
        "documents",
        sa.Column("language", sa.String(8), nullable=True),
    )
    op.add_column(
        "documents",
        sa.Column("embedding_model", sa.String(128), nullable=True),
    )
    op.add_column(
        "documents",
        sa.Column("embedding_dimension", sa.Integer(), nullable=True),
    )
    # Indexes on documents
    op.create_index("ix_documents_status", "documents", ["status"])
    op.create_index("ix_documents_processing_status", "documents", ["processing_status"])

    # DocumentChunk: embedding provenance
    op.add_column(
        "document_chunks",
        sa.Column("embedding_model", sa.String(128), nullable=True),
    )
    op.add_column(
        "document_chunks",
        sa.Column("embedding_version", sa.String(32), nullable=True),
    )

    # User: profile fields
    op.add_column(
        "users",
        sa.Column("last_login", sa.String(4096), nullable=True),  # ISO timestamp string
    )
    op.add_column(
        "users",
        sa.Column("avatar_url", sa.String(512), nullable=True),
    )
    op.add_column(
        "users",
        sa.Column("preferences", sa.JSON(), nullable=True),
    )

    # GraphEntity: entity_type index
    op.create_index("ix_graph_entities_entity_type", "graph_entities", ["entity_type"])

    # RefreshToken: security audit fields + composite index
    op.add_column(
        "refresh_tokens",
        sa.Column("user_agent", sa.String(512), nullable=True),
    )
    op.add_column(
        "refresh_tokens",
        sa.Column("ip_address", sa.String(45), nullable=True),
    )
    op.add_column(
        "refresh_tokens",
        sa.Column("device_info", sa.String(256), nullable=True),
    )
    op.create_index("ix_refresh_tokens_user_family", "refresh_tokens", ["user_id", "family"])


def downgrade() -> None:
    # RefreshToken
    op.drop_index("ix_refresh_tokens_user_family", table_name="refresh_tokens")
    op.drop_column("refresh_tokens", "device_info")
    op.drop_column("refresh_tokens", "ip_address")
    op.drop_column("refresh_tokens", "user_agent")

    # GraphEntity
    op.drop_index("ix_graph_entities_entity_type", table_name="graph_entities")

    # User
    op.drop_column("users", "preferences")
    op.drop_column("users", "avatar_url")
    op.drop_column("users", "last_login")

    # DocumentChunk
    op.drop_column("document_chunks", "embedding_version")
    op.drop_column("document_chunks", "embedding_model")

    # Document
    op.drop_index("ix_documents_processing_status", table_name="documents")
    op.drop_index("ix_documents_status", table_name="documents")
    op.drop_column("documents", "embedding_dimension")
    op.drop_column("documents", "embedding_model")
    op.drop_column("documents", "language")
    op.drop_column("documents", "page_count")
    op.drop_column("documents", "processing_completed_at")
    op.drop_column("documents", "processing_started_at")
    op.drop_column("documents", "processing_error")
    op.drop_column("documents", "processing_status")
