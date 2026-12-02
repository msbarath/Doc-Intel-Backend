"""Phase 5: graph_entities + graph_relationships tables.

Revision ID: 0003_phase5_knowledge_graph
Revises: 0002_phase2_document_chunks
Create Date: 2026-09-05
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0003_phase5_knowledge_graph"
down_revision: str | None = "0002_phase2_document_chunks"
branch_labels: str | tuple[str, ...] | None = None
depends_on: str | tuple[str, ...] | None = None


def upgrade() -> None:
    op.create_table(
        "graph_entities",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column("document_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("name", sa.String(255), nullable=False),
        sa.Column("entity_type", sa.String(64), nullable=False, server_default="concept"),
        sa.Column("chunk_id", postgresql.UUID(as_uuid=True), nullable=True),
        sa.Column("page_number", sa.Integer(), nullable=True),
        sa.Column("mention_count", sa.Integer(), nullable=False, server_default="1"),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        sa.ForeignKeyConstraint(["document_id"], ["documents.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["chunk_id"], ["document_chunks.id"], ondelete="SET NULL"),
        sa.UniqueConstraint("document_id", "name", name="uq_graph_entity_doc_name"),
    )
    op.create_index("ix_graph_entities_doc", "graph_entities", ["document_id"])
    op.create_index("ix_graph_entities_name", "graph_entities", ["name"])

    op.create_table(
        "graph_relationships",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column("document_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("source_entity_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("target_entity_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("relation", sa.String(128), nullable=False),
        sa.Column("evidence", sa.Text(), nullable=False),
        sa.Column("chunk_id", postgresql.UUID(as_uuid=True), nullable=True),
        sa.Column("page_number", sa.Integer(), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        sa.ForeignKeyConstraint(["document_id"], ["documents.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["source_entity_id"], ["graph_entities.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["target_entity_id"], ["graph_entities.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["chunk_id"], ["document_chunks.id"], ondelete="SET NULL"),
        sa.UniqueConstraint(
            "document_id",
            "source_entity_id",
            "target_entity_id",
            "relation",
            name="uq_graph_rel",
        ),
    )
    op.create_index("ix_graph_rel_doc", "graph_relationships", ["document_id"])
    op.create_index("ix_graph_rel_source", "graph_relationships", ["source_entity_id"])
    op.create_index("ix_graph_rel_target", "graph_relationships", ["target_entity_id"])


def downgrade() -> None:
    op.drop_index("ix_graph_rel_target", table_name="graph_relationships")
    op.drop_index("ix_graph_rel_source", table_name="graph_relationships")
    op.drop_index("ix_graph_rel_doc", table_name="graph_relationships")
    op.drop_table("graph_relationships")
    op.drop_index("ix_graph_entities_name", table_name="graph_entities")
    op.drop_index("ix_graph_entities_doc", table_name="graph_entities")
    op.drop_table("graph_entities")
