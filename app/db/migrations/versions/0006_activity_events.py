"""Server-side workspace activity log (replaces browser-only history).

Revision ID: 0006_activity_events
Revises: 0005_last_login_timestamptz
Create Date: 2026-09-24

Creates ``activity_events``: one row per recorded workspace action, owned by
``users.id`` (cascade delete), newest-first index on ``(user_id,
created_at)`` plus a ``(user_id, kind)`` filter index. Standalone SQLite
deployments create this via ``Base.metadata.create_all`` at startup; this
migration is the canonical path for PostgreSQL (``alembic upgrade head``).
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision: str = "0006_activity_events"
down_revision: str | None = "0005_last_login_timestamptz"
branch_labels: str | tuple[str, ...] | None = None
depends_on: str | tuple[str, ...] | None = None


def upgrade() -> None:
    op.create_table(
        "activity_events",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("user_id", sa.Uuid(), nullable=False),
        sa.Column("kind", sa.String(32), nullable=False),
        sa.Column("title", sa.String(500), nullable=False),
        sa.Column("detail", sa.Text(), nullable=False, server_default=""),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("CURRENT_TIMESTAMP"),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("CURRENT_TIMESTAMP"),
            nullable=False,
        ),
        sa.ForeignKeyConstraint(["user_id"], ["users.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_activity_user_created", "activity_events", ["user_id", "created_at"])
    op.create_index("ix_activity_user_kind", "activity_events", ["user_id", "kind"])


def downgrade() -> None:
    op.drop_index("ix_activity_user_kind", table_name="activity_events")
    op.drop_index("ix_activity_user_created", table_name="activity_events")
    op.drop_table("activity_events")
