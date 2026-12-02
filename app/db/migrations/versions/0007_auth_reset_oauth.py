"""Password-reset tokens + Google OAuth linkage (auth hardening batch).

Revision ID: 0007_auth_reset_oauth
Revises: 0006_activity_events
Create Date: 2026-09-27

Adds ``password_reset_tokens`` (hash-only single-use tokens owned by
``users.id`` with cascade delete) and ``users.google_sub`` (nullable unique
Google subject for OAuth-created/linked accounts). Standalone SQLite
deployments create these via ``Base.metadata.create_all`` at startup; this
migration is the canonical path for PostgreSQL (``alembic upgrade head``).
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision: str = "0007_auth_reset_oauth"
down_revision: str | None = "0006_activity_events"
branch_labels: str | tuple[str, ...] | None = None
depends_on: str | tuple[str, ...] | None = None


def upgrade() -> None:
    op.add_column("users", sa.Column("google_sub", sa.String(128), nullable=True))
    op.create_index("ix_users_google_sub", "users", ["google_sub"], unique=True)
    op.create_table(
        "password_reset_tokens",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("user_id", sa.Uuid(), nullable=False),
        sa.Column("token_hash", sa.String(64), nullable=False),
        sa.Column(
            "expires_at",
            sa.DateTime(timezone=True),
            nullable=False,
        ),
        sa.Column(
            "used_at",
            sa.DateTime(timezone=True),
            nullable=True,
        ),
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
    op.create_index(
        "ix_password_reset_token_hash", "password_reset_tokens", ["token_hash"], unique=True
    )
    op.create_index("ix_password_reset_user", "password_reset_tokens", ["user_id"])


def downgrade() -> None:
    op.drop_index("ix_password_reset_user", table_name="password_reset_tokens")
    op.drop_index("ix_password_reset_token_hash", table_name="password_reset_tokens")
    op.drop_table("password_reset_tokens")
    op.drop_index("ix_users_google_sub", table_name="users")
    op.drop_column("users", "google_sub")
