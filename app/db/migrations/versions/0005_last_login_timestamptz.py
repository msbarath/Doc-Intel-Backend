"""Convert users.last_login from free-form text to timezone-aware timestamp.

Revision ID: 0005_last_login_timestamptz
Revises: 0004_add_processing_fields_and_indexes
Create Date: 2026-09-12

Migration 0004 added ``users.last_login`` as ``String(4096)`` holding an ISO
timestamp. Free-form text cannot be ordered or range-queried safely and
accepts arbitrary garbage. This revision converts the column to
``DateTime(timezone=True)``, matching ``created_at``/``updated_at`` and
``refresh_tokens.expires_at``.

Data migration: existing ISO-8601 strings parse to timestamps; anything
else (NULL, empty, unparseable) becomes NULL rather than failing the
migration. Downgrade restores a String column with ISO values (or NULL).
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision: str = "0005_last_login_timestamptz"
down_revision: str | None = "0004_add_processing_fields_and_indexes"
branch_labels: str | tuple[str, ...] | None = None
depends_on: str | tuple[str, ...] | None = None


def _parse_iso(value: object) -> str | None:
    """Return an ISO timestamp string for valid inputs, else None."""
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    try:
        from datetime import datetime

        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        from datetime import UTC

        parsed = parsed.replace(tzinfo=UTC)
    return parsed.isoformat()


def upgrade() -> None:
    bind = op.get_bind()
    # Stage existing values through a temp column so no data is lost if
    # the backend cannot cast text -> timestamptz directly (SQLite).
    op.add_column(
        "users",
        sa.Column("last_login_new", sa.DateTime(timezone=True), nullable=True),
    )
    rows = bind.execute(sa.text("SELECT id, last_login FROM users")).fetchall()
    for row_id, old_value in rows:
        bind.execute(
            sa.text("UPDATE users SET last_login_new = :parsed WHERE id = :row_id"),
            {"parsed": _parse_iso(old_value), "row_id": row_id},
        )
    op.drop_column("users", "last_login")
    with op.batch_alter_table("users") as batch:
        batch.alter_column("last_login_new", new_column_name="last_login")


def downgrade() -> None:
    bind = op.get_bind()
    op.add_column("users", sa.Column("last_login_new", sa.String(4096), nullable=True))
    rows = bind.execute(sa.text("SELECT id, last_login FROM users")).fetchall()
    for row_id, old_value in rows:
        iso = old_value.isoformat() if old_value is not None else None
        bind.execute(
            sa.text("UPDATE users SET last_login_new = :iso WHERE id = :row_id"),
            {"iso": iso, "row_id": row_id},
        )
    op.drop_column("users", "last_login")
    with op.batch_alter_table("users") as batch:
        batch.alter_column("last_login_new", new_column_name="last_login")
