"""Idempotent CLI seed script for creating an initial admin user from env vars.

Usage:
    SEED_ADMIN_EMAIL=admin@example.com SEED_ADMIN_PASSWORD=... python -m app.db.seed
"""

from __future__ import annotations

import asyncio
import logging
import os
import sys

from sqlalchemy import select

from ..core.security import hash_password
from ..core.settings import get_settings
from ..models.user import User
from .session import init_db_session_factory

logger = logging.getLogger(__name__)


async def seed_admin() -> None:
    """Create the initial admin user if SEED_ADMIN_EMAIL/PASSWORD are set."""
    email = (os.getenv("SEED_ADMIN_EMAIL") or "").strip().lower()
    password = os.getenv("SEED_ADMIN_PASSWORD") or ""
    name = (os.getenv("SEED_ADMIN_NAME") or "Platform Admin").strip()
    if not email or not password:
        print(
            "ERROR: SEED_ADMIN_EMAIL and SEED_ADMIN_PASSWORD must both be set.",
            file=sys.stderr,
        )
        raise SystemExit(1)

    settings = get_settings()
    factory = init_db_session_factory(settings)
    async with factory() as session:
        existing = await session.execute(select(User).where(User.email == email))
        user = existing.scalar_one_or_none()
        if user is not None:
            if not user.is_admin:
                user.is_admin = True
                await session.commit()
                logger.info("Promoted existing user to admin", extra={"email": email})
            else:
                logger.info("Admin user already exists; skipping", extra={"email": email})
            return

        admin = User(
            email=email,
            name=name,
            password_hash=hash_password(password, settings.auth),
            is_admin=True,
            is_active=True,
        )
        session.add(admin)
        await session.commit()
        logger.info("Seeded admin user", extra={"email": email})


def main() -> None:
    """Entrypoint for ``python -m app.db.seed``."""
    asyncio.run(seed_admin())


if __name__ == "__main__":
    main()
