"""Mail delivery abstraction for password-reset (and future) notifications.

Two backends, selected by ``MAIL__PROVIDER``:

- ``dev-inbox`` (standalone/local dev only): writes the reset artifact to a
  server-side JSON file under ``<data_dir>/dev_mail_inbox/`` and logs a
  warning. No external email is ever sent; the API never claims otherwise.
- ``smtp`` (production): delivers real mail via stdlib ``smtplib`` in a
  worker thread (no new dependencies).
- ``none``: delivery disabled; the forgot-password endpoint returns 503 so
  the UI can explain that reset is unconfigured instead of faking success.
"""

from __future__ import annotations

import asyncio
import json
import logging
import secrets
from dataclasses import dataclass
from datetime import UTC, datetime
from email.message import EmailMessage
from pathlib import Path
from typing import Protocol

from ..core.settings import Settings

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class MailDelivery:
    """Outcome of a password-reset delivery attempt."""

    channel: str
    detail: str


class MailProvider(Protocol):
    """Password-reset delivery backend."""

    async def send_password_reset(
        self, *, to_email: str, reset_url: str, expires_minutes: int
    ) -> MailDelivery:
        """Deliver (or record) a password-reset link."""
        ...


class DevInboxMailProvider:
    """Server-side development inbox: records reset artifacts as JSON files.

    The raw token travels inside ``reset_url`` so developers can complete
    the flow locally. Files live outside the repo tree under the configured
    data dir and are never served over HTTP.
    """

    def __init__(self, inbox_dir: Path) -> None:
        """Store the inbox directory (created on first send)."""
        self._inbox_dir = inbox_dir

    async def send_password_reset(
        self, *, to_email: str, reset_url: str, expires_minutes: int
    ) -> MailDelivery:
        """Write the reset artifact to the dev inbox (no email is sent)."""
        self._inbox_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S")
        path = self._inbox_dir / f"password_reset_{stamp}_{secrets.token_hex(4)}.json"
        payload = {
            "to": to_email,
            "reset_url": reset_url,
            "expires_minutes": expires_minutes,
            "created_at": datetime.now(UTC).isoformat(),
            "note": "Development inbox artifact — no external email was sent.",
        }
        await asyncio.to_thread(path.write_text, json.dumps(payload, indent=2), "utf-8")
        logger.warning(
            "password-reset recorded in development inbox (no email sent)",
            extra={"to": to_email, "file": str(path)},
        )
        return MailDelivery(
            channel="dev-inbox",
            detail=(
                "Development mode: no email was sent. The reset link was "
                "recorded in the server development inbox."
            ),
        )


class SmtpMailProvider:
    """Real SMTP delivery for hosted deployments."""

    def __init__(self, settings: Settings) -> None:
        """Capture SMTP settings (validated: host + from required)."""
        mail = settings.mail
        if not mail.smtp_host or not mail.smtp_from:
            raise ValueError("SMTP provider requires mail.smtp_host and mail.smtp_from")
        self._host = mail.smtp_host
        self._port = mail.smtp_port
        self._username = mail.smtp_username
        self._password = mail.smtp_password.get_secret_value() if mail.smtp_password else None
        self._from_addr = mail.smtp_from
        self._use_tls = mail.smtp_use_tls

    async def send_password_reset(
        self, *, to_email: str, reset_url: str, expires_minutes: int
    ) -> MailDelivery:
        """Send the reset link via SMTP (blocking I/O off the event loop)."""
        message = EmailMessage()
        message["Subject"] = "Reset your Document Intelligence password"
        message["From"] = self._from_addr
        message["To"] = to_email
        message.set_content(
            "You requested a password reset for your Document Intelligence account.\n\n"
            f"Reset your password here (valid {expires_minutes} minutes, single use):\n"
            f"{reset_url}\n\n"
            "If you did not request this, ignore this email — your password is unchanged.\n"
        )

        def _send() -> None:
            import smtplib

            with smtplib.SMTP(self._host, self._port, timeout=20) as client:
                client.ehlo()
                if self._use_tls:
                    client.starttls()
                    client.ehlo()
                if self._username:
                    client.login(self._username, self._password if self._password else "")
                client.send_message(message)

        try:
            await asyncio.to_thread(_send)
        except OSError as exc:
            logger.error("SMTP password-reset delivery failed", exc_info=exc)
            raise MailDeliveryError("Mail server unreachable; try again later") from exc
        except Exception as exc:
            logger.error("SMTP password-reset delivery failed", exc_info=exc)
            raise MailDeliveryError("Mail delivery failed; try again later") from exc
        return MailDelivery(channel="email", detail="Password-reset email sent.")


class MailDeliveryError(Exception):
    """SMTP transport failure (surfaced as 503, never a fake success)."""


def get_mail_provider(settings: Settings) -> MailProvider | None:
    """Resolve the configured mail backend, or None when disabled.

    Args:
        settings: Validated application settings.

    Returns:
        The delivery backend, or None for ``MAIL__PROVIDER=none``.
    """
    provider = settings.mail.provider
    if provider == "none":
        return None
    if provider == "smtp":
        return SmtpMailProvider(settings)
    inbox_dir = Path(settings.app.data_dir) / "dev_mail_inbox"
    return DevInboxMailProvider(inbox_dir)


__all__ = [
    "DevInboxMailProvider",
    "MailDelivery",
    "MailDeliveryError",
    "MailProvider",
    "SmtpMailProvider",
    "get_mail_provider",
]
