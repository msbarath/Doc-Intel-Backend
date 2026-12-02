"""Tests for trusted-proxy configuration (run.py / settings).

Proxy headers (X-Forwarded-For/Proto) must only be honored from explicitly
configured proxies. The default trusts none, so clients cannot spoof
rate-limit identity or audit logs by forging headers.
"""

from __future__ import annotations

import pytest

from app.core.settings import parse_trusted_proxies


def test_parse_trusted_proxies_empty_trusts_none() -> None:
    """Empty allowlist means proxy headers are ignored entirely."""
    assert parse_trusted_proxies("") == []
    assert parse_trusted_proxies("   ") == []


def test_parse_trusted_proxies_accepts_ips_and_cidrs() -> None:
    """Single IPs and CIDR ranges parse through cleaned."""
    assert parse_trusted_proxies("10.0.0.0/8, 172.16.0.1") == ["10.0.0.0/8", "172.16.0.1"]


def test_parse_trusted_proxies_star_only_is_explicit_opt_in() -> None:
    """Bare '*' passes through only as the sole entry (hosted opt-in)."""
    assert parse_trusted_proxies("*") == ["*"]


def test_parse_trusted_proxies_rejects_garbage() -> None:
    """Typos fail closed instead of silently trusting nobody/everybody."""
    with pytest.raises(ValueError):
        parse_trusted_proxies("not-an-ip")
    with pytest.raises(ValueError):
        parse_trusted_proxies("*, 10.0.0.0/8")


def test_default_settings_trust_no_proxies(test_settings: object) -> None:
    """Default config leaves proxy headers untrusted (spoof-proof)."""
    from app.core.settings import Settings

    settings = test_settings
    assert isinstance(settings, Settings)
    assert parse_trusted_proxies(settings.app.trusted_proxies or "") == []
