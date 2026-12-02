"""Shared router helpers for v1 API modules."""

from __future__ import annotations

_ROUTER_VERSION = "0.1.0"


def meta_response(router_name: str) -> dict[str, str]:
    """Return the standard {name, status, version} metadata payload.

    Args:
        router_name: Logical router name (auth, documents, ...).

    Returns:
        Metadata dict served by each router's GET /meta probe.
    """
    return {"name": router_name, "status": "ok", "version": _ROUTER_VERSION}


__all__ = ["meta_response"]
