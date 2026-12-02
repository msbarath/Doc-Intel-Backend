"""Prometheus request metrics with bounded label cardinality."""

from __future__ import annotations

import re

from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest

_REQUESTS_TOTAL = Counter(
    "docint_http_requests_total",
    "Total HTTP requests handled.",
    ["method", "path", "status"],
)
_REQUEST_LATENCY = Histogram(
    "docint_http_request_duration_seconds",
    "HTTP request latency in seconds.",
    ["method", "path"],
)

_UUID_RE = re.compile(
    r"^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$"
)
_HEX_RE = re.compile(r"^[0-9a-fA-F]{16,}$")


def normalize_path(raw_path: str) -> str:
    """Normalize a request path to bound metric label cardinality.

    UUID, long-hex, and numeric segments collapse to ``{id}`` so per-object
    URLs cannot explode the label space.
    """
    parts: list[str] = []
    for segment in raw_path.split("/"):
        if not segment:
            parts.append("")
            continue
        if segment.isdigit() or _UUID_RE.match(segment) or _HEX_RE.match(segment):
            parts.append("{id}")
        else:
            parts.append(segment)
    normalized = "/".join(parts)
    return normalized or "/"


def observe_request(method: str, path: str, status_code: int, duration_s: float) -> None:
    """Record one completed request (skips the /metrics scrape endpoint)."""
    if path == "/metrics":
        return
    normalized = normalize_path(path)
    _REQUESTS_TOTAL.labels(method=method, path=normalized, status=str(status_code)).inc()
    _REQUEST_LATENCY.labels(method=method, path=normalized).observe(max(0.0, duration_s))


def exposition() -> tuple[bytes, str]:
    """Render the current Prometheus exposition payload and content type."""
    return generate_latest(), CONTENT_TYPE_LATEST


__all__ = ["normalize_path", "observe_request", "exposition"]
