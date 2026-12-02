from __future__ import annotations

import logging
import os
import sys

logger = logging.getLogger(__name__)


def _resolve_loop_policy() -> str | None:
    try:
        import uvloop  # noqa: F401
    except ImportError:
        return None
    return "uvloop"


def main() -> None:
    try:
        import uvicorn
    except ImportError as exc:
        print(
            "ERROR: uvicorn is not installed. Install backend dependencies first.",
            file=sys.stderr,
        )
        raise SystemExit(1) from exc

    try:
        from app.core.settings import get_settings
        from app.main import create_app
    except ImportError as exc:
        print(f"ERROR: Could not import application factory: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc

    loop_setting = _resolve_loop_policy()

    try:
        settings = get_settings()
    except SystemExit:
        raise
    except Exception as exc:
        print(f"ERROR: Invalid application settings: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc

    app = create_app(settings)

    # Render (and most PaaS) inject $PORT; honor it over APP__PORT so one
    # artifact runs locally and hosted without config drift.
    # Hosted must bind 0.0.0.0; local launcher already sets 127.0.0.1 via .env.
    host = settings.app.host
    port = settings.app.port
    render_port = os.getenv("PORT")
    if render_port:
        try:
            port = int(render_port)
        except ValueError:
            print(f"WARNING: ignoring invalid PORT={render_port!r}", file=sys.stderr)
        if not os.getenv("APP__HOST"):
            host = "0.0.0.0"  # noqa: S104 - containers must bind all interfaces; external access gated by infra/firewall.

    if loop_setting == "uvloop":
        try:
            import uvloop

            uvloop.install()
        except Exception as exc:  # pragma: no cover - defensive
            logger.warning(
                "Failed to install uvloop event loop policy, falling back to asyncio",
                extra={"exc": str(exc)},
            )
            loop_setting = "asyncio"

    # Proxy headers (X-Forwarded-For/Proto) are honored ONLY from explicitly
    # configured trusted proxies (APP__TRUSTED_PROXIES). The default is to
    # trust none: client IPs come from the direct TCP peer so internet
    # clients cannot spoof rate-limit identity, audit logs, or request logs
    # by forging headers. Standalone loopback and direct-connect deployments
    # need no entry; Render/hosted deployments must set the proxy CIDR(s).
    from app.core.settings import parse_trusted_proxies

    trusted = parse_trusted_proxies(settings.app.trusted_proxies or "")
    proxy_headers = bool(trusted)
    # uvicorn requires a non-empty allowlist when proxy headers are on.
    forwarded_allow_ips: str | list[str] = trusted if trusted else "127.0.0.1"

    # Zero-config multi-worker scaling in hosted POSIX environments:
    # standalone mode keeps a single process (SQLite + embedded Qdrant).
    if not settings.app.standalone and os.name == "posix":
        workers_raw = os.getenv("WEB_CONCURRENCY", "").strip()
        try:
            workers = (
                max(1, int(workers_raw)) if workers_raw else min(4, max(2, os.cpu_count() or 2))
            )
        except ValueError:
            workers = min(4, max(2, os.cpu_count() or 2))
        if workers > 1:
            fwd_str = (
                ",".join(forwarded_allow_ips)
                if isinstance(forwarded_allow_ips, list)
                else forwarded_allow_ips
            )
            cmd = [
                sys.executable,
                "-m",
                "gunicorn",
                "app.main:create_app()",
                "--factory",
                "--worker-class",
                "uvicorn.workers.UvicornWorker",
                "--workers",
                str(workers),
                "--bind",
                f"{host}:{port}",
                "--log-level",
                settings.app.log_level.value.lower(),
                "--graceful-timeout",
                "30",
                "--timeout",
                "120",
            ]
            if proxy_headers:
                cmd.extend(["--forwarded-allow-ips", fwd_str])
            os.execv(sys.executable, cmd)  # noqa: S606 - intentional process handoff to gunicorn

    config = uvicorn.Config(
        app,
        host=host,
        port=port,
        loop=loop_setting or "auto",
        http="httptools",
        ws="none",
        lifespan="on",
        log_level=settings.app.log_level.value.lower(),
        access_log=False,
        proxy_headers=proxy_headers,
        forwarded_allow_ips=forwarded_allow_ips,  # type: ignore[arg-type]
    )
    server = uvicorn.Server(config)
    server.run()


if __name__ == "__main__":
    main()
