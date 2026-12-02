from __future__ import annotations

import datetime as _dt
import json
import logging
import sys
import traceback
from collections.abc import Callable, Mapping, MutableMapping
from typing import Any

_DEFAULT_LOG_RECORD_KEYS: frozenset[str] = frozenset(
    {
        "name",
        "msg",
        "args",
        "levelname",
        "levelno",
        "pathname",
        "filename",
        "module",
        "exc_info",
        "exc_text",
        "stack_info",
        "lineno",
        "funcName",
        "created",
        "msecs",
        "relativeCreated",
        "thread",
        "threadName",
        "processName",
        "process",
        "taskName",
    }
)


class JsonFormatter(logging.Formatter):
    """Log formatter that emits one JSON object per record on a single line.

    The output object always contains the keys ``timestamp`` (ISO 8601 UTC),
    ``level``, ``logger``, ``message``, ``module``, ``function``, and
    ``line``.  If the caller attaches arbitrary key/value data via the
    ``extra`` kwarg of :py:meth:`logging.Logger.log`, those keys are merged
    into the top-level object.  When an exception is logged its fully
    formatted traceback is stored under the ``traceback`` key.

    Args:
        request_id_getter: Optional zero-arg callable that returns a
            per-request correlation id string (or ``None`` when outside
            request context).  When provided and a value is available the
            ``trace_id`` field is populated for every log record.
    """

    def __init__(
        self,
        request_id_getter: Callable[[], str | None] | None = None,
    ) -> None:
        super().__init__()
        self._request_id_getter = request_id_getter

    @staticmethod
    def _format_timestamp(record: logging.LogRecord) -> str:
        return (
            _dt.datetime.fromtimestamp(record.created, tz=_dt.UTC)
            .isoformat(timespec="microseconds")
            .replace("+00:00", "Z")
        )

    @staticmethod
    def _format_traceback(exc_info: Any) -> str | None:
        if exc_info is None:
            return None
        if isinstance(exc_info, (list, tuple)) and len(exc_info) == 3 and all(exc_info):
            return "".join(traceback.format_exception(*exc_info))
        return None

    def _extract_extra(self, record: logging.LogRecord) -> MutableMapping[str, Any]:
        extra: MutableMapping[str, Any] = {}
        for key, value in record.__dict__.items():
            if key in _DEFAULT_LOG_RECORD_KEYS:
                continue
            if key.startswith("_"):
                continue
            try:
                json.dumps(value, default=str)
            except (TypeError, ValueError):
                value = repr(value)
            extra[key] = value
        return extra

    def format(self, record: logging.LogRecord) -> str:  # noqa: A003 - logging API
        payload: dict[str, Any] = {
            "timestamp": self._format_timestamp(record),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "module": record.module,
            "function": record.funcName,
            "line": record.lineno,
        }

        if self._request_id_getter is not None:
            try:
                trace_id = self._request_id_getter()
            except Exception:  # pragma: no cover - defensive
                trace_id = None
            if trace_id is not None:
                payload["trace_id"] = str(trace_id)

        extra = self._extract_extra(record)
        if extra:
            payload.update(extra)

        traceback_text = self._format_traceback(record.exc_info)
        if traceback_text is not None:
            payload["traceback"] = traceback_text
        elif record.exc_text:
            payload["traceback"] = record.exc_text

        if record.stack_info is not None:
            payload["stack"] = self.formatStack(record.stack_info)

        try:
            return json.dumps(payload, ensure_ascii=False, separators=(",", ":"), default=str)
        except (TypeError, ValueError):
            fallback: dict[str, Any] = {
                "timestamp": payload.get("timestamp"),
                "level": payload.get("level"),
                "logger": payload.get("logger"),
                "message": (
                    "Logger produced a non-serializable record; "
                    "original record attrs stored in 'repr'"
                ),
                "module": payload.get("module"),
                "function": payload.get("function"),
                "line": payload.get("line"),
                "repr": repr(record.__dict__),
            }
            if "traceback" in payload:
                fallback["traceback"] = payload["traceback"]
            return json.dumps(fallback, ensure_ascii=False, separators=(",", ":"))


def configure_logging(
    level: str | int = logging.INFO,
    *,
    request_id_getter: Callable[[], str | None] | None = None,
    stream: Any = sys.stdout,
    extra_loggers: Mapping[str, str | int] | None = None,
) -> logging.Logger:
    """Configure the root logger for structured JSON output.

    Attaches a single :class:`JsonFormatter` stream handler to the root
    logger, clears any previously configured handlers, and propagates the
    log level to common third-party packages.  Safe to call multiple
    times: previous handlers are removed first.

    Args:
        level: Minimum severity level. Accepts either a string (``"INFO"``)
            or a :mod:`logging` constant (``logging.INFO``).
        request_id_getter: Optional callable returning the current request
            correlation id.  Passed through to :class:`JsonFormatter` so
            every record carries a ``trace_id`` during request handling.
        stream: Stream to write records to. Defaults to ``sys.stdout`` so
            container orchestrators (Docker, Kubernetes) can capture logs.
        extra_loggers: Optional mapping of logger name -> level used to
            override noisy third-party loggers (for example
            ``{"uvicorn.access": "WARNING"}``).
    """

    if isinstance(level, str):
        effective_level: int = logging._nameToLevel.get(level.upper(), logging.INFO)
    else:
        effective_level = int(level)

    root = logging.getLogger()
    for handler in list(root.handlers):
        root.removeHandler(handler)
        try:
            handler.close()
        except Exception as exc:  # pragma: no cover - defensive
            logging.getLogger(__name__).debug(
                "Failed to close stale logging handler during reconfiguration",
                extra={"exc": str(exc)},
            )

    handler = logging.StreamHandler(stream)
    handler.setFormatter(JsonFormatter(request_id_getter=request_id_getter))
    handler.setLevel(effective_level)
    root.addHandler(handler)
    root.setLevel(effective_level)

    third_party_defaults: dict[str, int] = {
        "uvicorn": effective_level,
        "uvicorn.error": effective_level,
        "uvicorn.access": logging.WARNING if effective_level <= logging.INFO else effective_level,
        "fastapi": effective_level,
        "sqlalchemy.engine": logging.WARNING,
        "sqlalchemy.pool": logging.WARNING,
        "redis": logging.WARNING,
        "httpx": logging.WARNING,
        "boto3": logging.WARNING,
        "botocore": logging.WARNING,
    }
    for name, lvl in third_party_defaults.items():
        logging.getLogger(name).setLevel(lvl)

    if extra_loggers:
        for name, raw_lvl in extra_loggers.items():
            if isinstance(raw_lvl, str):
                parsed: int = logging._nameToLevel.get(raw_lvl.upper(), effective_level)
            else:
                parsed = int(raw_lvl)
            logging.getLogger(name).setLevel(parsed)

    logging.getLogger(__name__).debug(
        "Structured JSON logging configured",
        extra={"log_level": logging.getLevelName(effective_level)},
    )

    return logging.getLogger("app")


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(name)
