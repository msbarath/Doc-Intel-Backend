from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any, cast

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

logger = logging.getLogger(__name__)


class PlatformException(Exception):
    """Base class for every domain/application-level exception raised by the platform.

    Subclasses capture an HTTP-appropriate status code alongside a stable
    ``code`` string that clients can switch on and a human-readable ``message``.
    Arbitrary structured context can be attached via the ``detail`` mapping and
    will be surfaced verbatim in the JSON error response.

    Attributes:
        code: Stable, snake_case identifier for the error family (e.g.
            ``"authentication_required"``).
        message: Short, human-readable description of the failure.
        http_status: HTTP status code that should accompany the response.
        detail: Optional structured data (field errors, offending input,
            upstream ids, ...) forwarded directly to the client.
    """

    code: str = "platform_error"
    message: str = "An unexpected platform error occurred"
    http_status: int = 500

    def __init__(
        self,
        *,
        message: str | None = None,
        detail: dict[str, Any] | None = None,
        code: str | None = None,
        http_status: int | None = None,
    ) -> None:
        super().__init__(message or self.message)
        self.code = code or self.code
        self.message = message or self.message
        self.http_status = http_status or self.http_status
        self.detail = detail

    def to_payload(self) -> dict[str, Any]:
        """Serialize the exception to the canonical error envelope body."""
        payload: dict[str, Any] = {
            "code": self.code,
            "message": self.message,
        }
        if self.detail is not None:
            payload["detail"] = self.detail
        return payload


class AuthenticationError(PlatformException):
    """Raised when a request carries missing, expired, or otherwise invalid
    authentication credentials.
    """

    code = "authentication_required"
    message = "Authentication is required to access this resource"
    http_status = 401


class AuthorizationError(PlatformException):
    """Raised when an authenticated identity lacks permission to perform the
    requested action.
    """

    code = "forbidden"
    message = "You are not authorized to perform this action"
    http_status = 403


class ValidationError(PlatformException):
    """Raised when business-level validation fails (distinct from Pydantic's
    request-schema validation which is handled separately).
    """

    code = "validation_error"
    message = "The provided input did not pass validation"
    http_status = 422


class NotFoundError(PlatformException):
    """Raised when the addressed resource does not exist or has been removed."""

    code = "not_found"
    message = "The requested resource was not found"
    http_status = 404


class ConflictError(PlatformException):
    """Raised when a request conflicts with the current state of the resource
    (duplicate creation, optimistic locking failure, ...).
    """

    code = "conflict"
    message = "The request conflicts with the current resource state"
    http_status = 409


class DependencyError(PlatformException):
    """Raised when an external dependency (database, cache, S3, vector store,
    downstream API, ...) is unavailable or returns an unrecoverable error.
    """

    code = "service_unavailable"
    message = "A required upstream service is temporarily unavailable"
    http_status = 503


class RateLimitError(PlatformException):
    """Raised when a client has exceeded its allowed request quota."""

    code = "rate_limit_exceeded"
    message = "Too many requests; please slow down and try again later"
    http_status = 429


def _build_response(exc: PlatformException) -> JSONResponse:
    return JSONResponse(
        status_code=exc.http_status,
        content={"detail": exc.to_payload()},
    )


def _make_platform_handler(
    exc_cls: type[PlatformException],
) -> Callable[[Request, Exception], JSONResponse]:
    log_level: int = logging.ERROR if exc_cls.http_status >= 500 else logging.WARNING

    def _handler(_request: Request, exc: Exception) -> JSONResponse:
        platform_exc = cast(PlatformException, exc)
        logger.log(
            log_level,
            "Handling platform exception",
            extra={
                "error_code": platform_exc.code,
                "http_status": platform_exc.http_status,
                "error_detail": platform_exc.detail,
            },
        )
        return _build_response(platform_exc)

    return _handler


def _validation_error_handler(
    _request: Request,
    exc: Exception,
) -> JSONResponse:
    validation_exc = cast(RequestValidationError, exc)
    normalized_errors: list[dict[str, Any]] = []
    for err in validation_exc.errors():
        normalized_errors.append(
            {
                "loc": list(err.get("loc", [])),
                "msg": err.get("msg", ""),
                "type": err.get("type", ""),
            }
        )
    payload = {
        "detail": {
            "code": "validation_error",
            "message": "Request validation failed",
            "detail": {"errors": normalized_errors},
        }
    }
    logger.warning(
        "Request validation failed",
        extra={"validation_errors": normalized_errors},
    )
    return JSONResponse(status_code=422, content=payload)


def _http_exception_handler(
    _request: Request,
    exc: Exception,
) -> JSONResponse:
    http_exc = cast(StarletteHTTPException, exc)
    if isinstance(http_exc.detail, str):
        message = http_exc.detail
        detail_body: dict[str, Any] | None = None
    elif isinstance(http_exc.detail, dict):
        message = str(http_exc.detail.get("message", http_exc.detail))
        detail_body = {"raw": http_exc.detail}
    else:
        message = str(http_exc.detail) if http_exc.detail is not None else "HTTP error"
        detail_body = None

    payload: dict[str, Any] = {
        "detail": {
            "code": f"http_{http_exc.status_code}",
            "message": message,
        }
    }
    if detail_body is not None:
        payload["detail"]["detail"] = detail_body

    log_level = logging.ERROR if http_exc.status_code >= 500 else logging.WARNING
    logger.log(
        log_level,
        "Handling HTTP exception",
        extra={"http_status": http_exc.status_code},
    )
    return JSONResponse(status_code=http_exc.status_code, content=payload)


def _generic_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    method = getattr(request, "method", "UNKNOWN")
    url = str(getattr(request, "url", ""))
    logger.exception(
        "Unhandled exception in request handler",
        extra={"method": method, "url": url},
    )
    payload = {
        "detail": {
            "code": "internal_server_error",
            "message": "An unexpected error occurred; our team has been notified",
        }
    }
    return JSONResponse(status_code=500, content=payload)


def install_exception_handlers(app: FastAPI) -> None:
    """Register structured-JSON error handlers on the given FastAPI application.

    Handlers are added for:

    * every concrete subclass of :class:`PlatformException` (discovered
      automatically via :meth:`__subclasses__`),
    * :class:`fastapi.RequestValidationError` so Pydantic schema violations
      are wrapped in the same error envelope,
    * :class:`starlette.exceptions.HTTPException` for consistency,
    * a final catch-all :class:`Exception` handler which logs the full
      traceback but returns only a generic 500 body to the client.
    """

    def _all_subclasses(cls: type[PlatformException]) -> list[type[PlatformException]]:
        seen: set[type[PlatformException]] = set()
        stack: list[type[PlatformException]] = list(cls.__subclasses__())
        while stack:
            sub = stack.pop()
            if sub in seen:
                continue
            seen.add(sub)
            stack.extend(sub.__subclasses__())
        return list(seen)

    for exc_cls in _all_subclasses(PlatformException):
        app.add_exception_handler(exc_cls, _make_platform_handler(exc_cls))

    app.add_exception_handler(PlatformException, _make_platform_handler(PlatformException))
    app.add_exception_handler(RequestValidationError, _validation_error_handler)
    app.add_exception_handler(StarletteHTTPException, _http_exception_handler)
    app.add_exception_handler(Exception, _generic_exception_handler)
