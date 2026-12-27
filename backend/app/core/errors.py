"""Centralized exception types and FastAPI error handlers with request ID tracking."""

import logging
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse


logger = logging.getLogger("shiftguard.errors")


class ShiftGuardError(Exception):
    """Base application exception with explicit HTTP status and error code."""

    def __init__(self, message: str, code: str = "shiftguard_error", status_code: int = 400):
        super().__init__(message)
        self.message = message
        self.code = code
        self.status_code = status_code


class ResourceNotReadyError(ShiftGuardError):
    """Raised when a requested model, dataset, or index is not yet available."""

    def __init__(self, message: str, code: str = "resource_not_ready"):
        super().__init__(message=message, code=code, status_code=503)


class ModelNotFoundError(ShiftGuardError):
    """Raised when a requested task or model version does not exist."""

    def __init__(self, message: str, code: str = "model_not_found"):
        super().__init__(message=message, code=code, status_code=404)


class VersionConflictError(ShiftGuardError):
    """Raised when the requested model_version mismatches the loaded artifact."""

    def __init__(self, message: str, code: str = "model_version_mismatch"):
        super().__init__(message=message, code=code, status_code=409)


class PayloadTooLargeError(ShiftGuardError):
    """Raised when request bytes or batch size exceed configured operational caps."""

    def __init__(self, message: str, code: str = "payload_too_large"):
        super().__init__(message=message, code=code, status_code=413)


class RateLimitExceededError(ShiftGuardError):
    """Raised when per-minute client rate budget is exceeded."""

    def __init__(self, message: str, code: str = "rate_limit_exceeded"):
        super().__init__(message=message, code=code, status_code=429)


def _req_id(request: Request) -> str | None:
    return getattr(request.state, "request_id", None)


def register_exception_handlers(app: FastAPI) -> None:
    @app.exception_handler(ShiftGuardError)
    async def handle_shiftguard_error(request: Request, exc: ShiftGuardError) -> JSONResponse:
        logger.warning("ShiftGuardError [%s] req=%s: %s", exc.code, _req_id(request), exc.message)
        return JSONResponse(
            status_code=exc.status_code,
            content={"request_id": _req_id(request), "error": {"code": exc.code, "message": exc.message}},
        )

    @app.exception_handler(RequestValidationError)
    async def handle_validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
        logger.warning("Validation error req=%s count=%d", _req_id(request), len(exc.errors()))
        # Return sanitized field locations without echoing sensitive raw input values
        safe_locs = [{"loc": e.get("loc"), "type": e.get("type"), "msg": e.get("msg")} for e in exc.errors()]
        return JSONResponse(
            status_code=422,
            content={
                "request_id": _req_id(request),
                "error": {
                    "code": "validation_error",
                    "message": "Request payload failed schema validation.",
                    "details": safe_locs,
                },
            },
        )

    @app.exception_handler(Exception)
    async def handle_unexpected_error(request: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled server exception req=%s: %s", _req_id(request), type(exc).__name__)
        return JSONResponse(
            status_code=500,
            content={
                "request_id": _req_id(request),
                "error": {
                    "code": "internal_server_error",
                    "message": "An unexpected internal error occurred.",
                },
            },
        )
