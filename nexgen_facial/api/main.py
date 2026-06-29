"""Production FastAPI application for NexGen Facial Engine.

Safe use only: authorized consent-based 1:1 verification and enrolled-gallery matching.
Public surveillance, unauthorized tracking, and open-world identification are blocked.
"""
from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from api.middleware import (
    RequestIDMiddleware,
    SecurityHeadersMiddleware,
    RequestLoggingMiddleware,
    RateLimitMiddleware,
)
from api.schemas import HealthResponse
from api.routes_enrollment import router as enrollment_router
from api.routes_verification import router as verification_router
from api.routes_gallery import router as gallery_router
from api.routes_audit import router as audit_router

logger = logging.getLogger(__name__)

_SAFE_USE_NOTICE = (
    "This system is for authorized consent-based 1:1 identity verification "
    "and enrolled-gallery matching only. "
    "Not for public surveillance or unauthorized identification."
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifecycle: startup and shutdown hooks."""
    logger.info("NexGen Facial Engine API starting up")
    logger.info("Safe use notice: %s", _SAFE_USE_NOTICE)
    yield
    logger.info("NexGen Facial Engine API shutting down")


app = FastAPI(
    title="NexGen Facial Recognition Engine",
    description=(
        "Production API for authorized consent-based face verification and "
        "enrolled-gallery matching. "
        "All operations require active consent and a documented lawful-use reason."
    ),
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan,
)

# ---------------------------------------------------------------------------
# Middleware (order matters — outermost is applied last)
# ---------------------------------------------------------------------------
app.add_middleware(RequestIDMiddleware)
app.add_middleware(SecurityHeadersMiddleware)
app.add_middleware(RequestLoggingMiddleware)
app.add_middleware(RateLimitMiddleware, max_requests_per_minute=60)

# ---------------------------------------------------------------------------
# Routers
# ---------------------------------------------------------------------------
app.include_router(enrollment_router, prefix="/v1/enrollment", tags=["Enrollment"])
app.include_router(verification_router, prefix="/v1/verification", tags=["Verification"])
app.include_router(gallery_router, prefix="/v1/gallery", tags=["Gallery"])
app.include_router(audit_router, prefix="/v1/audit", tags=["Audit"])

# ---------------------------------------------------------------------------
# Exception handlers
# ---------------------------------------------------------------------------

@app.exception_handler(PermissionError)
async def permission_error_handler(request: Request, exc: PermissionError) -> JSONResponse:
    request_id = getattr(request.state, "request_id", "unknown")
    logger.warning("Permission denied [%s]: %s", request_id, exc)
    return JSONResponse(
        status_code=403,
        content={"error": "permission_denied", "detail": str(exc), "request_id": request_id},
    )


@app.exception_handler(ValueError)
async def value_error_handler(request: Request, exc: ValueError) -> JSONResponse:
    request_id = getattr(request.state, "request_id", "unknown")
    logger.warning("Validation error [%s]: %s", request_id, exc)
    return JSONResponse(
        status_code=422,
        content={"error": "validation_error", "detail": str(exc), "request_id": request_id},
    )


@app.exception_handler(FileNotFoundError)
async def not_found_handler(request: Request, exc: FileNotFoundError) -> JSONResponse:
    request_id = getattr(request.state, "request_id", "unknown")
    return JSONResponse(
        status_code=404,
        content={"error": "not_found", "detail": str(exc), "request_id": request_id},
    )


@app.exception_handler(Exception)
async def generic_error_handler(request: Request, exc: Exception) -> JSONResponse:
    request_id = getattr(request.state, "request_id", "unknown")
    logger.exception("Unhandled error [%s]: %s", request_id, exc)
    return JSONResponse(
        status_code=500,
        content={
            "error": "internal_server_error",
            "detail": "An internal error occurred. See server logs for details.",
            "request_id": request_id,
        },
    )


# ---------------------------------------------------------------------------
# Health endpoint
# ---------------------------------------------------------------------------

@app.get("/health", response_model=HealthResponse, tags=["System"])
async def health() -> HealthResponse:
    """System health check. Returns status and safe-use notice."""
    return HealthResponse(
        status="ok",
        version="1.0.0",
        safe_use_notice=_SAFE_USE_NOTICE,
    )


@app.get("/", include_in_schema=False)
async def root() -> JSONResponse:
    return JSONResponse(
        content={
            "service": "NexGen Facial Recognition Engine",
            "status": "ok",
            "safe_use": _SAFE_USE_NOTICE,
            "docs": "/docs",
        }
    )
