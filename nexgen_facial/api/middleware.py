"""FastAPI middleware for NexGen Facial Engine.

Provides:
- Request ID generation and injection
- Security response headers
- Audit context propagation
- Rate limit hook (skeleton for integration with Redis/token-bucket)
"""
from __future__ import annotations

import logging
import time
import uuid
from typing import Callable

from fastapi import Request, Response
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.types import ASGIApp

logger = logging.getLogger(__name__)


class RequestIDMiddleware(BaseHTTPMiddleware):
    """Inject a unique X-Request-ID header into every request and response."""

    async def dispatch(self, request: Request, call_next: Callable) -> Response:
        request_id = request.headers.get("X-Request-ID") or str(uuid.uuid4())
        # Store in request state for downstream handlers
        request.state.request_id = request_id
        response = await call_next(request)
        response.headers["X-Request-ID"] = request_id
        return response


class SecurityHeadersMiddleware(BaseHTTPMiddleware):
    """Add security response headers to every response."""

    _HEADERS: dict[str, str] = {
        "X-Content-Type-Options": "nosniff",
        "X-Frame-Options": "DENY",
        "X-XSS-Protection": "1; mode=block",
        "Referrer-Policy": "no-referrer",
        "Strict-Transport-Security": "max-age=31536000; includeSubDomains",
        "Content-Security-Policy": "default-src 'none'",
        "Cache-Control": "no-store",
        "Pragma": "no-cache",
    }

    async def dispatch(self, request: Request, call_next: Callable) -> Response:
        response = await call_next(request)
        for header, value in self._HEADERS.items():
            response.headers[header] = value
        return response


class RequestLoggingMiddleware(BaseHTTPMiddleware):
    """Log request method, path, status code, and latency."""

    async def dispatch(self, request: Request, call_next: Callable) -> Response:
        start = time.perf_counter()
        response = await call_next(request)
        duration_ms = (time.perf_counter() - start) * 1000
        request_id = getattr(request.state, "request_id", "unknown")
        logger.info(
            "%s %s → %d  %.1fms  [%s]",
            request.method,
            request.url.path,
            response.status_code,
            duration_ms,
            request_id,
        )
        return response


class RateLimitMiddleware(BaseHTTPMiddleware):
    """Basic in-memory rate limit hook.

    NOTE: For production, replace with a distributed rate limiter
    backed by Redis or similar. This implementation uses a simple
    per-IP request counter reset every minute. It is NOT suitable
    for multi-instance deployments.
    """

    def __init__(self, app: ASGIApp, max_requests_per_minute: int = 60) -> None:
        super().__init__(app)
        self.max_requests = max_requests_per_minute
        self._counters: dict[str, tuple[int, float]] = {}

    async def dispatch(self, request: Request, call_next: Callable) -> Response:
        client_ip = (request.client.host if request.client else "unknown")
        now = time.time()
        count, window_start = self._counters.get(client_ip, (0, now))
        if now - window_start > 60.0:
            count, window_start = 0, now
        count += 1
        self._counters[client_ip] = (count, window_start)
        if count > self.max_requests:
            from fastapi.responses import JSONResponse
            logger.warning("Rate limit exceeded for IP %s (%d/min)", client_ip, count)
            return JSONResponse(
                status_code=429,
                content={"error": "rate_limit_exceeded", "detail": "Too many requests"},
            )
        return await call_next(request)
