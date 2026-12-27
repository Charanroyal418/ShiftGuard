"""Operational safeguard middlewares: X-Request-ID, payload size cap, and sliding-window rate limiter."""

from __future__ import annotations

import time
import uuid
from collections import defaultdict, deque

from fastapi import Request
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware


class SafeguardMiddleware(BaseHTTPMiddleware):
    """Enforces request IDs, payload byte size limits, and per-client rate limits cleanly."""

    def __init__(self, app, max_request_bytes: int = 262144, rate_limit_per_minute: int = 120) -> None:
        super().__init__(app)
        self.max_request_bytes = max_request_bytes
        self.rate_limit_per_minute = rate_limit_per_minute
        self._hits: dict[str, deque[float]] = defaultdict(deque)

    async def dispatch(self, request: Request, call_next):
        req_id = request.headers.get("X-Request-ID") or f"req-{uuid.uuid4().hex[:12]}"
        request.state.request_id = req_id

        # 1. Payload size check before loading large request bodies into memory
        content_len = request.headers.get("content-length")
        if content_len and int(content_len) > self.max_request_bytes:
            return JSONResponse(
                status_code=413,
                content={
                    "request_id": req_id,
                    "error": {
                        "code": "payload_too_large",
                        "message": f"Request body exceeds max limit of {self.max_request_bytes} bytes.",
                    },
                },
            )

        body = await request.body()
        if len(body) > self.max_request_bytes:
            return JSONResponse(
                status_code=413,
                content={
                    "request_id": req_id,
                    "error": {
                        "code": "payload_too_large",
                        "message": f"Request body exceeds max limit of {self.max_request_bytes} bytes.",
                    },
                },
            )

        # 2. Lightweight in-memory sliding-window rate limiter (local-first safeguard)
        if self.rate_limit_per_minute > 0 and request.url.path.startswith("/api/"):
            client_key = request.client.host if request.client else "local"
            now = time.monotonic()
            q = self._hits[client_key]
            while q and (now - q[0]) > 60.0:
                q.popleft()
            if len(q) >= self.rate_limit_per_minute:
                return JSONResponse(
                    status_code=429,
                    content={
                        "request_id": req_id,
                        "error": {
                            "code": "rate_limit_exceeded",
                            "message": f"Rate limit of {self.rate_limit_per_minute} requests/minute exceeded.",
                        },
                    },
                )
            q.append(now)

        response = await call_next(request)
        response.headers["X-Request-ID"] = req_id
        return response
