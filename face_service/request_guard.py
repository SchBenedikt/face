"""Outer ASGI request guard for the single-library HTTP service.

Authenticates before multipart parsing, caps wire bytes (including chunked
requests), and bounds active requests for the whole response lifetime.
"""
from __future__ import annotations

import hmac
import threading
from collections.abc import Callable

from starlette.exceptions import HTTPException
from starlette.responses import JSONResponse

PUBLIC_GET = frozenset({
    "/", "/health", "/v1/health", "/ping", "/v1/ping",
    "/docs", "/docs/oauth2-redirect", "/openapi.json", "/redoc",
})
UPLOAD_PATHS = frozenset({"/detect", "/index/image", "/search/image", "/predict"})


def token_matches(authorization: str | None, token: str) -> bool:
    """Compare bytes to accept only a complete bearer value without Unicode errors."""
    return isinstance(authorization, str) and hmac.compare_digest(
        authorization.encode("utf-8"), ("Bearer " + token).encode("utf-8")
    )


def response_error(status: int, code: str, message: str, headers=None):
    return JSONResponse(
        {"detail": {"code": code, "message": message}},
        status_code=status,
        headers={"Cache-Control": "private, no-store", **(headers or {})},
    )


class RequestGuard:
    def __init__(
        self, app, *, token: str, max_image_bytes: int, max_batch_bytes: int,
        max_json_bytes: int, max_concurrent: int,
    ):
        self.app = app
        self.token = token.encode("utf-8")
        self.single_cap = max_image_bytes + 1024 * 1024  # bounded multipart framing
        self.batch_cap = min(max_image_bytes * 20, max_batch_bytes) + 1024 * 1024
        self.json_cap = max_json_bytes
        self.slots = threading.BoundedSemaphore(max_concurrent)

    async def __call__(self, scope, receive: Callable, send: Callable):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        path = str(scope.get("path") or "/")
        method = scope.get("method", "GET").upper()
        norm = path[3:] if path.startswith("/v1/") else path
        public = method in ("GET", "HEAD") and path in PUBLIC_GET
        headers = scope.get("headers", [])
        auth = [value for key, value in headers if key.lower() == b"authorization"]
        if self.token and not public and (
            len(auth) != 1 or not hmac.compare_digest(auth[0], b"Bearer " + self.token)
        ):
            return await response_error(
                401, "unauthorized", "invalid or missing bearer token",
                {"WWW-Authenticate": "Bearer"},
            )(scope, receive, send)
        cap = self.batch_cap if norm == "/search/images" else (
            self.single_cap if norm in UPLOAD_PATHS else self.json_cap
        )
        lengths = [value for key, value in headers if key.lower() == b"content-length"]
        if lengths:
            try:
                if len(lengths) != 1 or not lengths[0].isdigit():
                    raise ValueError()
                length = int(lengths[0])
            except (ValueError, OverflowError):
                return await response_error(400, "invalid_request", "invalid content length")(
                    scope, receive, send
                )
            if length > cap:
                return await response_error(413, "upload_too_large", "request exceeds byte limit")(
                    scope, receive, send
                )
        acquired = public or self.slots.acquire(blocking=False)
        if not acquired:
            return await response_error(
                503, "service_busy", "too many concurrent requests; retry shortly", {"Retry-After": "1"}
            )(scope, receive, send)

        received = 0
        started = False
        too_large = False
        rejection_sent = False

        async def bounded_receive():
            nonlocal received, too_large
            message = await receive()
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
                if received > cap:
                    too_large = True
                    raise HTTPException(
                        413, detail={"code": "upload_too_large", "message": "request exceeds byte limit"}
                    )
            return message

        async def private_send(message):
            nonlocal started, rejection_sent
            # FastAPI may translate a receive-time exception during body parsing
            # into an HTTP 400. Preserve the precise wire-limit error here,
            # before any downstream response bytes are sent.
            if too_large:
                if not rejection_sent and not started:
                    rejection_sent = True
                    started = True
                    await response_error(413, "upload_too_large", "request exceeds byte limit")(
                        scope, receive, send
                    )
                return
            if message["type"] == "http.response.start":
                started = True
                existing = list(message.get("headers", []))
                cache = next((v for k, v in existing if k.lower() == b"cache-control"), b"")
                if not public or path in ("/health", "/v1/health"):
                    existing = [(k, v) for k, v in existing if k.lower() != b"cache-control"]
                    # Token-protected media/metadata should not be retained by shared
                    # intermediaries or by a browser after credentials change.
                    if self.token or method not in ("GET", "HEAD"):
                        cache = b"private, no-store"
                    elif b"private" not in cache.lower():
                        cache = b"private, no-cache"
                    existing.append((b"cache-control", cache))
                    if self.token and not any(k.lower() == b"vary" for k, v in existing):
                        existing.append((b"vary", b"Authorization"))
                    # Do not let a response be interpreted as executable content.
                    if not any(k.lower() == b"x-content-type-options" for k, v in existing):
                        existing.append((b"x-content-type-options", b"nosniff"))
                    message = dict(message, headers=existing)
            await send(message)

        try:
            return await self.app(scope, bounded_receive, private_send)
        except HTTPException as exc:
            if rejection_sent:
                return
            if started or exc.status_code != 413:
                raise
            return await response_error(413, "upload_too_large", "request exceeds byte limit")(
                scope, receive, send
            )
        finally:
            if not public:
                self.slots.release()
