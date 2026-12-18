from __future__ import annotations

import hmac
from typing import Any, Callable
from app.security.request_context import set_scope_assertion, reset_scope_assertion


class InternalBearerMiddleware:
    """Authenticate private A2A requests and cap their streamed bodies."""

    def __init__(self, app: Callable[..., Any], token: str, max_body_bytes: int = 256 * 1024):
        if len(token) < 32:
            raise RuntimeError("A dedicated A2A service token of at least 32 characters is required")
        if max_body_bytes < 1024:
            raise ValueError("max_body_bytes must be at least 1024")
        self.app = app
        self.expected = f"Bearer {token}".encode("utf-8")
        self.max_body_bytes = max_body_bytes

    async def _reject(self, send, status: int, detail: bytes) -> None:
        await send({
            "type": "http.response.start", "status": status,
            "headers": [(b"content-type", b"application/json"),
                        (b"content-length", str(len(detail)).encode("ascii")),
                        (b"cache-control", b"no-store")],
        })
        await send({"type": "http.response.body", "body": detail})

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        headers = {key.lower(): value for key, value in scope.get("headers", [])}
        supplied = headers.get(b"authorization", b"")
        if not hmac.compare_digest(supplied, self.expected):
            await self._reject(send, 401, b'{"error":"unauthorized"}')
            return

        content_length = headers.get(b"content-length")
        if content_length:
            try:
                if int(content_length) > self.max_body_bytes:
                    await self._reject(send, 413, b'{"error":"request_too_large"}')
                    return
            except ValueError:
                await self._reject(send, 400, b'{"error":"invalid_content_length"}')
                return

        assertion = headers.get(b"x-search4cure-scope", b"").decode("ascii", errors="ignore")
        try:
            scope_token = set_scope_assertion(assertion)
        except PermissionError:
            await self._reject(send, 400, b'{"error":"invalid_user_scope"}')
            return

        consumed = 0
        async def limited_receive():
            nonlocal consumed
            message = await receive()
            if message.get("type") == "http.request":
                consumed += len(message.get("body", b""))
                if consumed > self.max_body_bytes:
                    raise _BodyTooLarge()
            return message

        try:
            await self.app(scope, limited_receive, send)
        except _BodyTooLarge:
            await self._reject(send, 413, b'{"error":"request_too_large"}')
        finally:
            reset_scope_assertion(scope_token)


class _BodyTooLarge(Exception):
    pass
