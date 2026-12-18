from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Any


class _BodyTooLarge(Exception):
    pass


class RequestBodyLimitMiddleware:
    """Enforce actual streamed request-body limits, including chunked requests.

    Content-Length is checked as an early rejection hint, but the byte counter
    below is authoritative and also covers requests without Content-Length.
    """

    def __init__(
        self,
        app: Callable[..., Awaitable[None]],
        *,
        upload_limit_bytes: int,
        api_limit_bytes: int = 64 * 1024,
    ) -> None:
        self.app = app
        self.upload_limit_bytes = upload_limit_bytes
        self.api_limit_bytes = api_limit_bytes

    async def __call__(self, scope: dict[str, Any], receive, send) -> None:
        if scope.get("type") != "http" or scope.get("method") not in {"POST", "PUT", "PATCH"}:
            await self.app(scope, receive, send)
            return

        path = scope.get("path", "")
        is_upload = path in {"/api/upload", "/api/image-query"}
        limit = self.upload_limit_bytes if is_upload else self.api_limit_bytes
        headers = {key.lower(): value for key, value in scope.get("headers", [])}
        content_length = headers.get(b"content-length")
        if content_length:
            try:
                if int(content_length) > limit:
                    await self._reject(send)
                    return
            except ValueError:
                await self._reject(send, status=400, detail=b'{"detail":"Invalid Content-Length"}')
                return

        consumed = 0

        async def limited_receive():
            nonlocal consumed
            message = await receive()
            if message.get("type") == "http.request":
                consumed += len(message.get("body", b""))
                if consumed > limit:
                    raise _BodyTooLarge
            return message

        try:
            await self.app(scope, limited_receive, send)
        except _BodyTooLarge:
            await self._reject(send)

    @staticmethod
    async def _reject(send, *, status: int = 413, detail: bytes = b'{"detail":"Request body too large"}') -> None:
        await send({
            "type": "http.response.start",
            "status": status,
            "headers": [
                (b"content-type", b"application/json"),
                (b"content-length", str(len(detail)).encode("ascii")),
                (b"cache-control", b"no-store"),
            ],
        })
        await send({"type": "http.response.body", "body": detail})
