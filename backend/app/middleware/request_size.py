"""Enforce a bounded ASGI request body before route parsing.

The limit applies to the complete body exposed by ASGI, including multipart
boundaries and headers. It complements (rather than replaces) the upload
endpoint's smaller CSV-file limit and any reverse-proxy/server ingress cap.
"""

from __future__ import annotations

import json
from collections.abc import Awaitable, Callable
from typing import Any


ASGIReceive = Callable[[], Awaitable[dict[str, Any]]]
ASGISend = Callable[[dict[str, Any]], Awaitable[None]]
ASGIApp = Callable[[dict[str, Any], ASGIReceive, ASGISend], Awaitable[None]]
_TOO_LARGE_BODY = json.dumps(
    {"error": "Request body too large", "code": "REQUEST_TOO_LARGE"},
    separators=(",", ":"),
).encode("utf-8")


def _response_start(status_code: int, body: bytes) -> dict[str, Any]:
    return {
        "type": "http.response.start",
        "status": status_code,
        "headers": [
            (b"content-type", b"application/json"),
            (b"content-length", str(len(body)).encode("ascii")),
        ],
    }


class RequestBodyLimitMiddleware:
    """Bound request bodies without buffering the request in application memory."""

    def __init__(self, app: ASGIApp, max_bytes: int = 16 * 1024 * 1024) -> None:
        if max_bytes < 1:
            raise ValueError("max_bytes must be positive")
        self.app = app
        self.max_bytes = max_bytes

    async def __call__(self, scope: dict[str, Any], receive: ASGIReceive, send: ASGISend) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        content_lengths = [value for name, value in scope.get("headers", []) if name.lower() == b"content-length"]
        if len(content_lengths) > 1:
            await self._reject(send, 400, b'{"error":"Invalid Content-Length","code":"INVALID_CONTENT_LENGTH"}')
            return
        if content_lengths:
            try:
                declared_length = int(content_lengths[0])
            except (TypeError, ValueError):
                await self._reject(send, 400, b'{"error":"Invalid Content-Length","code":"INVALID_CONTENT_LENGTH"}')
                return
            if declared_length < 0:
                await self._reject(send, 400, b'{"error":"Invalid Content-Length","code":"INVALID_CONTENT_LENGTH"}')
                return
            if declared_length > self.max_bytes:
                await self._reject(send, 413, _TOO_LARGE_BODY)
                return

        state = {"bytes": 0, "too_large": False, "response_started": False, "response_completed": False}

        async def limited_receive() -> dict[str, Any]:
            if state["too_large"]:
                return {"type": "http.disconnect"}
            message = await receive()
            if message["type"] == "http.request":
                state["bytes"] += len(message.get("body", b""))
                if state["bytes"] > self.max_bytes:
                    state["too_large"] = True
                    return {"type": "http.disconnect"}
            return message

        async def limited_send(message: dict[str, Any]) -> None:
            if state["too_large"]:
                if message["type"] == "http.response.start":
                    state["response_started"] = True
                    await send(_response_start(413, _TOO_LARGE_BODY))
                elif message["type"] == "http.response.body" and state["response_started"]:
                    await send({"type": "http.response.body", "body": _TOO_LARGE_BODY, "more_body": False})
                    state["response_started"] = False
                    state["response_completed"] = True
                return
            await send(message)

        try:
            await self.app(scope, limited_receive, limited_send)
        except Exception:
            # Starlette may send its generic 500 response and then re-raise.
            # Once that response has been replaced with our 413, do not leak
            # the post-response exception back to the ASGI server/test client.
            if state["too_large"] and state["response_completed"]:
                return
            if state["too_large"] and not state["response_started"]:
                await self._reject(send, 413, _TOO_LARGE_BODY)
                return
            if state["too_large"] and state["response_started"]:
                await send({"type": "http.response.body", "body": _TOO_LARGE_BODY, "more_body": False})
                state["response_started"] = False
                state["response_completed"] = True
                return
            if not state["too_large"]:
                raise

    @staticmethod
    async def _reject(send: ASGISend, status_code: int, body: bytes) -> None:
        await send(_response_start(status_code, body))
        await send({"type": "http.response.body", "body": body, "more_body": False})
