# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Forward LiveKit signaling and token validation to the LiveKit server."""
from __future__ import annotations

import asyncio
from collections.abc import Iterable
from contextlib import suppress
from wsgiref.util import is_hop_by_hop

import httpx
import websockets
from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import Response
from loguru import logger
from starlette.websockets import WebSocketState

# Keep client-origin cookies local and let the proxy negotiate WebSocket framing.
# wsgiref.util.is_hop_by_hop covers RFC 7230 Connection/Upgrade/Keep-Alive/etc.
_UPSTREAM_EXCLUDED_HEADERS = frozenset({
    "host", "cookie",
    "sec-websocket-key", "sec-websocket-version", "sec-websocket-extensions",
    "sec-websocket-protocol", "sec-websocket-accept",
})


def _forward_headers(items: Iterable[tuple[str, str]]) -> dict[str, str]:
    return {
        k: v for k, v in items
        if not is_hop_by_hop(k) and k.lower() not in _UPSTREAM_EXCLUDED_HEADERS
    }


# RFC 6455 reserves these codes for local reporting.
_RESERVED_CLOSE_CODES = {1005, 1006, 1015}
_RTC_PATHS = {"": "/rtc", "v1": "/rtc/v1"}


def _rtc_path(tail: str) -> str:
    try:
        return _RTC_PATHS[tail]
    except KeyError:
        raise HTTPException(status_code=404) from None


async def proxy_validate(
    client: httpx.AsyncClient,
    lk_internal_http: str,
    request: Request,
    tail: str = "",
) -> Response:
    qs = str(request.url.query)
    headers = _forward_headers(request.headers.items())
    # Build an explicit request to keep the shared client's cookie jar out of the relay.
    request = httpx.Request("GET", f"{lk_internal_http}{_rtc_path(tail)}/validate?{qs}", headers=headers)
    try:
        r = await client.send(request)
    except httpx.RequestError as exc:
        logger.warning("LiveKit validation upstream {} failed: {}", lk_internal_http, type(exc).__name__)
        return Response("LiveKit validation is unavailable.", status_code=502)
    return Response(
        content=r.content,
        status_code=r.status_code,
        media_type=r.headers.get("content-type", "text/plain"),
    )


async def pump_rtc_ws(
    client_ws: WebSocket,
    lk_internal_ws: str,
    tail: str = "",
) -> None:
    if tail not in _RTC_PATHS:
        await client_ws.close(code=1008)
        return
    qs = client_ws.scope.get("query_string", b"").decode()
    target = f"{lk_internal_ws}{_RTC_PATHS[tail]}?{qs}"
    await proxy_signaling_websocket(client_ws, target)


async def proxy_signaling_websocket(
    client: WebSocket, target: str, *, ping_interval: float | None = 20, ping_timeout: float | None = 20,
) -> None:
    """Relay signaling frames and close codes between a client and its upstream."""
    headers = _forward_headers(client.headers.items())
    close_code, close_reason = 1000, ""
    try:
        async with websockets.connect(
            target, additional_headers=headers, subprotocols=client.scope["subprotocols"] or None,
            max_size=None, proxy=None, compression=None, ping_interval=ping_interval, ping_timeout=ping_timeout,
        ) as upstream:
            try:
                await client.accept(subprotocol=upstream.subprotocol)
            except OSError:
                return

            async def forward_client() -> None:
                with suppress(websockets.ConnectionClosed):
                    while True:
                        message = await client.receive()
                        if message["type"] == "websocket.disconnect":
                            code = message["code"]
                            if code not in _RESERVED_CLOSE_CODES:
                                await upstream.close(code, message.get("reason") or "")
                            return
                        data = message.get("text")
                        await upstream.send(data if data is not None else message["bytes"])

            async def forward_upstream() -> None:
                with suppress(websockets.ConnectionClosed, WebSocketDisconnect):
                    async for data in upstream:
                        if isinstance(data, bytes):
                            await client.send_bytes(data)
                        else:
                            await client.send_text(data)

            tasks = [asyncio.create_task(forward_client()), asyncio.create_task(forward_upstream())]
            try:
                await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
                close_code = upstream.close_code or 1000
                close_reason = upstream.close_reason or ""
                if close_code in _RESERVED_CLOSE_CODES:
                    close_code, close_reason = (1000 if close_code == 1005 else 1011), ""
            finally:
                for task in tasks:
                    task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)
    except WebSocketDisconnect:
        return
    except (OSError, websockets.WebSocketException) as exc:
        # LiveKit signaling requests can include a bearer token in the query.
        address = target.partition("?")[0]
        status = exc.response.status_code if isinstance(exc, websockets.InvalidStatus) else None
        if status is not None and status < 500:
            logger.debug("Signaling upstream {} rejected the handshake: HTTP {}", address, status)
            close_code = 1008
        else:
            reason = f"HTTP {status}" if status is not None else type(exc).__name__
            logger.warning("Signaling upstream {} failed: {}", address, reason)
            close_code = 1013
            if client.application_state is WebSocketState.CONNECTING:
                with suppress(WebSocketDisconnect, OSError):
                    await client.accept()
    finally:
        with suppress(RuntimeError, OSError, WebSocketDisconnect):
            await client.close(close_code, close_reason)


def mount_rtc_proxy(
    app: FastAPI,
    *,
    client: httpx.AsyncClient,
    lk_internal_http: str,
    lk_internal_ws: str,
) -> None:
    """Register the four /rtc[/<version>] routes on *app*.

    The ``{tail:path}`` segment carries the SDK's protocol version (``v1``
    for livekit-client v2.x); the empty-tail routes preserve the pre-v2
    plain ``/rtc`` form. Both pairs preserve the LiveKit Swift SDK's
    ``Authorization: Bearer`` header and keep client-origin cookies local.
    Any ``tail`` outside ``_RTC_PATHS`` is rejected (404 for HTTP, handshake
    denied before accept for WebSocket).
    """
    @app.get("/rtc/validate")
    async def _rtc_validate_root(request: Request) -> Response:
        return await proxy_validate(client, lk_internal_http, request)

    @app.get("/rtc/{tail:path}/validate")
    async def _rtc_validate_versioned(tail: str, request: Request) -> Response:
        return await proxy_validate(client, lk_internal_http, request, tail)

    @app.websocket("/rtc")
    async def _rtc_ws_root(client_ws: WebSocket) -> None:
        await pump_rtc_ws(client_ws, lk_internal_ws)

    @app.websocket("/rtc/{tail:path}")
    async def _rtc_ws_versioned(client_ws: WebSocket, tail: str) -> None:
        await pump_rtc_ws(client_ws, lk_internal_ws, tail)
