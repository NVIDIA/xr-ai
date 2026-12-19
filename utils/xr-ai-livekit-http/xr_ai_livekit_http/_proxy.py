# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Forward LiveKit signaling and token validation to the LiveKit server."""
from __future__ import annotations

import httpx
from fastapi import FastAPI, HTTPException, Request, WebSocket
from fastapi.responses import Response
from loguru import logger
from xr_ai_web_proxy import forward_headers, relay_websocket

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
    headers = forward_headers(request.headers.items())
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
    await relay_websocket(client_ws, target)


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
