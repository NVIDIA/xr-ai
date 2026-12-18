# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Relay WebSocket messages and close codes for configured upstream services."""
from __future__ import annotations

import asyncio
import ssl
from collections.abc import Iterable
from contextlib import suppress
from wsgiref.util import is_hop_by_hop

import websockets
from fastapi import WebSocket, WebSocketDisconnect
from loguru import logger
from starlette.websockets import WebSocketState

# Keep cookies and the private hub issuer header local. The proxy negotiates WebSocket framing.
# wsgiref.util.is_hop_by_hop covers RFC 7230 Connection/Upgrade/Keep-Alive/etc.
_UPSTREAM_EXCLUDED_HEADERS = frozenset({
    "host", "cookie", "x-xr-ai-hub-request",
    "sec-websocket-key", "sec-websocket-version", "sec-websocket-extensions",
    "sec-websocket-protocol", "sec-websocket-accept",
})


def forward_headers(items: Iterable[tuple[str, str]]) -> dict[str, str]:
    return {
        k: v for k, v in items
        if not is_hop_by_hop(k) and k.lower() not in _UPSTREAM_EXCLUDED_HEADERS
    }


# RFC 6455 reserves these codes for local reporting.
_RESERVED_CLOSE_CODES = {1005, 1006, 1015}


async def relay_websocket(
    client: WebSocket, target: str, *, tls: ssl.SSLContext | None = None,
    ping_interval: float | None = 20, ping_timeout: float | None = 20,
) -> None:
    """Relay WebSocket frames and close codes between a client and its upstream."""
    headers = forward_headers(client.headers.items())
    options = {"ssl": tls} if tls is not None else {}
    close_code, close_reason = 1000, ""
    try:
        async with websockets.connect(
            target, additional_headers=headers, subprotocols=client.scope["subprotocols"] or None,
            max_size=None, proxy=None, compression=None, ping_interval=ping_interval, ping_timeout=ping_timeout,
            **options,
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
        # Upstream query strings may contain credentials.
        address = target.partition("?")[0]
        status = exc.response.status_code if isinstance(exc, websockets.InvalidStatus) else None
        if status is not None and status < 500:
            logger.debug("WebSocket upstream {} rejected the handshake: HTTP {}", address, status)
            close_code = 1008
        else:
            reason = f"HTTP {status}" if status is not None else type(exc).__name__
            logger.warning("WebSocket upstream {} failed: {}", address, reason)
            close_code = 1013
            if client.application_state is WebSocketState.CONNECTING:
                with suppress(WebSocketDisconnect, OSError):
                    await client.accept()
    finally:
        with suppress(RuntimeError, OSError, WebSocketDisconnect):
            await client.close(close_code, close_reason)
