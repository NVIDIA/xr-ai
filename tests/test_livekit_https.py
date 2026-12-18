# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Contracts for the standalone service's HTTPS routes."""

from __future__ import annotations

from contextlib import asynccontextmanager

import httpx
import pytest
from fastapi.testclient import TestClient
from livekit.api import TokenVerifier
from livekit_server._https import _build_app
from livekit_server.config import LiveKitServerConfig
from starlette.websockets import WebSocketDisconnect
from xr_ai_livekit_http import _proxy


async def test_issuer_signs_for_the_configured_room_and_reserves_the_hub_identity():
    cfg = LiveKitServerConfig(
        "test-key",
        "test-secret-at-least-32-bytes-long",
        room_name="test-room",
        hub_identity="test-hub",
    )
    async with httpx.AsyncClient() as upstream:
        transport = httpx.ASGITransport(app=_build_app(cfg, upstream))
        async with httpx.AsyncClient(transport=transport, base_url="https://livekit.test") as client:
            reply = await client.get("/token", params={"identity": "guest", "room": "other-room"})
            rejected = await client.get("/token", params={"identity": cfg.hub_identity})
            empty_identity = await client.get("/token", params={"identity": ""})

    assert reply.status_code == 200
    assert reply.headers["cache-control"] == "no-store"
    payload = reply.json()
    assert payload.keys() == {"room", "token"}
    assert payload["room"] == cfg.room_name
    claims = TokenVerifier(cfg.api_key, cfg.api_secret).verify(payload["token"])
    assert claims.identity == "guest"
    assert claims.video.room_join
    assert claims.video.room == cfg.room_name
    assert not claims.video.room_admin
    assert rejected.status_code == 400
    assert empty_identity.status_code == 422


async def test_standalone_https_validation_only_forwards_signaling_paths():
    upstream_requests = []

    def upstream(request: httpx.Request) -> httpx.Response:
        upstream_requests.append(request)
        return httpx.Response(200, text="ok")

    cfg = LiveKitServerConfig("test-key", "test-secret", lk_port_ws=7999)
    async with httpx.AsyncClient(transport=httpx.MockTransport(upstream)) as proxy:
        transport = httpx.ASGITransport(app=_build_app(cfg, proxy))
        async with httpx.AsyncClient(transport=transport, base_url="https://livekit.test") as client:
            preflight = await client.options("/rtc/v1/validate", headers={
                "Origin": "https://hub.test",
                "Access-Control-Request-Method": "GET",
                "Access-Control-Request-Headers": "Authorization",
            })
            allowed = await client.get("/rtc/v1/validate", params={"protocol": "test"}, headers={
                "Cookie": "session=private", "Authorization": "Bearer test",
            })
            denied = await client.get("/rtc/unknown/validate")

    assert preflight.status_code == 200
    assert allowed.status_code == 200
    assert denied.status_code == 404
    forwarded, = upstream_requests
    assert str(forwarded.url) == "http://127.0.0.1:7999/rtc/v1/validate?protocol=test"
    assert forwarded.headers.get("cookie") is None
    assert forwarded.headers["authorization"] == "Bearer test"


async def test_standalone_signaling_uses_direct_websocket_without_browser_cookies(monkeypatch):
    connections = []

    class ClosedUpstream:
        def __aiter__(self):
            return self

        async def __anext__(self):
            raise StopAsyncIteration

        async def close(self):
            pass

    @asynccontextmanager
    async def connect(target, **options):
        connections.append((target, options))
        yield ClosedUpstream()

    monkeypatch.setattr(_proxy.websockets, "connect", connect)
    cfg = LiveKitServerConfig("test-key", "test-secret", lk_port_ws=7999)
    async with httpx.AsyncClient() as upstream:
        with TestClient(_build_app(cfg, upstream)) as client:
            with client.websocket_connect("/rtc/v1", headers={"Cookie": "session=private"}):
                pass
            with pytest.raises(WebSocketDisconnect) as rejected:
                with client.websocket_connect("/rtc/unknown"):
                    pytest.fail("accepted an unknown LiveKit signaling route")
            assert rejected.value.code == 1008

    ((target, options),) = connections
    assert target.split("?")[0] == "ws://127.0.0.1:7999/rtc/v1"
    assert "cookie" not in options["additional_headers"]
    assert options["proxy"] is None
