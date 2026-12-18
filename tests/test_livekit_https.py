# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Contracts for the standalone service's HTTPS routes."""

from __future__ import annotations

import json
import ssl
from contextlib import asynccontextmanager
from dataclasses import replace

import httpx
import pytest
from device_io_hub._errors import StartupError
from device_io_hub.transport.livekit._token import request_room_token
from device_io_hub.transport.livekit.config import LiveKitConnectorConfig
from fastapi.testclient import TestClient
from livekit.api import TokenVerifier
from livekit_server._https import LocalTokenIssuer, _build_app, _build_local_issuer
from livekit_server.config import LiveKitServerConfig
from loguru import logger
from starlette.websockets import WebSocketDisconnect
from xr_ai_web_proxy import _relay


async def test_public_https_root_shows_certificate_confirmation():
    cfg = LiveKitServerConfig("test-key", "test-secret-at-least-32-bytes-long")
    async with httpx.AsyncClient() as upstream:
        transport = httpx.ASGITransport(app=_build_app(cfg, upstream))
        async with httpx.AsyncClient(transport=transport, base_url="https://livekit.test") as client:
            reply = await client.get("/")
            missing = await client.get("/index.html")

    assert reply.status_code == 200
    assert reply.headers["content-type"].startswith("text/html")
    assert "<h1>Certificate Accepted</h1>" in reply.text
    assert "close this tab and return to the web client" in reply.text
    assert missing.status_code == 404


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
            hub_post = await client.post("/token", json={
                "participant_identity": cfg.hub_identity, "room_name": cfg.room_name,
            })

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
    assert hub_post.status_code == 405


async def test_bundled_local_issuer_only_issues_hub_tokens():
    server = LiveKitServerConfig(
        "test-key", "test-secret-at-least-32-bytes-long",
        room_name="test-room", hub_identity="test-hub",
    )
    issuer = LocalTokenIssuer(server)
    assert (issuer._server.config.host, issuer._server.config.proxy_headers) == ("127.0.0.1", False)
    # Bind an OS-selected port inside the service, with no release-and-rebind gap.
    issuer._server.config.port = 0
    try:
        await issuer.start()
        port = issuer._socket.getsockname()[1]
        cfg = LiveKitConnectorConfig(
            lk_token_url=f"http://127.0.0.1:{port}/token",
            room_name=server.room_name, identity=server.hub_identity,
        )
        hub = TokenVerifier(server.api_key, server.api_secret).verify(await request_room_token(cfg))
        assert (hub.identity, hub.video.room) == (cfg.identity, cfg.room_name)
        assert hub.video.room_join and not hub.video.room_admin
        async with httpx.AsyncClient(trust_env=False) as client:
            assert (await client.get(cfg.lk_token_url, params={"identity": "guest"})).status_code == 405
        with pytest.raises(StartupError, match="HTTP 403"):
            await request_room_token(replace(cfg, identity="guest"))
        with pytest.raises(StartupError, match="HTTP 403"):
            await request_room_token(replace(cfg, room_name="wrong-room"))
    finally:
        await issuer.stop()


_LOCAL_ONLY = "The hub token issuer accepts local services only"
_MARKER_REQUIRED = "The hub token issuer requires X-XR-AI-Hub-Request: 1"
_WRONG_ROOM_OR_IDENTITY = "The requested hub identity or room does not match this issuer"
_HUB_MARKER = {"X-XR-AI-Hub-Request": "1"}


@pytest.mark.parametrize(("remote", "headers", "wrong_identity", "detail"), [
    ("192.0.2.5", {"X-Forwarded-For": "127.0.0.1", **_HUB_MARKER}, False, _LOCAL_ONLY),
    ("127.0.0.1", {"Origin": "https://browser.test", **_HUB_MARKER}, False, _LOCAL_ONLY),
    ("127.0.0.1", {}, False, _MARKER_REQUIRED),
    ("127.0.0.1", {"X-XR-AI-Hub-Request": "unrecognized"}, False, _MARKER_REQUIRED),
    ("127.0.0.1", _HUB_MARKER, True, _WRONG_ROOM_OR_IDENTITY),
])
async def test_hub_token_rejection_logs_a_fixed_reason(remote, headers, wrong_identity, detail):
    cfg = LiveKitServerConfig("test-key", "test-secret-at-least-32-bytes-long")
    transport = httpx.ASGITransport(app=_build_local_issuer(cfg), client=(remote, 42345))
    identity = "unexpected-participant" if wrong_identity else cfg.hub_identity
    warnings = []
    sink = logger.add(warnings.append, level="WARNING", format="{message}")
    try:
        async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1") as client:
            reply = await client.post("/token", headers=headers, json={
                "participant_identity": identity, "room_name": cfg.room_name,
            })
    finally:
        logger.remove(sink)

    assert reply.status_code == 403
    assert reply.json()["detail"] == detail
    assert [warning.strip() for warning in warnings] == [f"Rejected a hub token request: {detail}"]


@pytest.mark.parametrize(("response", "error"), [
    (httpx.Response(503, text="issuer response detail"), "HTTP 503"),
    (httpx.Response(403, text="issuer response detail"), "room and identity match.*issuer logs"),
    (httpx.Response(307, headers={"Location": "https://elsewhere.example/token"}), "HTTP 307"),
    (httpx.Response(200, content=b"x" * (64 * 1024 + 1)), "oversized response"),
    (httpx.Response(200, text="issuer response detail"), "returned no room token"),
    (httpx.Response(200, json=["issuer response detail"]), "returned no room token"),
    (httpx.Response(200, json={"participant_token": " "}), "returned no room token"),
    (httpx.Response(200, json={"participant_token": 10}), "returned no room token"),
    (httpx.Response(200, json={"participant_token": "issuer response detail", "room_name": "other"}),
     "returned a token for a different room"),
    (None, "Could not reach LiveKit token issuer"),
])
async def test_token_client_validates_external_issuer_response(response, error, monkeypatch):
    from device_io_hub.transport.livekit import _token

    cfg = LiveKitConnectorConfig(
        lk_internal_url="wss://signaling.example/livekit",
        lk_token_url="https://issuer.example/service/token",
    )

    def issue(request):
        assert request.method == "POST"
        assert str(request.url) == cfg.lk_token_url
        assert json.loads(request.content) == {
            "participant_identity": cfg.identity, "room_name": cfg.room_name,
        }
        if response is None:
            raise httpx.ConnectError("issuer response detail", request=request)
        return response

    http_client = httpx.AsyncClient

    def client(**options):
        assert options["trust_env"] is False
        assert isinstance(options["verify"], ssl.SSLContext)
        assert options["verify"].verify_mode == ssl.CERT_REQUIRED
        return http_client(transport=httpx.MockTransport(issue), **options)

    monkeypatch.setattr(_token.httpx, "AsyncClient", client)
    with pytest.raises(StartupError, match=error) as caught:
        await request_room_token(cfg)

    assert cfg.lk_token_url in str(caught.value)
    assert "issuer response detail" not in str(caught.value)
    assert caught.value.__cause__ is None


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
        subprotocol = None
        close_code = 1000
        close_reason = ""

        def __aiter__(self):
            return self

        async def __anext__(self):
            raise StopAsyncIteration

        async def close(self, code=1000, reason="") -> None:
            pass

    @asynccontextmanager
    async def connect(target, **options):
        connections.append((target, options))
        yield ClosedUpstream()

    monkeypatch.setattr(_relay.websockets, "connect", connect)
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



async def test_standalone_livekit_denies_upstream_auth_failure_before_websocket_accept(monkeypatch):
    from websockets import InvalidStatus
    from websockets.datastructures import Headers
    from websockets.http11 import Response

    @asynccontextmanager
    async def reject(_target, **_options):
        raise InvalidStatus(Response(401, "Unauthorized", Headers()))
        yield

    monkeypatch.setattr(_relay.websockets, "connect", reject)
    cfg = LiveKitServerConfig("test-key", "test-secret")
    async with httpx.AsyncClient() as upstream:
        with TestClient(_build_app(cfg, upstream)) as client:
            with pytest.raises(WebSocketDisconnect) as rejected:
                with client.websocket_connect("/rtc"):
                    pytest.fail("upstream rejected the handshake")
    assert rejected.value.code == 1008
