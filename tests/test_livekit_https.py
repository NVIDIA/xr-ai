# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Contracts for the standalone service's HTTPS routes."""

from __future__ import annotations

import ssl
from contextlib import asynccontextmanager
from dataclasses import replace
from unittest.mock import Mock

import httpx
import pytest
from device_io_hub._errors import StartupError
from device_io_hub.transport.livekit._token import request_room_token
from device_io_hub.transport.livekit.config import LiveKitConnectorConfig
from fastapi.testclient import TestClient
from livekit.api import TokenVerifier
from livekit_server._https import LiveKitEndpoint, _build_app
from livekit_server.config import LiveKitServerConfig
from starlette.websockets import WebSocketDisconnect
from xr_ai_livekit_http import make_room_token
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


@pytest.mark.parametrize("identity", ["guest", LiveKitConnectorConfig().identity])
async def test_issuer_signs_for_the_configured_room(identity):
    cfg = LiveKitServerConfig(
        "test-key",
        "test-secret-at-least-32-bytes-long",
        room_name="test-room",
    )
    async with httpx.AsyncClient() as upstream:
        transport = httpx.ASGITransport(app=_build_app(cfg, upstream), client=("192.0.2.5", 42345))
        async with httpx.AsyncClient(transport=transport, base_url="https://livekit.test") as client:
            reply = await client.get(
                "/token",
                params={"identity": identity, "room": "other-room"},
                headers={"Origin": "https://browser.test"},
            )
            empty_identity = await client.get("/token", params={"identity": ""})
            post = await client.post("/token")

    assert reply.status_code == 200
    assert reply.headers["cache-control"] == "no-store"
    payload = reply.json()
    assert payload.keys() == {"room", "token"}
    assert payload["room"] == cfg.room_name
    claims = TokenVerifier(cfg.api_key, cfg.api_secret).verify(payload["token"])
    assert claims.identity == identity
    assert claims.video.room_join
    assert claims.video.room == cfg.room_name
    assert not claims.video.room_admin
    assert empty_identity.status_code == 422
    assert post.status_code == 405


async def test_bundled_issuer_serves_hub_and_client_tokens_on_one_listener():
    server = LiveKitServerConfig(
        "test-key", "test-secret-at-least-32-bytes-long",
        room_name="test-room",
    )
    issuer = LiveKitEndpoint(server)
    assert issuer._server.config.host == "127.0.0.1"
    # Bind an OS-selected port inside the service, with no release-and-rebind gap.
    issuer._server.config.port = 0
    try:
        await issuer.start()
        port = issuer._socket.getsockname()[1]
        cfg = LiveKitConnectorConfig(
            lk_token_url=f"http://127.0.0.1:{port}/token",
            room_name=server.room_name,
        )
        hub = TokenVerifier(server.api_key, server.api_secret).verify(await request_room_token(cfg))
        assert (hub.identity, hub.video.room) == (cfg.identity, cfg.room_name)
        assert hub.video.room_join and not hub.video.room_admin
        async with httpx.AsyncClient(trust_env=False) as client:
            reply = await client.get(cfg.lk_token_url, params={"identity": cfg.identity})
            assert reply.status_code == 200
            assert reply.headers["cache-control"] == "no-store"
            assert reply.json().keys() == {"token", "room"}
            assert (await client.post(cfg.lk_token_url)).status_code == 405
        guest = TokenVerifier(server.api_key, server.api_secret).verify(
            await request_room_token(replace(cfg, identity="guest")),
        )
        assert guest.identity == "guest"
        with pytest.raises(StartupError, match="different room"):
            await request_room_token(replace(cfg, room_name="wrong-room"))
    finally:
        await issuer.stop()


_EXPECTED_TOKEN = make_room_token("test-key", "test-secret-at-least-32-bytes-long", "xr-room", "hub+test/1")
_WRONG_ROOM_TOKEN = make_room_token("test-key", "test-secret-at-least-32-bytes-long", "other", "hub+test/1")


@pytest.mark.parametrize(("response", "error"), [
    (httpx.Response(200, json={"token": f" {_EXPECTED_TOKEN} ", "room": "xr-room"}), None),
    (httpx.Response(200, text=f" {_EXPECTED_TOKEN}\n"), None),
    (httpx.Response(503, text="issuer response detail"), "HTTP 503"),
    (httpx.Response(403, text="issuer response detail"), "HTTP 403"),
    (httpx.Response(307, headers={"Location": "https://elsewhere.example/token"}), "HTTP 307"),
    (httpx.Response(200, content=b"x" * (64 * 1024 + 1)), "oversized response"),
    (httpx.Response(200, text="issuer response detail"), "returned no room token"),
    (httpx.Response(200, json=["issuer response detail"]), "returned no room token"),
    (httpx.Response(200, json={"token": " "}), "returned no room token"),
    (httpx.Response(200, json={"token": 10}), "returned no room token"),
    (httpx.Response(200, json={"token": _WRONG_ROOM_TOKEN}), "returned a token for a different room"),
    (httpx.Response(200, text=_WRONG_ROOM_TOKEN), "returned a token for a different room"),
    (httpx.Response(200, text="e30.e30.signature"), "returned a token without a room claim"),
    (httpx.Response(200, json={"token": "header.%%%.signature"}), "returned a token without a room claim"),
    (None, "Could not reach LiveKit token issuer"),
])
async def test_token_client_validates_external_issuer_response(response, error, monkeypatch):
    from device_io_hub.transport.livekit import _token

    issuer = "https://issuer.example/service/token"
    cfg = LiveKitConnectorConfig(
        lk_internal_url="wss://signaling.example/livekit",
        lk_token_url=issuer,
        identity="hub+test/1",
    )

    def issue(request):
        assert request.method == "GET"
        assert str(request.url.copy_with(query=None)) == issuer
        assert list(request.url.params.multi_items()) == [("identity", cfg.identity)]
        assert request.content == b""
        if response is None:
            raise httpx.ConnectError("issuer response detail", request=request)
        return response

    http_client = httpx.AsyncClient

    def client(**options):
        assert options["trust_env"] is False
        assert isinstance(options["verify"], ssl.SSLContext)
        assert options["verify"].verify_mode == ssl.CERT_REQUIRED
        return http_client(transport=httpx.MockTransport(issue), **options)

    prepared = Mock(return_value=("leaf", "key", "ca"))
    monkeypatch.setattr(_token, "prepared_development_certificates", prepared)
    monkeypatch.setattr(_token.httpx, "AsyncClient", client)
    if error is None:
        assert await request_room_token(cfg) == _EXPECTED_TOKEN
    else:
        with pytest.raises(StartupError, match=error) as caught:
            await request_room_token(cfg)

        assert issuer in str(caught.value)
        assert cfg.identity not in str(caught.value)
        assert "issuer response detail" not in str(caught.value)
        assert caught.value.__cause__ is None
    prepared.assert_not_called()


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
