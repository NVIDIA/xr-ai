# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Upstream path selection in the /rtc reverse proxy."""

from __future__ import annotations

import asyncio
from collections.abc import Iterator
from contextlib import asynccontextmanager

import httpx
import pytest
from device_io_hub.transport.livekit._web_server import _build_app as hub_app
from device_io_hub.transport.livekit.config import LiveKitConnectorConfig
from fastapi import FastAPI
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect
from xr_ai_livekit_http import _proxy as _lk_proxy
from xr_ai_livekit_http import mount_rtc_proxy


@pytest.fixture(params=["ws://127.0.0.1:9750", "wss://lk.internal:7443/livekit"], ids=["local", "remote"])
def upstream_url(request) -> str:
    return request.param


@pytest.fixture
def upstream_requests() -> list[httpx.Request]:
    return []


@pytest.fixture
def client(upstream_url, upstream_requests: list[httpx.Request]) -> Iterator[TestClient]:
    def upstream(request: httpx.Request) -> httpx.Response:
        upstream_requests.append(request)
        return httpx.Response(200, text="ok")

    app = FastAPI()
    http_client = httpx.AsyncClient(transport=httpx.MockTransport(upstream))
    mount_rtc_proxy(
        app, client=http_client, lk_internal_http=upstream_url.replace("ws", "http", 1), lk_internal_ws=upstream_url,
    )
    try:
        with TestClient(app) as test_client:
            yield test_client
    finally:
        asyncio.run(http_client.aclose())


@pytest.fixture
def ws_targets(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, dict[str, str]]]:
    targets = []

    class _ClosedUpstream:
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
    async def fake_connect(target: str, *, additional_headers, **_kwargs):
        targets.append((target, additional_headers))
        yield _ClosedUpstream()

    monkeypatch.setattr(_lk_proxy.websockets, "connect", fake_connect)
    return targets


CLIENT_HEADERS = {"Cookie": "session=hub-only", "Authorization": "Bearer sdk-token"}


@pytest.mark.parametrize("route", ["/rtc/validate", "/rtc/v1/validate"])
def test_validate_forwards_known_segments_with_query(
    client: TestClient, upstream_url, upstream_requests: list[httpx.Request], route: str,
) -> None:
    response = client.get(route, params={"access_token": "t"}, headers=CLIENT_HEADERS)

    assert response.status_code == 200
    upstream, = upstream_requests
    base = upstream_url.replace("ws", "http", 1)
    assert str(upstream.url) == f"{base}{route}?access_token=t"
    assert upstream.headers["authorization"] == CLIENT_HEADERS["Authorization"]
    assert "cookie" not in upstream.headers


UNKNOWN_SEGMENTS = ["v9", "v1/../admin", "v1%2F..%2Fadmin"]


@pytest.mark.parametrize("segment", UNKNOWN_SEGMENTS)
def test_validate_rejects_unknown_segment(
    client: TestClient, upstream_requests: list[httpx.Request], segment: str,
) -> None:
    response = client.get(f"/rtc/{segment}/validate")

    assert response.status_code == 404
    assert upstream_requests == []


@pytest.mark.parametrize("route", ["/rtc", "/rtc/v1"])
def test_websocket_forwards_known_segments_with_query(
    client: TestClient, upstream_url, ws_targets, route: str,
) -> None:
    with client.websocket_connect(f"{route}?access_token=t", headers=CLIENT_HEADERS):
        pass

    (target, headers), = ws_targets
    base = upstream_url
    assert target == f"{base}{route}?access_token=t"
    assert headers["authorization"] == CLIENT_HEADERS["Authorization"]
    assert "cookie" not in headers


@pytest.mark.parametrize("segment", UNKNOWN_SEGMENTS)
def test_websocket_refuses_unknown_segment(client: TestClient, ws_targets, segment: str) -> None:
    with pytest.raises(WebSocketDisconnect):
        with client.websocket_connect(f"/rtc/{segment}"):
            pass

    assert ws_targets == []


def test_hub_serves_web_page_and_ca_without_livekit_routes(tmp_path) -> None:
    (tmp_path / "index.html").write_text("XR AI")
    cfg = LiveKitConnectorConfig(
        web_client_dir=str(tmp_path),
        web_client_livekit_url="wss://livekit.example.com/demo",
        web_client_token_url="https://issuer.example.com/client/token",
    )
    with TestClient(hub_app(cfg, b"public-root")) as client:
        assert client.get("/").text == "XR AI"
        assert client.get("/cert").content == b"public-root"
        assert client.get("/connection-config.json").json() == {
            "liveKitURL": cfg.web_client_livekit_url, "tokenURL": cfg.web_client_token_url, "developmentCA": True,
        }
        for path in ("/token", "/rtc", "/rtc/validate", "/rtc/v1/validate"):
            assert client.get(path).status_code == 404
        for path in ("/rtc", "/rtc/v1"):
            with client.websocket_connect(path) as websocket:
                with pytest.raises(WebSocketDisconnect) as rejected:
                    websocket.receive_text()
            assert rejected.value.code == 1008
            assert "LiveKit URL" in rejected.value.reason
