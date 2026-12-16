# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Upstream path selection in the /rtc reverse proxy."""

from __future__ import annotations

import asyncio
from collections.abc import Iterator
from contextlib import asynccontextmanager

import httpx
import pytest
from device_io_hub.transport.livekit import _lk_proxy
from device_io_hub.transport.livekit._lk_proxy import mount_rtc_proxy
from device_io_hub.transport.livekit.config import LiveKitConnectorConfig
from fastapi import FastAPI
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect


@pytest.fixture(params=[True, False], ids=["managed", "external"])
def livekit_config(request) -> LiveKitConnectorConfig:
    return LiveKitConnectorConfig(
        api_key="key",
        api_secret="secret",
        lk_manage_server=request.param,
        lk_port_ws=9750,
        lk_internal_url="wss://lk.internal:7443/livekit/",
    )


@pytest.fixture
def upstream_requests() -> list[httpx.Request]:
    return []


@pytest.fixture
def client(livekit_config, upstream_requests: list[httpx.Request]) -> Iterator[TestClient]:
    def upstream(request: httpx.Request) -> httpx.Response:
        upstream_requests.append(request)
        return httpx.Response(200, text="ok")

    app = FastAPI()
    http_client = httpx.AsyncClient(transport=httpx.MockTransport(upstream))
    lk_internal_http, lk_internal_ws = livekit_config._proxy_urls
    mount_rtc_proxy(
        app, client=http_client, lk_internal_http=lk_internal_http, lk_internal_ws=lk_internal_ws,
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
        def __aiter__(self):
            return self

        async def __anext__(self):
            raise StopAsyncIteration

        async def close(self) -> None:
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
    client: TestClient, livekit_config, upstream_requests: list[httpx.Request], route: str,
) -> None:
    response = client.get(route, params={"access_token": "t"}, headers=CLIENT_HEADERS)

    assert response.status_code == 200
    upstream, = upstream_requests
    base = "http://127.0.0.1:9750" if livekit_config.lk_manage_server else "https://lk.internal:7443/livekit"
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
    client: TestClient, livekit_config, ws_targets, route: str,
) -> None:
    with client.websocket_connect(f"{route}?access_token=t", headers=CLIENT_HEADERS):
        pass

    (target, headers), = ws_targets
    base = "ws://127.0.0.1:9750" if livekit_config.lk_manage_server else "wss://lk.internal:7443/livekit"
    assert target == f"{base}{route}?access_token=t"
    assert headers["authorization"] == CLIENT_HEADERS["Authorization"]
    assert "cookie" not in headers


@pytest.mark.parametrize("segment", UNKNOWN_SEGMENTS)
def test_websocket_refuses_unknown_segment(client: TestClient, ws_targets, segment: str) -> None:
    with pytest.raises(WebSocketDisconnect):
        with client.websocket_connect(f"/rtc/{segment}"):
            pass

    assert ws_targets == []
