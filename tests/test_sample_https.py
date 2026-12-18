# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import asyncio
import errno
import socket
import ssl
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, Mock

import httpx
import pytest
import websockets
from fastapi import WebSocket
from fastapi.testclient import TestClient
from livekit_server import _sample_https
from livekit_server._sample_https import _build_gateway, _public_address
from loguru import logger
from starlette.websockets import WebSocketDisconnect
from xr_ai_livekit_http import _proxy


def test_sample_https_routes_page_token_and_livekit_validation(monkeypatch):
    monkeypatch.setattr(_proxy.websockets, "connect", lambda *_a, **_kw: pytest.fail("opened CloudXR upstream"))
    requests = []

    def upstream(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if request.method == "HEAD":
            return httpx.Response(200, headers={"content-length": "1234"})
        return httpx.Response(200, text="upstream", headers={
            "cache-control": "no-store", "set-cookie": "private=example", "server": "private-backend",
        })

    private_headers = {
        "cookie": "private=example", "authorization": "Bearer example", "origin": "https://external.test",
        "x-forwarded-for": "192.0.2.1",
    }
    http = httpx.AsyncClient(transport=httpx.MockTransport(upstream))
    try:
        with TestClient(_build_gateway(http, 18080, cloudxr=False), base_url="https://sample.test") as client:
            assert client.get("/cert").text == "upstream"
            assert client.head("/App/app.js?v=3").headers["content-length"] == "1234"
            response = client.get("/connection-config.json", headers=private_headers)
            assert response.headers["cache-control"] == "no-store"
            assert not {"set-cookie", "server"} & response.headers.keys()
            assert client.get("/token/?identity=guest%2B1", headers=private_headers).status_code == 200
            assert client.post("/token", json={}).status_code == 405
            assert client.post("/App/app.js").status_code == 405
            assert client.get("/rtc/v1/validate?protocol=2").status_code == 200
            assert client.get("/a%2Fb").status_code == 200
            assert client.get("https://sample.test//evil.example/x").status_code == 200
            with pytest.raises(WebSocketDisconnect) as rejected:
                with client.websocket_connect("wss://sample.test/sign_in", headers={"origin": "https://sample.test"}):
                    pytest.fail("accepted CloudXR on a gateway with CloudXR disabled")
            assert rejected.value.code == 1000
    finally:
        asyncio.run(http.aclose())

    assert [(request.method, str(request.url)) for request in requests] == [
        ("GET", "https://127.0.0.1:18080/cert"), ("HEAD", "https://127.0.0.1:18080/App/app.js?v=3"),
        ("GET", "https://127.0.0.1:18080/connection-config.json"),
        ("GET", "https://127.0.0.1:7883/token?identity=guest%2B1"),
        ("GET", "http://127.0.0.1:7880/rtc/v1/validate?protocol=2"),
        ("GET", "https://127.0.0.1:18080/a%2Fb"),
        ("GET", "https://127.0.0.1:18080//evil.example/x"),
    ]
    for request in (requests[2], requests[3]):
        assert not private_headers.keys() & request.headers.keys()
        assert request.headers["host"] == "sample.test"
    assert "cookie" not in requests[4].headers


async def test_sample_https_rejects_an_invalid_raw_request_target():
    async with httpx.AsyncClient() as http:
        gateway = _build_gateway(http, 18080, cloudxr=False)

        async def invalid_target(scope, receive, send):
            await gateway(scope | {"raw_path": b"https://other.test/"}, receive, send)

        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=invalid_target), base_url="https://sample.test",
        ) as client:
            assert (await client.get("/")).status_code == 400


async def test_sample_https_returns_gateway_error_on_failed_http_upstream():
    logs = []

    def upstream(request):
        raise httpx.ConnectError("offline", request=request)

    sink = logger.add(logs.append, level="WARNING", format="{message}")
    try:
        async with httpx.AsyncClient(transport=httpx.MockTransport(upstream)) as http:
            gateway = httpx.ASGITransport(app=_build_gateway(http, 18080, cloudxr=False))
            async with httpx.AsyncClient(transport=gateway, base_url="https://sample.test") as client:
                assert (await client.get("/token?identity=private")).status_code == 502
                assert (await client.get("/rtc/v1/validate?access_token=private")).status_code == 502
    finally:
        logger.remove(sink)
    assert any("https://127.0.0.1:7883" in line for line in logs)
    assert any("http://127.0.0.1:7880" in line for line in logs)
    assert all("private" not in line for line in logs)


@pytest.mark.parametrize(("upstream_code", "close_code"), [(None, 1000), (1005, 1000), (1006, 1011), (4001, 4001)])
@pytest.mark.parametrize("selected_subprotocol", ["b", None])
def test_sample_https_relays_cloudxr_close_codes_and_subprotocol(
    monkeypatch, upstream_code, close_code, selected_subprotocol,
):
    connections = []

    class Reconnect:
        subprotocol = selected_subprotocol
        close_code = upstream_code
        close_reason = "reconnect" if upstream_code == 4001 else ""

        async def __aiter__(self):
            yield b"signal"

    @asynccontextmanager
    async def connect(target, **options):
        connections.append((target, options))
        yield Reconnect()

    monkeypatch.setattr(_proxy.websockets, "connect", connect)
    http = httpx.AsyncClient()
    try:
        with TestClient(_build_gateway(http, 18080, cloudxr=True), base_url="https://sample.test") as client:
            with client.websocket_connect(
                "wss://sample.test/sign_in?session=next", headers={"origin": "https://sample.test"},
                subprotocols=["a", "b"],
            ) as ws:
                assert ws.accepted_subprotocol == selected_subprotocol
                assert ws.receive_bytes() == b"signal"
                with pytest.raises(WebSocketDisconnect) as disconnected:
                    ws.receive_bytes()
                assert (disconnected.value.code, disconnected.value.reason) == (close_code, Reconnect.close_reason)
    finally:
        asyncio.run(http.aclose())

    ((target, options),) = connections
    assert target == "ws://127.0.0.1:49100/sign_in?session=next"
    assert options["proxy"] is None
    assert options["ping_interval"] is None
    assert options["ping_timeout"] is None
    assert options["subprotocols"] == ["a", "b"]


@pytest.mark.parametrize("origin", [None, "http://sample.test", "https://sample.test:8443", "https://other.test"])
def test_sample_https_rejects_cloudxr_from_another_origin(monkeypatch, origin):
    monkeypatch.setattr(_proxy.websockets, "connect", lambda *_a, **_kw: pytest.fail("opened upstream"))
    http = httpx.AsyncClient()
    headers = {} if origin is None else {"origin": origin}
    try:
        with TestClient(_build_gateway(http, 18080, cloudxr=True), base_url="https://sample.test") as client:
            with pytest.raises(WebSocketDisconnect) as rejected:
                with client.websocket_connect("wss://sample.test/sign_in", headers=headers):
                    pytest.fail("accepted an unrelated browser origin")
            assert rejected.value.code == 1008
    finally:
        asyncio.run(http.aclose())


def test_sample_https_reports_signaling_upstream_failure_without_logging_a_token(monkeypatch):
    logs = []
    sink = logger.add(logs.append, format="{message}")

    @asynccontextmanager
    async def connect(*_args, **_kwargs):
        raise ConnectionRefusedError("unavailable")
        yield

    monkeypatch.setattr(_proxy.websockets, "connect", connect)
    http = httpx.AsyncClient()
    try:
        with TestClient(_build_gateway(http, 18080, cloudxr=True)) as client:
            with client.websocket_connect("/rtc?access_token=private-room-token") as ws:
                with pytest.raises(WebSocketDisconnect) as failure:
                    ws.receive_text()
                assert failure.value.code == 1013
    finally:
        logger.remove(sink)
        asyncio.run(http.aclose())
    assert any("/rtc failed: ConnectionRefusedError" in line for line in logs)
    assert all("private-room-token" not in line for line in logs)


def test_sample_public_address_preserves_the_configured_host_and_port(tmp_path):
    path = tmp_path / "hub.yaml"
    path.write_text(
        'web_server_host: 127.0.0.1\nweb_server_port: 9090\nweb_client_livekit_url: "wss://{host}:9090"\n'
        'web_client_token_url: "https://issuer.example:9443/token"\nweb_client_cloudxr_port: 9090\n',
    )
    assert _public_address(path, cloudxr=True) == ("127.0.0.1", 9090)
    path.write_text(path.read_text().replace("cloudxr_port: 9090", "cloudxr_port: 48322"))
    assert _public_address(path, cloudxr=False) == ("127.0.0.1", 9090)
    with pytest.raises(ValueError, match="web_client_cloudxr_port.*9090"):
        _public_address(path, cloudxr=True)
    path.write_text(path.read_text().replace("wss://{host}:9090", "wss://{host}:8080"))
    with pytest.raises(ValueError, match="web_client_livekit_url.*9090"):
        _public_address(path, cloudxr=False)


@pytest.mark.parametrize(("yaml", "message"), [
    ("[]", "mapping"),
    ("web_server_host: false", "web_server_host"),
    ('web_server_port: "8080"', "web_server_port"),
    ("web_client_token_url: 'http://{host}:8080/token'", "HTTPS or WSS"),
    ("web_client_token_url: 'https://{host}:443/token'", "web_client_token_url"),
    ("web_client_token_url: 'https://{host}/token'", "web_client_token_url"),
])
def test_sample_public_address_rejects_invalid_configuration(tmp_path, yaml, message):
    path = tmp_path / "hub.yaml"
    path.write_text(yaml)
    with pytest.raises(ValueError, match=message):
        _public_address(path, cloudxr=False)
    path.write_text("web_server_port: 443\nweb_client_token_url: 'https://{host}/token'\n")
    assert _public_address(path, cloudxr=False) == ("0.0.0.0", 443)


@pytest.mark.parametrize(("port", "hub_port", "owns_cloudxr"), [
    (18080, 18080, False), (19191, 19191, False),
    (7880, 18080, False), (7881, 18080, False), (7883, 18080, False), (7884, 18080, False),
    (49100, 18080, True),
])
def test_sample_listener_rejects_reserved_public_ports(port, hub_port, owns_cloudxr):
    with pytest.raises(ValueError, match=f"hub.yaml: web_server_port {port} is reserved"):
        _sample_https._check_bind(Path("hub.yaml"), "127.0.0.1", port, hub_port, owns_cloudxr=owns_cloudxr)


@pytest.mark.parametrize(("port", "owns_cloudxr"), [(48322, True), (49100, False)])
def test_sample_listener_permits_unused_cloudxr_ports(monkeypatch, port, owns_cloudxr):
    sock = MagicMock()
    monkeypatch.setattr(socket, "socket", Mock(return_value=sock))
    _sample_https._check_bind(Path("hub.yaml"), "127.0.0.1", port, 18080, owns_cloudxr=owns_cloudxr)
    sock.__enter__.return_value.bind.assert_called_once_with(("127.0.0.1", port))


@pytest.mark.parametrize("host", ["127.0.0.1", "::"])
def test_sample_listener_reports_an_already_occupied_port(host):
    if host == "::":
        if not socket.has_ipv6:
            pytest.skip("IPv6 unavailable")
        with socket.socket(socket.AF_INET6, socket.SOCK_STREAM) as probe:
            if probe.getsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY):
                pytest.skip("system IPv6 wildcard is not dual-stack")
    with socket.create_server(("0.0.0.0", 0)) as held:
        port = held.getsockname()[1]
        with pytest.raises(ValueError, match=f"sudo fuser -v {port}/tcp") as error:
            _sample_https._check_bind(Path("hub.yaml"), host, port, 18080)
        display_host = "[::]" if host == "::" else host
        assert f"{display_host}:{port}" in str(error.value)


def test_sample_listener_reports_an_unresolvable_host_without_a_port_conflict_hint(monkeypatch):
    listener = MagicMock()
    listener.__enter__.return_value.bind.side_effect = socket.gaierror("bad hostname")
    monkeypatch.setattr(socket, "socket", Mock(return_value=listener))
    with pytest.raises(ValueError, match="web_server_host bad-host does not resolve") as error:
        _sample_https._check_bind(Path("hub.yaml"), "bad-host", 9090, 18080)
    assert "fuser" not in str(error.value)


@pytest.mark.parametrize(("error_code", "message"), [
    (errno.EADDRNOTAVAIL, "web_server_host 192.0.2.77 is not an address on this host"),
    (errno.EACCES, "permission denied"),
])
def test_sample_listener_omits_port_conflict_hint_for_other_bind_errors(monkeypatch, error_code, message):
    sock = MagicMock()
    sock.__enter__.return_value.bind.side_effect = OSError(error_code, "permission denied")
    monkeypatch.setattr(socket, "socket", Mock(return_value=sock))
    with pytest.raises(ValueError, match=message) as error:
        _sample_https._check_bind(Path("hub.yaml"), "192.0.2.77", 9090, 18080)
    assert "fuser" not in str(error.value)


def test_sample_listener_cli_checks_the_address_before_starting(tmp_path, monkeypatch):
    path = tmp_path / "hub.yaml"
    path.write_text("web_server_host: 127.0.0.1\nweb_server_port: 9090\n")
    monkeypatch.setenv("_XR_AI_SAMPLE_HUB_WEB_PORT", "18080")
    monkeypatch.setattr(sys, "argv", [
        "xr_ai_sample_https", "--config", str(path), "--check-config",
    ])
    check_bind = Mock()
    monkeypatch.setattr(_sample_https, "_check_bind", check_bind)
    _sample_https.run()
    check_bind.assert_called_once_with(path, "127.0.0.1", 9090, 18080, owns_cloudxr=False)


@pytest.mark.parametrize(("yaml", "message"), [
    ("[", "while parsing"),
    ("web_server_port: 18080", "reserved for the hub backend"),
    ("web_server_port: 49100", "reserved for CloudXR Runtime signaling"),
    ("web_client_cloudxr_port: 48322", "web_client_cloudxr_port must match"),
])
def test_sample_listener_cli_reports_preflight_failures(tmp_path, monkeypatch, capsys, yaml, message):
    path = tmp_path / "hub.yaml"
    path.write_text(yaml)
    monkeypatch.setenv("_XR_AI_SAMPLE_HUB_WEB_PORT", "18080")
    gateway_active = "49100" not in yaml
    monkeypatch.setenv("_XR_AI_SAMPLE_CLOUDXR_GATEWAY", "1" if gateway_active else "0")
    monkeypatch.setenv("_XR_AI_SAMPLE_OWNS_CLOUDXR_RUNTIME", "1")
    monkeypatch.setattr(sys, "argv", ["xr_ai_sample_https", "--config", str(path), "--check-config"])
    with pytest.raises(SystemExit) as failure:
        _sample_https.run()
    assert failure.value.code == 1
    assert message in capsys.readouterr().err


@pytest.mark.parametrize(("certificates", "message"), [
    (None, "requires prepared development certificates"),
    (("/leaf", "/key", "/root"), "through the sample launcher"),
])
async def test_sample_listener_requires_the_launcher_environment(tmp_path, monkeypatch, certificates, message):
    monkeypatch.setattr(_sample_https, "prepared_development_certificates", lambda: certificates)
    monkeypatch.delenv("_XR_AI_SAMPLE_HUB_WEB_PORT", raising=False)
    with pytest.raises(ValueError, match=message):
        await _sample_https._serve(tmp_path / "hub.yaml", tmp_path / "ready")


@pytest.mark.parametrize(("host", "client_host"), [
    ("0.0.0.0", "localhost"), ("::", "localhost"), ("127.0.0.1", "127.0.0.1"),
])
async def test_sample_listener_binds_configured_address_before_reporting_ready(
    tmp_path, monkeypatch, host, client_host,
):
    path = tmp_path / "hub.yaml"
    path.write_text(f'web_server_host: "{host}"\nweb_server_port: 9090\n')
    ready = tmp_path / "ready"
    monkeypatch.setenv("_XR_AI_SAMPLE_HUB_WEB_PORT", "18080")
    monkeypatch.setattr(_sample_https, "prepared_development_certificates", lambda: ("/leaf", "/key", "/root"))
    context = ssl.create_default_context()
    monkeypatch.setattr(ssl, "create_default_context", lambda **_: context)
    monkeypatch.setattr(asyncio.get_running_loop(), "add_signal_handler", lambda *_: None)
    checked = []
    logs = []

    async def start():
        assert not ready.exists()

    async def wait():
        assert ready.exists()

    real_endpoint = _sample_https._Endpoint

    def endpoint(name, label, cfg):
        address = real_endpoint(name, label, cfg)._address
        checked.append((cfg.host, cfg.port, cfg.ssl_certfile, cfg.ssl_keyfile, cfg.log_level, address))
        return SimpleNamespace(start=start, wait=wait, stop=AsyncMock())

    monkeypatch.setattr(_sample_https, "_Endpoint", endpoint)
    sink = logger.add(logs.append, format="{message}")
    try:
        await _sample_https._serve(path, ready)
    finally:
        logger.remove(sink)
    bind_address = f"[{host}]:9090" if ":" in host else f"{host}:9090"
    assert checked == [(host, 9090, "/leaf", "/key", "warning", bind_address)]
    assert any(f"https://{client_host}:9090" in line for line in logs)


@pytest.mark.parametrize(("status", "client_code"), [(401, 1008), (503, 1013)])
def test_sample_listener_distinguishes_rejected_and_unavailable_livekit(monkeypatch, status, client_code):
    from websockets.datastructures import Headers
    from websockets.http11 import Response

    @asynccontextmanager
    async def connect(*_args, **_kwargs):
        raise websockets.InvalidStatus(Response(status, "Upstream rejection", Headers()))
        yield

    monkeypatch.setattr(_proxy.websockets, "connect", connect)
    http = httpx.AsyncClient()
    records = []
    sink = logger.add(records.append, level="DEBUG", format="{message}")
    try:
        with TestClient(_build_gateway(http, 18080, cloudxr=False)) as client:
            path = "/rtc?access_token=expired"
            if status == 401:
                with pytest.raises(WebSocketDisconnect) as rejected:
                    with client.websocket_connect(path):
                        pytest.fail("accepted a rejected LiveKit handshake")
            else:
                with client.websocket_connect(path) as ws, pytest.raises(WebSocketDisconnect) as rejected:
                    ws.receive_text()
            assert rejected.value.code == client_code
    finally:
        logger.remove(sink)
        asyncio.run(http.aclose())
    expected = "/rtc rejected the handshake: HTTP 401" if status == 401 else "/rtc failed: HTTP 503"
    assert any(expected in line for line in records)
    assert all("expired" not in line for line in records)


@pytest.mark.parametrize("outcome", [
    "normal-client-close", "abrupt-client-drop", "cloudxr-reconnect", "drop-before-accept",
])
async def test_signaling_relay_handles_disconnects_and_in_flight_sends(monkeypatch, outcome):
    events = []
    close = AsyncMock()

    class Upstream:
        subprotocol = None
        close_code = 4001 if outcome == "cloudxr-reconnect" else None
        close_reason = "reconnect" if close_code else ""

        def __aiter__(self):
            return self

        async def __anext__(self):
            await asyncio.Future()

        async def send(self, _payload):
            raise websockets.ConnectionClosedOK(None, None)

    @asynccontextmanager
    async def connect(*_args, **_kwargs):
        upstream = Upstream()
        upstream.close = close
        yield upstream

    async def receive():
        if not events:
            return {"type": "websocket.connect"}
        if outcome == "cloudxr-reconnect":
            return {"type": "websocket.receive", "text": "candidate"}
        code = 1006 if outcome == "abrupt-client-drop" else 1001
        return {"type": "websocket.disconnect", "code": code, "reason": "leaving"}

    async def send(event):
        events.append(event)
        if event["type"] == "websocket.accept" and outcome == "drop-before-accept":
            raise OSError("dropped before accepting")
        if event["type"] == "websocket.close" and outcome == "abrupt-client-drop":
            raise OSError("dropped")

    monkeypatch.setattr(_proxy.websockets, "connect", connect)
    client = WebSocket(
        {"type": "websocket", "headers": [], "subprotocols": [], "path": "/sign_in"}, receive, send,
    )
    warnings = []
    sink = logger.add(warnings.append, level="WARNING", format="{message}")
    try:
        await _proxy.proxy_signaling_websocket(client, "ws://127.0.0.1:49100/sign_in")
    finally:
        logger.remove(sink)
    assert warnings == []
    if outcome == "normal-client-close":
        close.assert_awaited_once_with(1001, "leaving")
    else:
        close.assert_not_awaited()
    if outcome == "cloudxr-reconnect":
        assert events[-1] == {"type": "websocket.close", "code": 4001, "reason": "reconnect"}
