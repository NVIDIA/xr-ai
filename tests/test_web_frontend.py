# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Independent web frontend routing and browser configuration."""

import asyncio
import errno
import socket
import ssl
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from unittest.mock import AsyncMock, Mock

import httpx
import pytest
import uvicorn
import websockets
from fastapi import WebSocket
from fastapi.testclient import TestClient
from loguru import logger
from starlette.websockets import WebSocketDisconnect
from web_frontend import __main__ as _frontend_cli
from web_frontend.__main__ import (
    _check_bind,
    _FrontendServer,
    _load_tls,
    _serve,
)
from web_frontend._app import build_app
from web_frontend.config import FrontendConfig, Route, load_config
from xr_ai_web_proxy import _relay


async def test_frontend_serves_browser_files_and_only_uses_configured_http_upstreams(tmp_path):
    (tmp_path / "index.html").write_text("Sample client")
    (tmp_path / "connection-config.json").write_text('{"stale": true}')
    calls = []

    def reply(request):
        calls.append(request)
        if request.method == "HEAD":
            return httpx.Response(200, headers={"Content-Length": "42"})
        return httpx.Response(
            201, content=request.content,
            headers={
                "Content-Type": "application/json", "Set-Cookie": "upstream=private", "Server": "internal",
                "Access-Control-Allow-Origin": "*",
            },
        )

    config = FrontendConfig(
        web_client_dir=tmp_path,
        development_tls=True,
        client_defaults={"liveKitURL": "wss://signaling.example/room", "transport": {"url": "wss://other.example"}},
        routes=(
            Route("/issue", "https://token.example/api/token", methods=("POST",)),
            Route("/read", "https://token.example/api/read"),
        ),
    )
    app = build_app(config, tls=ssl.create_default_context(), public_ca=b"public CA")
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=httpx.MockTransport(reply)) as upstream,
        httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="https://frontend.example") as client,
    ):
        app.state.upstream = upstream
        assert (await client.get("/")).text == "Sample client"
        assert (await client.get("/cert")).content == b"public CA"
        defaults = await client.get("/connection-config.json")
        assert defaults.headers["cache-control"] == "no-store"
        assert defaults.json() == {**config.client_defaults, "developmentCA": True}
        for path in ("/missing", "/not-a-route"):
            assert (await client.get(path)).status_code == 404
        assert (await client.get("/issue")).status_code == 404
        headers = {
            "Authorization": "Bearer example", "Cookie": "client=private", "Range": "bytes=0-20",
            "Origin": "https://frontend.example", "X-Forwarded-For": "192.0.2.9",
        }
        for _ in range(2):
            response = await client.post("/issue?room=example%20room", json={"participant": "guest"}, headers=headers)
            assert response.status_code == 201
            assert response.json() == {"participant": "guest"}
            assert not {"set-cookie", "server", "access-control-allow-origin"} & response.headers.keys()
        assert (await client.request("GET", "/read", content=b"ignored")).status_code == 201
        assert (await client.head("/read")).headers["content-length"] == "42"
        assert (await client.get("/read", headers=[(b"authorization", b"Bearer " + bytes([0xE9]))])).status_code == 400
        assert (await client.post("/issue", content=b"x" * (64 * 1024 + 1))).status_code == 413
        for value, status in (("70000", 413), ("abc", 400), ("-1", 400)):
            assert (await client.post("/issue", content=b"x", headers={"Content-Length": value})).status_code == status

        async def streamed_body():
            for _ in range(3):
                yield b"x" * (32 * 1024)

        assert (await client.post("/issue", content=streamed_body())).status_code == 413
        assert (await client.post("/issue", content=b"x" * (64 * 1024))).status_code == 201
    posts = calls[:2]
    assert len(calls) == 5
    assert len(calls[-1].content) == 64 * 1024
    assert [(request.method, request.content) for request in calls[2:4]] == [("GET", b""), ("HEAD", b"")]
    for request in posts:
        assert str(request.url) == "https://token.example/api/token?room=example%20room"
        assert request.headers["authorization"] == "Bearer example"
        assert request.headers["range"] == "bytes=0-20"
        assert not {"cookie", "origin", "x-forwarded-for"} & request.headers.keys()
        assert request.headers["host"] == "token.example"


async def test_frontend_uses_shared_participant_token_endpoint(tmp_path):
    from livekit_server._https import _build_app as build_issuer_app
    from livekit_server.config import LiveKitServerConfig

    server = LiveKitServerConfig("test-key", "test-secret-at-least-32-bytes-long")
    issuer_url = "https://127.0.0.1:7883/token"
    config = FrontendConfig(web_client_dir=tmp_path, routes=(Route("/token", issuer_url),))
    app = build_app(config, tls=ssl.create_default_context(), public_ca=None)
    async with httpx.AsyncClient() as signaling:
        issuer = build_issuer_app(server, signaling)
        transport = httpx.ASGITransport(app=issuer)
        async with (
            app.router.lifespan_context(app),
            httpx.AsyncClient(transport=transport) as upstream,
            httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="https://frontend.example") as client,
        ):
            app.state.upstream = upstream
            forwarded = await client.get("/token", params={"identity": "guest"})

    assert forwarded.status_code == 200
    assert forwarded.json().keys() == {"token", "room"}


@pytest.mark.parametrize(("upstream_close", "forwarded_close"), [
    (None, 1000), (1005, 1000), (1006, 1011), (4001, 4001),
])
def test_frontend_relays_an_independent_websocket_with_route_options(
    monkeypatch, tmp_path, upstream_close, forwarded_close,
):
    attempts = []

    class Upstream:
        subprotocol = "custom"
        close_code = upstream_close
        close_reason = "reconnect" if upstream_close == 4001 else ""

        async def send(self, _data):
            await asyncio.sleep(0)

        async def __aiter__(self):
            yield b"example"

    @asynccontextmanager
    async def connect(url, **kwargs):
        attempts.append((url, kwargs))
        yield Upstream()

    monkeypatch.setattr(_relay.websockets, "connect", connect)
    config = FrontendConfig(
        web_client_dir=tmp_path,
        routes=(
            Route("/transport", "wss://internal.example/stream", same_origin=True, keepalive=False),
            Route("/plain", "ws://internal.example/plain"),
        ),
    )
    tls = ssl.create_default_context()
    app = build_app(config, tls=tls, public_ca=None)
    with TestClient(app, base_url="https://frontend.example") as client:
        for origin in (None, "https://other.example", "http://frontend.example", "https://frontend.example:8443"):
            with pytest.raises(WebSocketDisconnect) as denied:
                headers = {"Origin": origin} if origin else {}
                with client.websocket_connect("wss://frontend.example/transport", headers=headers):
                    pass
            assert denied.value.code == 1008
        with pytest.raises(WebSocketDisconnect) as denied:
            with client.websocket_connect("/unknown"):
                pass
        assert denied.value.code == 1008
        assert attempts == []
        with client.websocket_connect(
            "wss://frontend.example/transport?room=demo", subprotocols=["custom"],
            headers={
                "Origin": "https://frontend.example", "Authorization": "Bearer example",
                "Cookie": "local=x",
            },
        ) as connection:
            assert connection.accepted_subprotocol == "custom"
            assert connection.receive_bytes() == b"example"
            with pytest.raises(WebSocketDisconnect) as closed:
                connection.receive_text()
            assert closed.value.code == forwarded_close
        with client.websocket_connect("/plain", subprotocols=["custom"]):
            pass
    (url, options), (plain_url, plain_options) = attempts
    assert plain_url == "ws://internal.example/plain"
    assert "ssl" not in plain_options
    assert plain_options["ping_interval"] == 20
    assert plain_options["ping_timeout"] == 20
    assert url == "wss://internal.example/stream?room=demo"
    assert options["ssl"] is tls
    assert options["ping_interval"] is None
    assert options["subprotocols"] == ["custom"]
    assert options["proxy"] is None
    assert options["additional_headers"]["authorization"] == "Bearer example"
    assert "cookie" not in options["additional_headers"]


def test_frontend_entry_point_loads_service_defaults(monkeypatch):
    serve = Mock()
    monkeypatch.setattr(_frontend_cli, "_serve", serve)
    monkeypatch.setattr(_frontend_cli, "setup_logging", Mock())
    monkeypatch.setattr(sys, "argv", ["web_frontend"])

    _frontend_cli.run()

    root = Path(__file__).resolve().parents[1]
    serve.assert_called_once_with(load_config(root / "services/web-frontend/web_frontend.yaml"), None)


def test_frontend_loads_stock_and_sample_owned_configuration():
    root = Path(__file__).resolve().parents[1]
    stock = load_config(root / "services/web-frontend/web_frontend.yaml")
    render = load_config(root / "agent-samples/xr-render-demo/yaml/web_frontend.yaml")
    assert stock.web_client_dir == root / "client-samples/web"
    assert render.web_client_dir == root / "client-samples/web-xr"
    assert render.client_defaults["cloudXRPort"] == render.port == stock.port == 8080
    assert render.client_defaults["cloudXRSameOrigin"] is True
    assert render.routes[:-1] == stock.routes
    assert render.routes[-1].same_origin and not render.routes[-1].keepalive
    from urllib.parse import urlsplit

    native = load_config(root / "agent-samples/xr-render-demo/yaml/native_frontend.yaml")
    assert native.web_client_dir is None
    assert native.routes == stock.routes
    for config in (stock, render, native):
        assert config.host == "0.0.0.0"
        assert all(urlsplit(config.client_defaults[key]).port == config.port for key in ("liveKitURL", "tokenURL"))
        assert all(urlsplit(route.upstream).hostname == "127.0.0.1" for route in config.routes)


@pytest.mark.parametrize("entry", [
    {"path": "/cert", "upstream": "https://example.test"},
    {"path": "/{tail:path}", "upstream": "https://example.test"},
    {"path": "/custom", "upstream": "https://example.test", "unknown": True},
    {"path": "/custom", "upstream": "https://example.test", "methods": "GET"},
    {"path": "/custom", "upstream": "ws://example.test", "methods": ["GET"]},
    {"path": "/custom", "upstream": "https://example.test", "methods": ["TRACE"]},
    {"path": "/a/../b", "upstream": "https://example.test"},
    {"path": "/a%2Fb", "upstream": "https://example.test"},
    {"path": "/custom", "upstream": "https://example.test", "same_origin": True},
    {"path": "/custom", "upstream": "https://user:example@example.test"},
    {"path": "/custom", "upstream": "https://example.test?value=example"},
])
def test_frontend_rejects_invalid_routes(tmp_path, entry):
    import yaml

    path = tmp_path / "web.yaml"
    path.write_text(yaml.safe_dump({"routes": [entry]}))
    message = "methods must be a list" if entry.get("methods") == "GET" else None
    with pytest.raises(ValueError, match=message):
        load_config(path)


def test_frontend_respects_launcher_reserved_ports():
    with pytest.raises(ValueError, match="7880 is reserved for LiveKit signaling"):
        _check_bind(FrontendConfig(port=7880), {7880: "LiveKit signaling"})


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

    monkeypatch.setattr(_relay.websockets, "connect", connect)
    client = WebSocket(
        {"type": "websocket", "headers": [], "subprotocols": [], "path": "/sign_in"}, receive, send,
    )
    warnings = []
    sink = logger.add(warnings.append, level="WARNING", format="{message}")
    try:
        await _relay.relay_websocket(client, "ws://127.0.0.1:49100/sign_in")
    finally:
        logger.remove(sink)
    assert warnings == []
    if outcome == "normal-client-close":
        close.assert_awaited_once_with(1001, "leaving")
    else:
        close.assert_not_awaited()
    if outcome == "cloudxr-reconnect":
        assert events[-1] == {"type": "websocket.close", "code": 4001, "reason": "reconnect"}


@pytest.mark.parametrize(("overrides", "pattern"), [
    ({"unknown": True}, "unknown frontend settings"),
    ({"port": True}, "port must be an integer"),
    ({"development_tls": "yes"}, "development_tls must be a boolean"),
    ({"cert_file": "leaf.pem"}, "set both cert_file and key_file"),
    ({"extra_sans": ["example.test", True]}, "extra_sans must be a list"),
    ({"extra_sans": "example.test"}, "extra_sans must be a list"),
    ({"client_defaults": {"liveKitURL": ""}}, "liveKitURL must be a non-empty URL"),
    ({"client_defaults": {"liveKitURL": "wss://{host}:8443"}}, "frontend port 8080"),
    ({"development_tls": True, "client_defaults": {"tokenURL": "http://{host}:8080/token"}}, "must use https"),
    ({"client_defaults": {"tokenURL": "https://{host}:8080/token"}}, "must use http"),
    ({"client_defaults": {"liveKitURL": "wss://{host}.example:8080"}}, "frontend port"),
    ({"client_defaults": {"cloudXRPort": "8080"}}, "cloudXRPort must be an integer"),
    ({"client_defaults": {"cloudXRSameOrigin": "yes"}}, "cloudXRSameOrigin must be a boolean"),
    ({"development_tls": True, "cert_file": "leaf.crt", "key_file": "leaf.key"}, "turn off development_tls"),
    ({"web_client_dir": "missing"}, "web_client_dir does not exist"),
    ({"client_defaults": []}, "must be a mapping"),
    ({"client_defaults": {"example": float("nan")}}, "must contain JSON values"),
    ({"routes": "example"}, "routes must be a list"),
    ({"client_defaults": {"cloudXRSameOrigin": True, "cloudXRPort": 8443}}, "must match the frontend port"),
])
def test_frontend_rejects_invalid_configuration(tmp_path, overrides, pattern):
    import yaml

    path = tmp_path / "web.yaml"
    path.write_text(yaml.safe_dump(overrides))
    with pytest.raises(ValueError, match=pattern):
        load_config(path)


def test_frontend_rejects_duplicate_routes():
    route = Route("/route", "http://upstream.example")
    with pytest.raises(ValueError, match="duplicate frontend route GET /route"):
        FrontendConfig(routes=(route, route))


def test_plaintext_defaults_use_port_80_when_the_url_omits_it():
    defaults = {"liveKitURL": "ws://{host}", "tokenURL": "http://{host}/token"}
    assert FrontendConfig(port=80, client_defaults=defaults).client_defaults == defaults
    with pytest.raises(ValueError, match="must use ws and the frontend port 443"):
        FrontendConfig(port=443, client_defaults=defaults)


def test_secure_defaults_use_port_443_when_the_url_omits_it():
    defaults = {"liveKitURL": "wss://{host}", "tokenURL": "https://{host}/token"}
    assert FrontendConfig(port=443, development_tls=True, client_defaults=defaults).client_defaults == defaults


def test_custom_certificate_requires_secure_same_origin_defaults(tmp_path):
    config = {"port": 443, "cert_file": tmp_path / "leaf.crt", "key_file": tmp_path / "leaf.key"}
    defaults = {"liveKitURL": "wss://{host}", "tokenURL": "https://{host}/token"}
    assert FrontendConfig(**config, client_defaults=defaults).client_defaults == defaults
    for key, url, scheme in (
        ("liveKitURL", "ws://{host}:443", "wss"),
        ("tokenURL", "http://{host}:443/token", "https"),
    ):
        with pytest.raises(ValueError, match=f"must use {scheme} and the frontend port 443"):
            FrontendConfig(**config, client_defaults={**defaults, key: url})


def test_preflight_rejects_bad_ca_file(tmp_path):
    missing_ca = tmp_path / "missing-ca.crt"
    with pytest.raises(OSError):
        _load_tls(FrontendConfig(upstream_ca_file=missing_ca))


@pytest.mark.parametrize(("host", "family"), [
    ("127.0.0.1", socket.AF_INET),
    pytest.param("::", socket.AF_INET6, marks=pytest.mark.skipif(not socket.has_ipv6, reason="IPv6 unavailable")),
])
def test_frontend_error_for_an_occupied_listener_includes_the_port_hint(host, family):
    with socket.socket(family, socket.SOCK_STREAM) as holder:
        holder.bind((host, 0))
        holder.listen()
        port = holder.getsockname()[1]
        with pytest.raises(ValueError, match=f"fuser -v {port}/tcp") as caught:
            _check_bind(FrontendConfig(host=host, port=port), {})
        address = f"[{host}]" if family == socket.AF_INET6 else host
        assert f"{address}:{port}" in str(caught.value)


@pytest.mark.parametrize(("host", "started", "url"), [
    ("::", True, "http://localhost:8080"),
    ("::1", True, "http://[::1]:8080"),
    ("127.0.0.1", False, None),
])
async def test_ready_file_is_written_only_after_server_start(monkeypatch, tmp_path, host, started, url):
    ready = tmp_path / "ready"

    async def startup(server, sockets):
        assert not ready.exists()
        server.started = started

    monkeypatch.setattr(uvicorn.Server, "startup", startup)
    server = _FrontendServer(uvicorn.Config(None, host=host, port=8080), ready)
    logs = []
    sink = logger.add(logs.append, format="{message}")
    try:
        await server.startup()
    finally:
        logger.remove(sink)
    assert ready.is_file() is started
    if started:
        assert any(f"Web client: {url}" in log for log in logs)
    else:
        assert not logs


@pytest.mark.skipif(not socket.has_ipv6, reason="IPv6 unavailable")
def test_wildcard_ipv6_frontend_binds_a_dual_stack_socket(monkeypatch):
    with socket.socket(socket.AF_INET6) as probe:
        if probe.getsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY):
            pytest.skip("system IPv6 sockets default to IPv6-only")
        probe.bind(("::1", 0))
        port = probe.getsockname()[1]

    def verify_socket(_server, sockets):
        listener, = sockets
        listener.listen()
        with socket.create_connection(("127.0.0.1", port), timeout=1):
            pass

    monkeypatch.setattr(_FrontendServer, "run", verify_socket)
    _serve(FrontendConfig(host="::", port=port), None)


@pytest.mark.parametrize(("status", "expected_code", "accepted"), [
    (401, 1008, False), (503, 1013, True), (None, 1013, True),
])
async def test_relay_preserves_handshake_rejection_and_availability_without_logging_query(
    monkeypatch, status, expected_code, accepted,
):
    from websockets.datastructures import Headers
    from websockets.http11 import Response

    @asynccontextmanager
    async def connect(*args, **kwargs):
        error = OSError("failed") if status is None else websockets.InvalidStatus(Response(status, "Error", Headers()))
        raise error
        yield

    monkeypatch.setattr(_relay.websockets, "connect", connect)
    send = AsyncMock()
    client = WebSocket(
        {"type": "websocket", "headers": [], "subprotocols": []},
        AsyncMock(return_value={"type": "websocket.connect"}), send,
    )
    logs = []
    sink = logger.add(logs.append, level="DEBUG", format="{level} {message}")
    try:
        await _relay.relay_websocket(client, "ws://localhost:8124/realtime?auth=private-query")
    finally:
        logger.remove(sink)
    level = "DEBUG" if status == 401 else "WARNING"
    assert any(log.startswith(f"{level} WebSocket upstream ws://localhost:8124/realtime") for log in logs)
    assert all("private-query" not in log for log in logs)
    sent = [call.args[0] for call in send.await_args_list]
    assert any(event["type"] == "websocket.accept" for event in sent) is accepted
    assert sent[-1]["code"] == expected_code


async def test_frontend_returns_a_gateway_error_without_logging_the_query():
    config = FrontendConfig(routes=(Route("/status", "http://upstream.example/status"),))
    app = build_app(config, tls=ssl.create_default_context(), public_ca=None)
    logs = []

    def fail(request):
        raise httpx.ConnectError("unavailable", request=request)

    sink = logger.add(logs.append, level="WARNING", format="{message}")
    try:
        async with (
            app.router.lifespan_context(app),
            httpx.AsyncClient(transport=httpx.MockTransport(fail)) as upstream,
            httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://frontend.test") as client,
        ):
            app.state.upstream = upstream
            assert (await client.get("/status?private=sample-secret")).status_code == 502
            assert (await client.get("/cert")).status_code == 404
            assert "developmentCA" not in (await client.get("/connection-config.json")).json()
    finally:
        logger.remove(sink)
    assert any("upstream.example/status" in line for line in logs)
    assert all("sample-secret" not in line for line in logs)


@pytest.mark.parametrize(("key", "value", "replacement"), [
    ("web_server_extra_sans", "[test.example]", "extra_sans"),
    ("web_server_tls", "false", "development_tls"),
    ("cert_file", "leaf.crt", "cert_file"),
    ("key_file", "leaf.key", "key_file"),
    ("web_server_host", "localhost", "host"),
    ("web_server_port", "8096", "port"),
    ("web_client_livekit_url", "wss://host.example", "client_defaults.liveKitURL"),
    ("web_client_token_url", "https://host.example/token", "client_defaults.tokenURL"),
    ("web_client_cloudxr_port", "8096", "client_defaults.cloudXRPort"),
])
def test_hub_web_settings_preflight_points_to_frontend_yaml(tmp_path, key, value, replacement):
    from xr_ai_dev_tls.__main__ import hub_web_port

    config = tmp_path / "hub.yaml"
    frontend = tmp_path / "frontend.yaml"
    config.write_text(f"enable_web_server: false\n{key}: {value}\n")
    with pytest.raises(ValueError) as caught:
        hub_web_port(config, frontend)
    message = str(caught.value)
    assert f"{frontend}: {key} as {replacement}" in message
    assert "Paths resolve relative to the frontend YAML" in message


def test_hub_web_settings_remove_the_hub_asset_path(tmp_path):
    from xr_ai_dev_tls.__main__ import hub_web_port

    hub = tmp_path / "hub.yaml"
    hub.write_text("enable_web_server: false\nweb_client_dir: ./web\n")
    frontend = tmp_path / "native_frontend.yaml"
    with pytest.raises(ValueError) as caught:
        hub_web_port(hub, frontend)
    assert f"Remove web_client_dir from the hub YAML and set it in {frontend}." in str(caught.value)
    assert "Move these settings" not in str(caught.value)


def test_hub_web_settings_name_services_toml_without_a_frontend_yaml(tmp_path):
    from xr_ai_dev_tls.__main__ import hub_web_port

    hub = tmp_path / "hub.yaml"
    hub.write_text("enable_web_server: false\nweb_client_dir: ./web\n")
    with pytest.raises(ValueError) as caught:
        hub_web_port(hub, None)
    assert str(caught.value).endswith(
        "set it in a frontend YAML selected by web-frontend.config in the sample's services.toml."
    )


@pytest.mark.parametrize(("hub_yaml", "expected"), [
    ("enable_web_server: false\n", ""),
    ("enable_web_server: true\n", "8080"),
    ("enable_web_server: true\nweb_server_port: 8096\n", "8096"),
])
def test_hub_web_settings_cli_reports_the_enabled_web_port(tmp_path, monkeypatch, capsys, hub_yaml, expected):
    import sys

    from xr_ai_dev_tls.__main__ import run

    config = tmp_path / "hub.yaml"
    config.write_text(hub_yaml)
    monkeypatch.setattr(sys, "argv", [
        "check_hub_web_settings", "--config", str(config), "--frontend-config", str(tmp_path / "frontend.yaml"),
    ])
    run()
    assert capsys.readouterr().out.strip() == expected


def test_hub_web_settings_preflight_rejects_a_string_port(tmp_path):
    from xr_ai_dev_tls.__main__ import hub_web_port

    config = tmp_path / "hub.yaml"
    config.write_text('enable_web_server: true\nweb_server_port: "8096"\n')
    with pytest.raises(ValueError, match="web_server_port must be an integer"):
        hub_web_port(config, tmp_path / "frontend.yaml")


def test_frontend_rejects_malformed_websocket_queries_before_contacting_upstream(monkeypatch):
    app = build_app(
        FrontendConfig(routes=(Route("/stream", "ws://upstream.example"),)),
        tls=ssl.create_default_context(), public_ca=None,
    )
    monkeypatch.setattr(_relay.websockets, "connect", lambda *_args, **_kwargs: pytest.fail("contacted upstream"))

    async def malformed_query(scope, receive, send):
        if scope["type"] == "websocket":
            scope = {**scope, "query_string": bytes([0xFF])}
        await app(scope, receive, send)

    with TestClient(malformed_query) as client, pytest.raises(WebSocketDisconnect) as rejected:
        with client.websocket_connect("/stream"):
            pytest.fail("accepted malformed query")
    assert rejected.value.code == 1008


async def test_frontend_rejects_malformed_http_queries_before_forwarding():
    app = build_app(
        FrontendConfig(routes=(Route("/status", "http://upstream.example/status"),)),
        tls=ssl.create_default_context(), public_ca=None,
    )

    async def malformed_query(scope, receive, send):
        await app({**scope, "query_string": bytes([0xFF])}, receive, send)

    transport = httpx.ASGITransport(app=malformed_query)
    async with httpx.AsyncClient(transport=transport, base_url="http://frontend.test") as client:
        assert (await client.get("/status")).status_code == 400


@pytest.mark.parametrize(("error", "message"), [
    (socket.gaierror("lookup failed"), "does not resolve"),
    (OSError(errno.EADDRNOTAVAIL, "missing address"), "is not an address on this host"),
    (OSError(errno.EACCES, "permission denied"), "could not bind frontend on missing.example:8080"),
])
def test_frontend_reports_invalid_bind_addresses(monkeypatch, error, message):
    from unittest.mock import MagicMock

    listener = MagicMock()
    listener.__enter__.return_value.bind.side_effect = error
    monkeypatch.setattr(socket, "socket", lambda *_args: listener)
    with pytest.raises(ValueError, match=message) as caught:
        _check_bind(FrontendConfig(host="missing.example"), {})
    assert "fuser" not in str(caught.value)


def test_frontend_preflight_exits_with_a_clear_error_for_reserved_port(tmp_path, monkeypatch, capsys):
    import sys

    from web_frontend.__main__ import run

    file = tmp_path / "frontend.yaml"
    file.write_text("port: 7883")
    monkeypatch.setattr(sys, "argv", [
        "web_frontend", "--config", str(file), "--check-config", "--reserved-port", "7883=LiveKit HTTPS",
    ])
    with pytest.raises(SystemExit) as exited:
        run()
    assert exited.value.code == 1
    assert "port 7883 is reserved for LiveKit HTTPS" in capsys.readouterr().err


def test_frontend_preflight_rejects_invalid_tls(monkeypatch, tmp_path, capsys):
    import sys

    from web_frontend.__main__ import run

    config = tmp_path / "web.yaml"
    config.write_text("upstream_ca_file: missing.pem")
    monkeypatch.setattr(sys, "argv", ["web_frontend", "--config", str(config), "--check-config"])
    with pytest.raises(SystemExit) as exited:
        run()
    assert exited.value.code == 1
    assert "No such file" in capsys.readouterr().err


def test_frontend_loads_both_development_and_custom_upstream_ca_files(monkeypatch, tmp_path):
    from unittest.mock import Mock

    from web_frontend import __main__ as frontend

    cert, key, root, custom = (tmp_path / file for file in ("leaf.pem", "key.pem", "root.pem", "custom.pem"))
    monkeypatch.setattr(frontend, "prepared_development_certificates", lambda: (cert, key, root))
    monkeypatch.setattr(frontend, "read_public_root_ca", lambda _path: b"public CA")
    monkeypatch.setattr(ssl, "SSLContext", Mock())
    context = Mock()
    monkeypatch.setattr(ssl, "create_default_context", lambda: context)
    _load_tls(FrontendConfig(development_tls=True, upstream_ca_file=custom))
    assert [call.kwargs["cafile"] for call in context.load_verify_locations.call_args_list] == [str(root), str(custom)]


def test_frontend_assets_are_confined_to_the_client_directory(tmp_path):
    assets = tmp_path / "assets"
    assets.mkdir()
    (tmp_path / "private.txt").write_text("private sibling")
    app = build_app(FrontendConfig(web_client_dir=assets), tls=ssl.create_default_context(), public_ca=None)
    with TestClient(app) as client:
        for path in ("/%2e%2e/private.txt", "/..%2Fprivate.txt"):
            assert client.get(path).status_code == 404
