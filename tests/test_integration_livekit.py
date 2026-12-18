# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Integration tests for the LiveKit transport.

These tests boot a real ``livekit/livekit-server`` Docker container and
connect a real :class:`RoomClient` to it. They are tagged ``gpu`` so they
only run on a developer box where Docker is available — GitHub CI skips
the marker entirely.

The suite exercises :class:`LiveKitDocker` end-to-end, verifies that
``RoomClient.connect()`` reaches the ``CONN_CONNECTED`` state, and runs a
fresh LiveKit Python process through DeviceIOHub's generated TLS chain and WSS
proxy. That final path executes LiveKit's native Rust TLS verifier.
"""
from __future__ import annotations

import asyncio
import os
import shutil
import subprocess
import sys
import uuid
from dataclasses import replace
from pathlib import Path
from typing import AsyncIterator
from urllib.parse import urlsplit

import pytest
from livekit import rtc

from _helpers_subprocess import pick_free_port, pick_free_udp_port
from device_io_hub.ipc                       import ConnectorEndpoint
from livekit_server import _docker as _docker_mod
from xr_ai_dev_tls import _certificates as _tls_mod
from livekit_server._docker import LiveKitDocker, StartupError
from livekit_server._https import LiveKitHTTPS
from livekit_server.config import LiveKitServerConfig
from device_io_hub.transport.livekit._room_client import RoomClient
from device_io_hub.transport.livekit._web_server import WebServer
from device_io_hub.transport.livekit.config       import LiveKitConnectorConfig

pytestmark = [pytest.mark.asyncio, pytest.mark.gpu]


_LIVEKIT_IMAGE   = _docker_mod._LIVEKIT_IMAGE
_PORT_OPEN_WAIT  = 30.0   # matches _docker._READY_TIMEOUT
_PORT_CLOSE_WAIT = 10.0


# ── helpers ──────────────────────────────────────────────────────────────────


async def _wait_port_open(port: int, timeout: float) -> bool:
    loop = asyncio.get_event_loop()
    deadline = loop.time() + timeout
    while loop.time() < deadline:
        try:
            _, writer = await asyncio.open_connection("127.0.0.1", port)
            writer.close()
            await writer.wait_closed()
            return True
        except OSError:
            await asyncio.sleep(0.2)
    return False


async def _wait_port_closed(port: int, timeout: float) -> bool:
    loop = asyncio.get_event_loop()
    deadline = loop.time() + timeout
    while loop.time() < deadline:
        try:
            _, writer = await asyncio.open_connection("127.0.0.1", port)
            writer.close()
            await writer.wait_closed()
            await asyncio.sleep(0.2)
        except OSError:
            return True
    return False


def _container_running(name: str) -> bool:
    try:
        out = subprocess.check_output(
            ["docker", "ps", "--filter", f"name=^{name}$", "--format", "{{.Names}}"],
            stderr=subprocess.DEVNULL,
        )
    except (FileNotFoundError, subprocess.CalledProcessError):
        return False
    return name in out.decode().split()


def _build_cfg() -> tuple[LiveKitServerConfig, LiveKitConnectorConfig]:
    """Build a config bound to free ports and a unique room name."""
    lk_ws  = pick_free_port(7880)
    lk_tcp = pick_free_port(7881)
    lk_udp = pick_free_udp_port()
    server = LiveKitServerConfig(
        api_key="devkey",
        api_secret="devsecret-xr-livekit-prototype-2026",
        lk_port_ws=lk_ws,
        lk_port_tcp=lk_tcp,
        lk_port_udp=lk_udp,
    )
    connector = LiveKitConnectorConfig(
        api_key=server.api_key,
        api_secret=server.api_secret,
        lk_internal_url=f"ws://127.0.0.1:{lk_ws}",
        room_name=f"xr-test-{uuid.uuid4().hex[:8]}",
    )


    return server, connector


# ── module setup ─────────────────────────────────────────────────────────────


pytest.importorskip("livekit")

if shutil.which("docker") is None:
    pytest.skip("docker not on PATH — LiveKit integration skipped",
                allow_module_level=True)


def _docker_daemon_alive() -> bool:
    try:
        subprocess.check_call(
            ["docker", "info"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        return True
    except (FileNotFoundError, subprocess.CalledProcessError):
        return False


if not _docker_daemon_alive():
    pytest.skip("docker daemon not reachable — LiveKit integration skipped",
                allow_module_level=True)


# Pre-pull the LiveKit image once so the 30s ready-timeout in _docker.py
# is not eaten by an image pull on first invocation.
subprocess.run(
    ["docker", "pull", _LIVEKIT_IMAGE],
    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
)


# ── tests ────────────────────────────────────────────────────────────────────


async def test_livekit_docker_lifecycle(monkeypatch):
    """Start the container, assert the WS port opens, stop, assert it closes.

    Uses a unique container name so concurrent test runs don't collide on the
    module-level ``_CONTAINER_NAME`` default.
    """
    name = f"xr-ai-livekit-test-{uuid.uuid4().hex[:10]}"
    monkeypatch.setattr(_docker_mod, "_CONTAINER_NAME", name)
    cfg, _ = _build_cfg()
    docker = LiveKitDocker(cfg)

    await docker.start()
    try:
        assert await _wait_port_open(cfg.lk_port_ws, _PORT_OPEN_WAIT), (
            f"LiveKit WS port {cfg.lk_port_ws} never opened"
        )
        assert _container_running(name), f"container {name!r} not listed by docker ps"
    finally:
        await docker.stop()

    assert await _wait_port_closed(cfg.lk_port_ws, _PORT_CLOSE_WAIT), (
        f"LiveKit WS port {cfg.lk_port_ws} still open after stop"
    )
    assert not _container_running(name), (
        f"container {name!r} still listed by docker ps after stop"
    )

async def test_startup_collision_leaves_running_livekit_untouched(monkeypatch):
    name = f"xr-ai-livekit-test-{uuid.uuid4().hex[:10]}"
    monkeypatch.setattr(_docker_mod, "_CONTAINER_NAME", name)
    server, _ = _build_cfg()
    running = LiveKitDocker(server)
    await running.start()
    try:
        for config, error in ((server, "signaling port.*in use"), (_build_cfg()[0], "failed to start")):
            competing = LiveKitDocker(config)
            try:
                with pytest.raises(StartupError, match=error):
                    await competing.start()
            finally:
                await competing.stop()
            assert _container_running(name)
            assert await _wait_port_open(server.lk_port_ws, _PORT_OPEN_WAIT)
    finally:
        await running.stop()



# ── room-client test (shares a docker container via fixture) ─────────────────


@pytest.fixture(scope="module")
async def live_docker() -> AsyncIterator[LiveKitConnectorConfig]:
    """Module-scoped LiveKit container shared across room-client tests.

    monkeypatch is function-scoped, so swap the module constant directly.
    """
    name = f"xr-ai-livekit-test-{uuid.uuid4().hex[:10]}"
    server, cfg = _build_cfg()
    orig = _docker_mod._CONTAINER_NAME
    _docker_mod._CONTAINER_NAME = name
    docker = LiveKitDocker(server)
    await docker.start()
    try:
        yield cfg
    finally:
        await docker.stop()
        _docker_mod._CONTAINER_NAME = orig


async def test_room_client_connect(
    live_docker: LiveKitConnectorConfig,
    make_connector,
):
    cfg = replace(live_docker, identity=f"test-{uuid.uuid4().hex[:6]}")
    ep: ConnectorEndpoint = make_connector()
    client = RoomClient(cfg, ep)

    await client.connect()
    try:
        assert client._room.connection_state == rtc.ConnectionState.CONN_CONNECTED, (
            f"room not connected: state={client._room.connection_state}"
        )
    finally:
        await client.disconnect()

    assert client._room.connection_state != rtc.ConnectionState.CONN_CONNECTED, (
        "room still reports CONN_CONNECTED after disconnect()"
    )


@pytest.mark.parametrize("standalone", [False, True], ids=["hub-proxy", "standalone"])
async def test_livekit_rust_tls_accepts_generated_leaf(
    live_docker: LiveKitConnectorConfig,
    standalone: bool,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
):
    """Regress CaUsedAsEndEntity in LiveKit Python's Rust TLS verifier."""
    monkeypatch.setattr(_tls_mod, "_CERT_DIR", tmp_path)
    monkeypatch.setattr(_tls_mod, "_ROOT_CERT_FILE", tmp_path / "root-ca.crt")
    monkeypatch.setattr(_tls_mod, "_ROOT_KEY_FILE", tmp_path / "root-ca.key")
    monkeypatch.setattr(_tls_mod, "_CERT_FILE", tmp_path / "web-server.crt")
    monkeypatch.setattr(_tls_mod, "_KEY_FILE", tmp_path / "web-server.key")
    monkeypatch.setattr(_tls_mod, "_local_ipv4_addrs", lambda: {"127.0.0.1"})
    port = pick_free_port(8080)
    if standalone:
        cert, key, _ = _tls_mod.ensure_development_certificates()
        web_server = LiveKitHTTPS(LiveKitServerConfig(
            api_key=live_docker.api_key,
            api_secret=live_docker.api_secret,
            lk_port_ws=urlsplit(live_docker.lk_internal_url).port,
            https_host="127.0.0.1",
            https_port=port,
            cert_file=cert,
            key_file=key,
            room_name=live_docker.room_name,
        ))
    else:
        web_server = WebServer(replace(
            live_docker,
            web_server_host="127.0.0.1",
            web_server_port=port,
            web_server_tls=True,
        ))
    await web_server.start()
    try:
        # A subprocess ensures SSL_CERT_FILE is set before the LiveKit FFI
        # initializes its rustls root store.
        script = """
import asyncio
import json
import ssl
import sys
import urllib.request
from pathlib import Path
from livekit import rtc

async def main():
    endpoint = sys.argv[1]
    root_path = sys.argv[2]
    context = ssl.create_default_context(cafile=root_path)
    opener = urllib.request.build_opener(
        urllib.request.ProxyHandler({}), urllib.request.HTTPSHandler(context=context)
    )
    if sys.argv[4] == "hub":
        with opener.open(f"https://{endpoint}/cert", timeout=5) as response:
            cert = response.read()
        assert cert == Path(root_path).read_bytes()
        assert cert != Path(sys.argv[3]).read_bytes()
        assert b"PRIVATE KEY" not in cert

    with opener.open(f"https://{endpoint}/token?identity={sys.argv[5]}", timeout=5) as response:
        token = json.load(response)["token"]
    room = rtc.Room()
    await room.connect(f"wss://{endpoint}", token)
    assert room.connection_state == rtc.ConnectionState.CONN_CONNECTED
    await room.disconnect()

asyncio.run(main())
"""
        env = os.environ.copy()
        env["SSL_CERT_FILE"] = str(_tls_mod._ROOT_CERT_FILE)
        result = await asyncio.to_thread(
            subprocess.run,
            [
                sys.executable,
                "-c",
                script,
                f"localhost:{port}",
                str(_tls_mod._ROOT_CERT_FILE),
                str(_tls_mod._CERT_FILE),
                "standalone" if standalone else "hub",
                f"rust-tls-{uuid.uuid4().hex[:6]}",
            ],
            capture_output=True,
            text=True,
            timeout=30.0,
            env=env,
        )
    finally:
        await web_server.stop()

    assert result.returncode == 0, (
        f"LiveKit Python/Rust TLS connection failed\n"
        f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
    )
