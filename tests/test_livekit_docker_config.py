# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the LiveKit server configuration and docker run command."""
from __future__ import annotations

import asyncio
import json
import os
import re
import signal
import socket
import stat
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
import yaml
from livekit_server import __main__ as server_main
from livekit_server import _docker as _docker_mod
from livekit_server._docker import (
    LiveKitDocker,
    StartupError,
    _render_livekit_config,
    _write_livekit_config,
)
from livekit_server.config import LiveKitServerConfig, load_server_config, with_sample_config

import _helpers_subprocess


def _render_config(cfg: LiveKitServerConfig) -> dict:
    return yaml.safe_load(_render_livekit_config(cfg))


def test_udp_port_selection_uses_udp_and_all_ipv4_interfaces(monkeypatch):
    real_socket = socket.socket
    bindings = []
    selected_addresses = []

    class Probe:
        def __init__(self, family, kind):
            assert family == socket.AF_INET
            assert kind == socket.SOCK_DGRAM
            self.socket = real_socket(family, kind)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.socket.close()

        def bind(self, address):
            bindings.append(address)
            self.socket.bind(address)

        def getsockname(self):
            address = self.socket.getsockname()
            selected_addresses.append(address)
            return address

    # Keep the UDP reservation alive during selection. TCP availability is
    # independent and says nothing about the UDP port this test owns.
    with real_socket(socket.AF_INET, socket.SOCK_DGRAM) as occupied:
        occupied.bind(("127.0.0.1", 0))
        occupied_port = occupied.getsockname()[1]
        monkeypatch.setattr(_helpers_subprocess.socket, "socket", Probe)
        selected = _helpers_subprocess.pick_free_udp_port()
        assert selected != occupied_port
        assert selected_addresses == [("0.0.0.0", selected)]
        cfg = LiveKitServerConfig(api_key="test", api_secret="test", lk_port_udp=selected)
        assert _render_config(cfg)["rtc"]["udp_port"] == selected
    assert bindings == [("0.0.0.0", 0)]


def test_livekit_nat_options_are_disabled_by_default() -> None:
    cfg = LiveKitServerConfig(api_key="test-key", api_secret="test-secret")
    rtc = _render_config(cfg)["rtc"]

    assert rtc["use_external_ip"] is False
    assert rtc["skip_external_ip_validation"] is False


def test_livekit_nat_options_can_be_enabled() -> None:
    cfg = LiveKitServerConfig(
        api_key="test-key",
        api_secret="test-secret",
        lk_use_external_ip=True,
        lk_skip_external_ip_validation=True,
    )
    rtc = _render_config(cfg)["rtc"]

    assert rtc["use_external_ip"] is True
    assert rtc["skip_external_ip_validation"] is True


def test_livekit_config_file_is_owner_only(tmp_path: Path) -> None:
    cfg_path = tmp_path / "livekit.yaml"

    cfg = LiveKitServerConfig(api_key="test-key", api_secret="test-secret")
    _write_livekit_config(cfg_path, cfg)

    assert stat.S_IMODE(cfg_path.stat().st_mode) == 0o600


def test_livekit_image_is_pinned() -> None:
    assert re.fullmatch(
        r"livekit/livekit-server:v\d+\.\d+\.\d+", _docker_mod._LIVEKIT_IMAGE
    )


def test_docker_run_uses_pinned_image(monkeypatch: pytest.MonkeyPatch) -> None:
    argv: list[str] = []

    async def fake_exec(*cmd: str, **_kwargs: object) -> None:
        argv.extend(cmd)
        raise FileNotFoundError

    monkeypatch.setattr(_docker_mod.asyncio, "create_subprocess_exec", fake_exec)
    monkeypatch.setattr(_docker_mod, "_signaling_port_open", AsyncMock(return_value=False))

    cfg = LiveKitServerConfig(api_key="test-key", api_secret="test-secret")
    with pytest.raises(StartupError):
        asyncio.run(LiveKitDocker(cfg).start())

    image_at = argv.index(_docker_mod._LIVEKIT_IMAGE)
    # Everything after the image is passed to the container, not to docker.
    assert argv[image_at + 1] == "--config"
    assert "--cidfile" in argv
    assert not any(arg.endswith(":latest") for arg in argv)


async def test_dev_mode_uses_native_livekit_defaults_on_loopback(monkeypatch):
    proc = SimpleNamespace(pid=123, stdout=None, returncode=0, wait=AsyncMock(return_value=0))
    spawned = AsyncMock(return_value=proc)
    monkeypatch.setattr(_docker_mod.asyncio, "create_subprocess_exec", spawned)
    monkeypatch.setattr(_docker_mod, "_signaling_port_open", AsyncMock(return_value=False))
    server = LiveKitDocker(None)
    ready = AsyncMock()
    monkeypatch.setattr(server, "_wait_ready", ready)
    try:
        await server.start()
    finally:
        await server.stop()
    ready.assert_awaited_once_with(7880)
    arguments = spawned.await_args.args
    assert arguments[arguments.index(_docker_mod._LIVEKIT_IMAGE) + 1:] == (
        "--dev", "--bind", "127.0.0.1",
    )
    assert "-v" not in arguments


def _mock_service(monkeypatch):
    monkeypatch.delenv("_XR_AI_PREPARED_DEV_TLS", raising=False)
    monkeypatch.delenv("_XR_AI_LIVEKIT_SAMPLE_CONFIG", raising=False)
    docker = SimpleNamespace(start=AsyncMock(), wait=AsyncMock(return_value=7), stop=AsyncMock())
    handlers = {}

    async def wait_for_shutdown():
        await asyncio.Future()

    issuer = SimpleNamespace(
        prepare=Mock(), start=AsyncMock(), stop=AsyncMock(), wait=AsyncMock(side_effect=wait_for_shutdown),
    )
    monkeypatch.setattr(server_main, "LocalTokenIssuer", Mock(return_value=issuer))
    loop = asyncio.get_running_loop()
    monkeypatch.setattr(
        server_main, "load_server_config", Mock(return_value=LiveKitServerConfig("test-key", "test-secret"))
    )
    monkeypatch.setattr(server_main, "LiveKitDocker", Mock(return_value=docker))
    monkeypatch.setattr(loop, "add_signal_handler", handlers.__setitem__)
    monkeypatch.setattr(loop, "remove_signal_handler", handlers.pop)
    return docker, handlers


async def test_service_main_dev_skips_credential_configuration(monkeypatch):
    docker, handlers = _mock_service(monkeypatch)

    async def wait():
        handlers[signal.SIGTERM]()

    docker.wait.side_effect = wait
    await asyncio.wait_for(server_main.main(None, dev=True), timeout=1)

    server_main.load_server_config.assert_not_called()
    server_main.LocalTokenIssuer.assert_not_called()
    server_main.LiveKitDocker.assert_called_once_with(None)
    docker.stop.assert_awaited_once()


def test_service_cli_rejects_dev_with_config(monkeypatch, capsys):
    main = AsyncMock()
    monkeypatch.setattr(server_main, "main", main)
    monkeypatch.setattr(sys, "argv", ["livekit_server", "--dev", "--config", "server.yaml"])
    with pytest.raises(SystemExit) as caught:
        server_main.run()
    assert caught.value.code == 2
    assert "not allowed with argument" in capsys.readouterr().err
    main.assert_not_called()


async def test_service_reports_unexpected_docker_exit(monkeypatch):
    docker, handlers = _mock_service(monkeypatch)
    with pytest.raises(StartupError, match="exited unexpectedly.*7"):
        await asyncio.wait_for(server_main.main(None), timeout=1)
    docker.stop.assert_awaited_once()
    assert not handlers


def test_service_cli_uses_nonzero_exit_for_docker_failure(monkeypatch, capsys):
    monkeypatch.setattr(server_main, "setup_logging", Mock())
    monkeypatch.setattr(server_main, "main", AsyncMock(side_effect=StartupError("container exited")))
    monkeypatch.setattr(sys, "argv", ["livekit_server"])
    with pytest.raises(SystemExit) as caught:
        server_main.run()
    assert caught.value.code == 1
    assert capsys.readouterr().err == "container exited\n"


async def test_service_signal_during_startup_cancels_start_and_stops_container(monkeypatch, tmp_path):
    docker, handlers = _mock_service(monkeypatch)
    cancelled = asyncio.Event()
    ready_file = tmp_path / "livekit.ready"

    async def start():
        handlers[signal.SIGHUP]()
        try:
            await asyncio.Future()
        finally:
            cancelled.set()

    docker.start.side_effect = start
    await asyncio.wait_for(server_main.main(None, ready_file=ready_file), timeout=1)
    assert cancelled.is_set()
    assert not ready_file.exists()
    docker.wait.assert_not_awaited()
    docker.stop.assert_awaited_once()
    assert not handlers


async def test_service_signal_after_start_returns_cleanly(monkeypatch, tmp_path):
    docker, handlers = _mock_service(monkeypatch)

    ready_file = tmp_path / "livekit.ready"

    async def wait():
        while not ready_file.is_file():
            await asyncio.sleep(0)
        handlers[signal.SIGTERM]()
        return 0

    docker.wait.side_effect = wait
    await asyncio.wait_for(server_main.main(None, ready_file=ready_file), timeout=1)
    docker.start.assert_awaited_once()
    docker.wait.assert_awaited_once()
    docker.stop.assert_awaited_once()
    assert not handlers


@pytest.mark.parametrize("outcome", [
    "ready", "bad-certificate", "bind-error", "interrupted", "container-exit", "running-container-exit", "https-exit",
])
async def test_service_waits_for_https_and_cleans_up_both_resources(monkeypatch, tmp_path, outcome):
    docker, handlers = _mock_service(monkeypatch)
    cfg = replace(server_main.load_server_config.return_value, cert_file="cert", key_file="key")
    server_main.load_server_config.return_value = cfg
    endpoint = SimpleNamespace(prepare=Mock(), start=AsyncMock(), wait=AsyncMock(), stop=AsyncMock())
    monkeypatch.setattr(server_main, "LiveKitHTTPS", Mock(return_value=endpoint))
    ready_file = tmp_path / "livekit.ready"
    starting_https = asyncio.Event()
    serving_https = asyncio.Event()
    stopping_https = asyncio.Event()
    stopping_container = asyncio.Event()

    async def start_container():
        endpoint.prepare.assert_called_once()

    async def stop_https():
        stopping_https.set()
        await stopping_container.wait()

    async def stop_container():
        stopping_container.set()
        await stopping_https.wait()

    async def watch_container():
        if outcome == "container-exit":
            await starting_https.wait()
            return 5
        if outcome == "running-container-exit":
            await serving_https.wait()
            return 5
        await asyncio.Future()

    async def start_https():
        docker.start.assert_awaited_once()
        assert not ready_file.exists()
        starting_https.set()
        if outcome == "bind-error":
            raise StartupError("HTTPS bind failed")
        if outcome == "interrupted":
            handlers[signal.SIGHUP]()
        if outcome in {"interrupted", "container-exit"}:
            await asyncio.Future()

    async def watch_https():
        assert ready_file.is_file()
        serving_https.set()
        if outcome == "https-exit":
            raise StartupError("HTTPS exited unexpectedly")
        if outcome != "running-container-exit":
            handlers[signal.SIGTERM]()
        await asyncio.Future()

    if outcome == "bad-certificate":
        endpoint.prepare.side_effect = StartupError("HTTPS certificate invalid")
    docker.start.side_effect = start_container
    docker.stop.side_effect = stop_container
    docker.wait.side_effect = watch_container
    endpoint.start.side_effect = start_https
    endpoint.stop.side_effect = stop_https
    endpoint.wait.side_effect = watch_https
    task = asyncio.wait_for(server_main.main(None, ready_file=ready_file), timeout=2)
    expected_error = {
        "bad-certificate": "HTTPS certificate invalid",
        "bind-error": "HTTPS bind failed",
        "container-exit": "container exited unexpectedly",
        "running-container-exit": "container exited unexpectedly",
        "https-exit": "HTTPS exited unexpectedly",
    }.get(outcome)
    if expected_error:
        with pytest.raises(StartupError, match=expected_error):
            await task
    else:
        await task

    if outcome == "bad-certificate":
        docker.start.assert_not_awaited()
        endpoint.start.assert_not_awaited()
    assert ready_file.exists() == (outcome in {"ready", "https-exit", "running-container-exit"})
    endpoint.stop.assert_awaited_once()
    docker.stop.assert_awaited_once()
    assert not handlers


@pytest.mark.parametrize("spent_before_fallback", [0.0, 3.25])
async def test_stop_falls_back_to_removing_only_the_owned_container(monkeypatch, tmp_path, spent_before_fallback):
    docker = LiveKitDocker(LiveKitServerConfig("test-key", "test-secret"))
    owned_id = "a" * 64
    docker._cidfile = tmp_path / "container.id"
    docker._cidfile.write_text(owned_id)
    proc = SimpleNamespace(returncode=None, pid=123, kill=Mock(), wait=AsyncMock())
    docker._proc = proc
    calls = []
    elapsed = 0.0
    monkeypatch.setattr(_docker_mod, "_SHUTDOWN_BUDGET", 4.0)
    monkeypatch.setattr(_docker_mod, "monotonic", lambda: elapsed)
    reap = AsyncMock(wraps=asyncio.wait_for)
    monkeypatch.setattr(_docker_mod.asyncio, "wait_for", reap)

    def run(command, *, timeout, **kwargs):
        nonlocal elapsed
        calls.append((command, timeout))
        if command[1] == "stop":
            elapsed += spent_before_fallback
            raise subprocess.TimeoutExpired(command, timeout)
        elapsed += 0.25
        return subprocess.CompletedProcess(command, 1, "", "No such container")

    monkeypatch.setattr(_docker_mod.subprocess, "run", run)
    await docker.stop()
    proc.kill.assert_called_once()
    proc.wait.assert_awaited_once()
    stop, remove = calls
    assert stop[0] == ["docker", "stop", "--time", "10", owned_id]
    assert remove[0] == ["docker", "rm", "-f", owned_id]
    assert stop[1] == 1.0
    assert remove[1] == min(2.0, 4.0 - spent_before_fallback)
    reap.assert_awaited_once()
    assert reap.await_args.kwargs["timeout"] == 4.0 - spent_before_fallback - 0.25


@pytest.mark.parametrize("stderr", ["No such container", "Docker daemon denied the stop"])
async def test_stop_distinguishes_an_already_removed_container_from_docker_failure(monkeypatch, tmp_path, stderr):
    docker = LiveKitDocker(LiveKitServerConfig("test-key", "test-secret"))
    owned_id = "a" * 64
    docker._cidfile = tmp_path / "container.id"
    docker._cidfile.write_text(owned_id)
    docker._proc = SimpleNamespace(returncode=1, pid=123, wait=AsyncMock(return_value=1))
    run = Mock(side_effect=lambda args, **_: subprocess.CompletedProcess(args, 1, "", stderr))
    warn = Mock()
    monkeypatch.setattr(_docker_mod.subprocess, "run", run)
    monkeypatch.setattr(_docker_mod, "logger", SimpleNamespace(info=Mock(), warning=warn))

    await docker.stop()

    calls = [call.args[0] for call in run.call_args_list]
    assert calls[0] == ["docker", "stop", "--time", "10", owned_id]
    if stderr == "No such container":
        assert len(calls) == 1
        warn.assert_not_called()
    else:
        assert calls[1] == ["docker", "rm", "-f", owned_id]
        assert warn.call_args_list[0].args[1] == stderr


@pytest.mark.parametrize("setting", ["lk_port_ws: 0", "lk_port_tcp: true", "lk_port_udp: 65536",
                                     "lk_use_external_ip: 'true'", "lk_skip_external_ip_validation: 1",
                                     "room_name: ''", "https_port: 0", "cert_file: leaf.crt",
                                     "token_issuer_port: 7880", "token_issuer_port: 0"])
def test_server_config_rejects_invalid_settings(tmp_path, monkeypatch, setting):
    path = tmp_path / "livekit_server.yaml"
    path.write_text(setting)
    with pytest.raises(ValueError, match=setting.split(":", 1)[0]):
        load_server_config(path)


def test_server_config_resolves_supplied_https_files(monkeypatch, tmp_path):
    path = tmp_path / "livekit_server.yaml"
    path.write_text("cert_file: tls/server.crt\nkey_file: tls/server.key\n")

    cfg = load_server_config(path)
    assert cfg.cert_file == str(tmp_path / "tls/server.crt")
    assert cfg.key_file == str(tmp_path / "tls/server.key")


@pytest.mark.parametrize(("hub_yaml", "room", "identity"), [
    ("room_name: other-room\nidentity: app-hub\n", "other-room", "app-hub"),
    ("# Only defaults\n", "xr-room", "xr-hub-connector"),
    ("enable_web_server: true\n", "xr-room", "xr-hub-connector"),
])
def test_stock_https_uses_the_prepared_certificate_and_hub_room(monkeypatch, tmp_path, hub_yaml, room, identity):
    leaf, key, ca = (str(tmp_path / name) for name in ("leaf.crt", "leaf.key", "root.crt"))
    monkeypatch.setenv("_XR_AI_PREPARED_DEV_TLS", json.dumps([leaf, key, ca]))
    hub_config = tmp_path / "hub.yaml"
    hub_config.write_text(hub_yaml)
    monkeypatch.setenv("_XR_AI_LIVEKIT_SAMPLE_CONFIG", str(hub_config))

    cfg = with_sample_config(LiveKitServerConfig("test-key", "test-secret"))
    assert (cfg.cert_file, cfg.key_file) == (leaf, key)
    assert (cfg.room_name, cfg.hub_identity) == (room, identity)
    assert cfg.https_host == "127.0.0.1"


def test_prepared_certificate_without_sample_config_preserves_https_host(monkeypatch, tmp_path):
    leaf, key, ca = (str(tmp_path / name) for name in ("leaf.crt", "leaf.key", "root.crt"))
    monkeypatch.setenv("_XR_AI_PREPARED_DEV_TLS", json.dumps([leaf, key, ca]))
    monkeypatch.delenv("_XR_AI_LIVEKIT_SAMPLE_CONFIG", raising=False)
    cfg = with_sample_config(LiveKitServerConfig("test-key", "test-secret", https_host="192.0.2.1"))
    assert (cfg.cert_file, cfg.https_host) == (leaf, "192.0.2.1")


def test_plain_mode_leaves_the_config_unchanged(monkeypatch):
    monkeypatch.delenv("_XR_AI_PREPARED_DEV_TLS", raising=False)
    cfg = LiveKitServerConfig("test-key", "test-secret")
    assert with_sample_config(cfg) is cfg


async def test_service_builds_https_with_the_prepared_sample_settings(monkeypatch, tmp_path):
    docker, handlers = _mock_service(monkeypatch)
    leaf, key, ca = (str(tmp_path / name) for name in ("leaf.crt", "leaf.key", "root.crt"))
    monkeypatch.setenv("_XR_AI_PREPARED_DEV_TLS", json.dumps([leaf, key, ca]))
    hub_config = tmp_path / "hub.yaml"
    hub_config.write_text("room_name: app-room\nidentity: app-hub\n")
    monkeypatch.setenv("_XR_AI_LIVEKIT_SAMPLE_CONFIG", str(hub_config))

    endpoint = SimpleNamespace(prepare=Mock(), start=AsyncMock(), wait=AsyncMock(), stop=AsyncMock())
    monkeypatch.setattr(server_main, "LiveKitHTTPS", Mock(return_value=endpoint))

    async def wait_for_stop():
        handlers[signal.SIGTERM]()
        await asyncio.Future()

    async def await_container():
        await asyncio.Future()

    endpoint.wait.side_effect = wait_for_stop
    docker.wait.side_effect = await_container
    await asyncio.wait_for(server_main.main(None), timeout=2)
    server_main.LiveKitHTTPS.assert_called_once_with(replace(
        server_main.load_server_config.return_value,
        cert_file=leaf,
        key_file=key,
        https_host="127.0.0.1",
        room_name="app-room",
        hub_identity="app-hub",
    ))


def test_server_config_loads_reference_yaml_and_generates_signing_credentials():
    path = Path(__file__).resolve().parents[1] / "services/livekit-server/livekit_server.yaml"
    cfg = load_server_config(path)
    assert cfg == LiveKitServerConfig(cfg.api_key, cfg.api_secret)
    assert len(cfg.api_secret) >= 32
    next_cfg = load_server_config(path)
    assert (next_cfg.api_key, next_cfg.api_secret) != (cfg.api_key, cfg.api_secret)
    assert cfg.api_secret not in repr(cfg)


@pytest.mark.parametrize("absolute", [False, True])
def test_server_config_loads_private_credentials(tmp_path, absolute):
    path = tmp_path / "server.yaml"
    credentials = tmp_path / "signing.yaml"
    secret = "private-development-signing-key-long-enough"
    path.write_text(f"credentials_file: {credentials if absolute else credentials.name}\n")
    credentials.write_text(f"api_key: ' a-key '\napi_secret: ' {secret} '\n")
    credentials.chmod(0o600)
    cfg = load_server_config(path)
    assert (cfg.api_key, cfg.api_secret) == ("a-key", secret)


def test_server_config_refuses_public_dev_pair_outside_dev_mode(tmp_path):
    path = tmp_path / "server.yaml"
    path.write_text("credentials_file: signing.yaml\n")
    credentials = tmp_path / "signing.yaml"
    credentials.write_text("api_key: ' devkey '\napi_secret: ' secret '\n")
    credentials.chmod(0o600)
    with pytest.raises(ValueError, match="development credentials are only available with --dev"):
        load_server_config(path)


def test_server_yaml_utf8_error_names_the_file(tmp_path):
    path = tmp_path / "server.yaml"
    path.write_bytes(b"api_key: \xff\n")
    with pytest.raises(ValueError, match="configuration must be UTF-8 encoded") as caught:
        load_server_config(path)
    assert str(path) in str(caught.value)


@pytest.mark.parametrize(("contents", "mode", "message"), [
    (None, 0o600, "No such file"),
    ("api_secret: [", 0o600, "invalid LiveKit credentials YAML"),
    ("api_secret: secret", 0o600, "must contain api_key and api_secret"),
    ("api_key: a\napi_secret: b\nextra: c", 0o600, "must contain api_key and api_secret"),
    ("api_key: ''\napi_secret: non-empty", 0o600, "must be non-empty strings"),
    ("api_key: non-empty\napi_secret: 17", 0o600, "must be non-empty strings"),
    ("api_key: a\napi_secret: short", 0o600, "at least 32 characters"),
    ("api_key: a\napi_secret: short", 0o640, "owner-only permissions"),
    ("api_key: a\napi_secret: short", 0o604, "owner-only permissions"),
])
def test_credentials_file_rejects_unsafe_input(tmp_path, contents, mode, message):
    path = tmp_path / "server.yaml"
    credentials = tmp_path / "signing.yaml"
    path.write_text("credentials_file: signing.yaml\n")
    if contents is not None:
        credentials.write_text(contents)
        credentials.chmod(mode)
    with pytest.raises(ValueError, match=message) as caught:
        load_server_config(path)
    assert str(credentials) in str(caught.value)


def test_credentials_file_refuses_different_owner(tmp_path, monkeypatch):
    path = tmp_path / "server.yaml"
    credentials = tmp_path / "signing.yaml"
    path.write_text("credentials_file: signing.yaml\n")
    credentials.touch(mode=0o600)
    monkeypatch.setattr(os, "geteuid", lambda: credentials.stat().st_uid + 1)
    with pytest.raises(ValueError, match="owned by the service user"):
        load_server_config(path)


@pytest.mark.parametrize(("contents", "message"), [
    ("credentials_file: null", "credentials_file must be a path"),
    ("api_key: old\napi_secret: old", "move api_key and api_secret"),
])
def test_server_config_rejects_invalid_credential_setting(tmp_path, contents, message):
    path = tmp_path / "server.yaml"
    path.write_text(contents)
    with pytest.raises(ValueError, match=message) as caught:
        load_server_config(path)
    assert str(path) in str(caught.value)


async def test_service_waits_for_issuer_and_reports_its_exit(monkeypatch, tmp_path):
    docker, _ = _mock_service(monkeypatch)
    issuer = server_main.LocalTokenIssuer.return_value
    ready_file = tmp_path / "livekit.ready"
    warning = Mock()
    monkeypatch.setattr(server_main.logger, "warning", warning)
    starting_issuer, issuer_ready, issuer_exit = asyncio.Event(), asyncio.Event(), asyncio.Event()

    async def start_docker():
        issuer.prepare.assert_called_once()

    async def start_issuer():
        starting_issuer.set()
        await issuer_ready.wait()

    async def wait_issuer():
        await issuer_exit.wait()
        raise StartupError("LiveKit local token issuer exited unexpectedly")

    docker.start.side_effect = start_docker

    async def wait_container():
        await asyncio.Future()

    docker.wait.side_effect = wait_container
    issuer.start.side_effect = start_issuer
    issuer.wait.side_effect = wait_issuer
    async with asyncio.timeout(2):
        service = asyncio.create_task(server_main.main(None, ready_file=ready_file))
        try:
            await starting_issuer.wait()
            assert not ready_file.exists()
            warning.assert_called_once()
            assert "no public HTTPS listener" in warning.call_args.args[0]
            issuer_ready.set()
            while not ready_file.exists():
                await asyncio.sleep(0)
            issuer_exit.set()
            with pytest.raises(StartupError, match="token issuer exited"):
                await service
        finally:
            if not service.done():
                service.cancel()
                await asyncio.gather(service, return_exceptions=True)
    issuer.stop.assert_awaited_once()
    docker.stop.assert_awaited_once()


async def test_service_refuses_occupied_issuer_before_starting_docker(monkeypatch):
    issuer_type = server_main.LocalTokenIssuer
    docker, _ = _mock_service(monkeypatch)
    monkeypatch.setattr(server_main, "LocalTokenIssuer", issuer_type)
    with socket.socket() as occupied:
        occupied.bind(("127.0.0.1", 0))
        occupied.listen()
        port = occupied.getsockname()[1]
        cfg = server_main.load_server_config.return_value
        server_main.load_server_config.return_value = replace(cfg, token_issuer_port=port)
        with pytest.raises(StartupError, match=rf"issuer endpoint at 127\.0\.0\.1:{port}"):
            await server_main.main(None)
    docker.start.assert_not_awaited()


async def test_service_closes_prepared_issuer_if_https_prepare_fails(monkeypatch):
    issuer_type = server_main.LocalTokenIssuer
    docker, _ = _mock_service(monkeypatch)
    cfg = replace(
        server_main.load_server_config.return_value,
        cert_file="cert", key_file="key",
    )
    server_main.load_server_config.return_value = cfg
    issuer = issuer_type(cfg)
    # Let the OS assign an unused port without releasing the bound socket.
    issuer._server.config.port = 0
    monkeypatch.setattr(server_main, "LocalTokenIssuer", Mock(return_value=issuer))
    https = SimpleNamespace(stop=AsyncMock())
    monkeypatch.setattr(server_main, "LiveKitHTTPS", Mock(return_value=https))
    socket_before_failure = None

    def fail_prepare():
        nonlocal socket_before_failure
        socket_before_failure = issuer._socket
        assert socket_before_failure is not None
        raise StartupError("HTTPS failed")

    https.prepare = fail_prepare
    with pytest.raises(StartupError, match="HTTPS failed"):
        await server_main.main(None)
    assert socket_before_failure is not None and socket_before_failure.fileno() == -1
    docker.start.assert_not_awaited()
