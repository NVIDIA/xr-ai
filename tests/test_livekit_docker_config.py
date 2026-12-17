# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the LiveKit server configuration and docker run command."""
from __future__ import annotations

import asyncio
import re
import signal
import socket
import stat
import subprocess
import sys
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
from livekit_server.config import LiveKitServerConfig, load_server_config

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
    docker = SimpleNamespace(start=AsyncMock(), wait=AsyncMock(return_value=7), stop=AsyncMock())
    handlers = {}
    loop = asyncio.get_running_loop()
    monkeypatch.setattr(server_main, "load_server_config", Mock())
    monkeypatch.setattr(server_main, "LiveKitDocker", Mock(return_value=docker))
    monkeypatch.setattr(loop, "add_signal_handler", handlers.__setitem__)
    monkeypatch.setattr(loop, "remove_signal_handler", handlers.pop)
    return docker, handlers


async def test_service_main_dev_skips_credential_configuration(monkeypatch):
    docker, handlers = _mock_service(monkeypatch)
    monkeypatch.delenv("LIVEKIT_API_KEY", raising=False)
    monkeypatch.delenv("LIVEKIT_API_SECRET", raising=False)

    async def wait():
        handlers[signal.SIGTERM]()

    docker.wait.side_effect = wait
    await asyncio.wait_for(server_main.main(None, dev=True), timeout=1)

    server_main.load_server_config.assert_not_called()
    server_main.LiveKitDocker.assert_called_once_with(None)
    docker.stop.assert_awaited_once()


@pytest.mark.parametrize("credential_var", ["LIVEKIT_API_KEY", "LIVEKIT_API_SECRET"])
def test_dev_cli_rejects_credential_environment(monkeypatch, credential_var, capsys):
    monkeypatch.setattr(server_main, "setup_logging", Mock())
    load = Mock()
    spawn = Mock()
    monkeypatch.setattr(server_main, "load_server_config", load)
    monkeypatch.setattr(server_main, "LiveKitDocker", spawn)
    monkeypatch.delenv("LIVEKIT_API_KEY", raising=False)
    monkeypatch.delenv("LIVEKIT_API_SECRET", raising=False)
    monkeypatch.setenv(credential_var, "configured-value")
    monkeypatch.setattr(sys, "argv", ["livekit_server", "--dev"])

    with pytest.raises(SystemExit) as caught:
        server_main.run()

    assert caught.value.code == 1
    assert "unset LIVEKIT_API_KEY and LIVEKIT_API_SECRET" in capsys.readouterr().err
    load.assert_not_called()
    spawn.assert_not_called()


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
        assert ready_file.is_file()
        handlers[signal.SIGTERM]()
        return 0

    docker.wait.side_effect = wait
    await asyncio.wait_for(server_main.main(None, ready_file=ready_file), timeout=1)
    docker.start.assert_awaited_once()
    docker.wait.assert_awaited_once()
    docker.stop.assert_awaited_once()
    assert not handlers


async def test_stop_falls_back_to_removing_only_the_owned_container(monkeypatch, tmp_path):
    docker = LiveKitDocker(LiveKitServerConfig("test-key", "test-secret"))
    owned_id = "a" * 64
    docker._cidfile = tmp_path / "container.id"
    docker._cidfile.write_text(owned_id)
    proc = SimpleNamespace(returncode=None, pid=123, kill=Mock(), wait=AsyncMock())
    docker._proc = proc
    calls = []

    def run(command, **kwargs):
        calls.append(command)
        if command[1] == "stop":
            raise subprocess.TimeoutExpired(command, kwargs["timeout"])
        return subprocess.CompletedProcess(command, 1, "", "No such container")

    monkeypatch.setattr(_docker_mod.subprocess, "run", run)
    await docker.stop()
    proc.kill.assert_called_once()
    proc.wait.assert_awaited_once()
    assert calls == [["docker", "stop", "--time", "10", owned_id], ["docker", "rm", "-f", owned_id]]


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
                                     "lk_use_external_ip: 'true'", "lk_skip_external_ip_validation: 1", "room_name: r"])
def test_server_config_rejects_invalid_settings(tmp_path, monkeypatch, setting):
    monkeypatch.setenv("LIVEKIT_API_KEY", "key")
    monkeypatch.setenv("LIVEKIT_API_SECRET", "secret")
    path = tmp_path / "livekit_server.yaml"
    path.write_text(setting)
    with pytest.raises(ValueError, match=setting.split(":", 1)[0]):
        load_server_config(path)


def test_server_config_loads_reference_yaml(monkeypatch):
    monkeypatch.setenv("LIVEKIT_API_KEY", "key")
    monkeypatch.setenv("LIVEKIT_API_SECRET", "secret")
    path = Path(__file__).resolve().parents[1] / "services/livekit-server/livekit_server.yaml"
    assert load_server_config(path) == LiveKitServerConfig("key", "secret")


@pytest.mark.parametrize("source", ["env", "yaml"])
def test_server_config_refuses_public_dev_pair_outside_dev_mode(tmp_path, monkeypatch, source):
    path = None
    if source == "env":
        monkeypatch.setenv("LIVEKIT_API_KEY", " devkey ")
        monkeypatch.setenv("LIVEKIT_API_SECRET", " secret ")
    else:
        monkeypatch.delenv("LIVEKIT_API_KEY", raising=False)
        monkeypatch.delenv("LIVEKIT_API_SECRET", raising=False)
        path = tmp_path / "server.yaml"
        path.write_text("api_key: ' devkey '\napi_secret: ' secret '\n")

    with pytest.raises(ValueError, match="development credentials require loopback mode") as caught:
        load_server_config(path)

    assert "uv run --project services/livekit-server livekit_server --dev" in str(caught.value)


def test_server_yaml_utf8_error_names_the_file(tmp_path):
    path = tmp_path / "server.yaml"
    path.write_bytes(b"api_key: \xff\n")
    with pytest.raises(ValueError, match="configuration must be UTF-8 encoded") as caught:
        load_server_config(path)
    assert str(path) in str(caught.value)
