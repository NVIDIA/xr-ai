# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the LiveKit server configuration and docker run command."""
from __future__ import annotations

import asyncio
import re
import socket
import stat
import subprocess
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
import yaml
from device_io_hub._errors import StartupError
from device_io_hub.transport.livekit import _docker as _docker_mod
from device_io_hub.transport.livekit._docker import (
    LiveKitDocker,
    _render_livekit_config,
    _write_livekit_config,
)
from device_io_hub.transport.livekit.config import LiveKitConnectorConfig

import _helpers_subprocess

_OWNED_ID = "a3" * 32


def _render_config(cfg: LiveKitConnectorConfig) -> dict:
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
        cfg = LiveKitConnectorConfig(api_key="test", api_secret="test", lk_port_udp=selected)
        assert _render_config(cfg)["rtc"]["udp_port"] == selected
    assert bindings == [("0.0.0.0", 0)]


def test_livekit_nat_options_are_disabled_by_default() -> None:
    cfg = LiveKitConnectorConfig(api_key="test-key", api_secret="test-secret")
    rtc = _render_config(cfg)["rtc"]

    assert rtc["use_external_ip"] is False
    assert rtc["skip_external_ip_validation"] is False


def test_livekit_nat_options_can_be_enabled() -> None:
    cfg = LiveKitConnectorConfig(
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

    cfg = LiveKitConnectorConfig(api_key="test-key", api_secret="test-secret")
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
    monkeypatch.setattr(_docker_mod.subprocess, "run", lambda *a, **k: None)

    cfg = LiveKitConnectorConfig(api_key="test-key", api_secret="test-secret")
    with pytest.raises(StartupError):
        asyncio.run(LiveKitDocker(cfg).start())

    image_at = argv.index(_docker_mod._LIVEKIT_IMAGE)
    # Everything after the image is passed to the container, not to docker.
    assert argv[image_at + 1] == "--config"
    assert not any(arg.endswith(":latest") for arg in argv)


@pytest.mark.asyncio
async def test_cancelled_container_spawn_retains_process_until_cleanup(monkeypatch):
    spawning = asyncio.Event()
    release = asyncio.Event()
    process = SimpleNamespace(pid=37, returncode=None, stdout=None, wait=AsyncMock(return_value=0))

    async def spawn(*args, **_kwargs):
        spawning.set()
        await release.wait()
        Path(args[args.index("--cidfile") + 1]).write_text(_OWNED_ID)
        return process

    docker_command = Mock()
    monkeypatch.setattr(_docker_mod.asyncio, "create_subprocess_exec", spawn)
    monkeypatch.setattr(_docker_mod.subprocess, "run", docker_command)
    docker = LiveKitDocker(LiveKitConnectorConfig(api_key="key", api_secret="secret"))
    owner = asyncio.create_task(docker.start())
    try:
        await asyncio.wait_for(spawning.wait(), timeout=1)
        owner.cancel()
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(owner, timeout=1)
        assert docker._proc is process
        await docker.stop()
    finally:
        owner.cancel()
        await asyncio.gather(owner, return_exceptions=True)
    assert docker._tmpdir is None
    assert docker._proc is None
    assert docker_command.call_args.args[0][-1] == _OWNED_ID
    assert docker_command.call_args.args[0][:2] == ["docker", "stop"]
    process.wait.assert_awaited_once()


@pytest.mark.asyncio
async def test_conflicting_container_name_reports_error_without_touching_that_container(monkeypatch):
    conflict = f'container name "/{_docker_mod._CONTAINER_NAME}" is already in use'
    stdout = asyncio.StreamReader()
    stdout.feed_data(b"image pull progress\n" * 300)
    stdout.feed_data(conflict.encode() + b"\n")
    stdout.feed_eof()
    process = SimpleNamespace(pid=37, returncode=125, stdout=stdout, wait=AsyncMock(return_value=125))

    async def spawn(*args, **_kwargs):
        cidfile = Path(args[args.index("--cidfile") + 1])
        assert not cidfile.exists()
        assert stat.S_IMODE(cidfile.parent.stat().st_mode) == 0o700
        return process

    docker_command = Mock(return_value=SimpleNamespace(stdout=""))
    monkeypatch.setattr(_docker_mod.asyncio, "create_subprocess_exec", spawn)
    monkeypatch.setattr(_docker_mod.subprocess, "run", docker_command)
    docker = LiveKitDocker(LiveKitConnectorConfig(api_key="key", api_secret="secret"))
    try:
        with pytest.raises(StartupError, match=conflict):
            await docker.start()
        docker._atexit_kill()
    finally:
        await docker.stop()
    for call in docker_command.call_args_list:
        argv = call.args[0]
        assert argv[:3] == ["docker", "container", "ls"]
        assert argv[-1].startswith("label=xr-ai.livekit.owner=")
    process.wait.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("stop_fails", [False, True])
async def test_livekit_cleanup_only_targets_the_id_recorded_by_docker(monkeypatch, stop_fails):
    process = SimpleNamespace(pid=37, returncode=None, stdout=None, wait=AsyncMock(return_value=0), kill=Mock())

    async def spawn(*args, **_kwargs):
        Path(args[args.index("--cidfile") + 1]).write_text(_OWNED_ID)
        return process

    def docker_command(argv, **kwargs):
        assert argv[-1] == _OWNED_ID
        commands.append(argv[1])
        if stop_fails and argv[1] == "stop" and kwargs.get("check"):
            raise subprocess.CalledProcessError(1, argv)

    commands = []
    monkeypatch.setattr(_docker_mod.asyncio, "create_subprocess_exec", spawn)
    monkeypatch.setattr(_docker_mod.subprocess, "run", docker_command)
    docker = LiveKitDocker(LiveKitConnectorConfig(api_key="key", api_secret="secret"))
    monkeypatch.setattr(docker, "_wait_ready", AsyncMock())
    await docker.start()
    try:
        docker._atexit_kill()
    finally:
        await docker.stop()
    assert commands == (["stop", "stop", "rm"] if stop_fails else ["stop", "stop"])
    assert process.kill.call_count == int(stop_fails)
    process.wait.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("error", ["transient", "persistent", "No such container"])
async def test_livekit_cleanup_retries_failed_removal_without_forgetting_owned_id(monkeypatch, error):
    process = SimpleNamespace(pid=37, returncode=2, stdout=None, wait=AsyncMock(return_value=2))

    async def spawn(*args, **_kwargs):
        Path(args[args.index("--cidfile") + 1]).write_text(_OWNED_ID)
        return process

    attempts = []

    def remove(argv, **kwargs):
        assert argv == ["docker", "rm", "-f", _OWNED_ID]
        assert kwargs["check"]
        attempts.append(argv)
        if len(attempts) == 1 or error == "persistent":
            raise subprocess.CalledProcessError(1, argv, stderr=error)

    monkeypatch.setattr(_docker_mod.asyncio, "create_subprocess_exec", spawn)
    monkeypatch.setattr(_docker_mod.subprocess, "run", remove)
    docker = LiveKitDocker(LiveKitConnectorConfig(api_key="key", api_secret="secret"))
    monkeypatch.setattr(docker, "_wait_ready", AsyncMock())
    await docker.start()
    try:
        if error == "persistent":
            with pytest.raises(RuntimeError, match=_OWNED_ID):
                await docker.stop()
            assert docker._owned_id() == _OWNED_ID
        else:
            await docker.stop()
        assert len(attempts) == (1 if error == "No such container" else 2)
    finally:
        monkeypatch.setattr(_docker_mod.subprocess, "run", Mock())
        await docker.stop()
    assert docker._owned_id() is None


@pytest.mark.asyncio
async def test_cancel_before_cid_recovers_only_this_launch_by_label(monkeypatch):
    process = SimpleNamespace(pid=37, returncode=None, stdout=None, wait=AsyncMock(return_value=-9), kill=Mock())
    started = asyncio.Event()
    labels = []
    removed = []
    responses = iter(["", _OWNED_ID])

    async def spawn(*args, **_kwargs):
        if "--label" in args:
            labels.append(args[args.index("--label") + 1])
        return process

    async def pending(_port):
        started.set()
        await asyncio.Future()

    def command(argv, **kwargs):
        if argv[:3] == ["docker", "container", "ls"]:
            assert argv[-2:] == ["--filter", f"label={labels[0]}"]
            return SimpleNamespace(stdout=next(responses))
        assert argv[:3] == ["docker", "rm", "-f"]
        removed.append(argv[-1])

    monkeypatch.setattr(_docker_mod.asyncio, "create_subprocess_exec", spawn)
    monkeypatch.setattr(_docker_mod.subprocess, "run", command)
    docker = LiveKitDocker(LiveKitConnectorConfig(api_key="key", api_secret="secret"))
    monkeypatch.setattr(docker, "_wait_ready", pending)
    owner = asyncio.create_task(docker.start())
    try:
        await asyncio.wait_for(started.wait(), timeout=2)
    finally:
        owner.cancel()
        await asyncio.gather(owner, return_exceptions=True)
        await docker.stop()
    process.kill.assert_called_once()
    process.wait.assert_awaited_once()
    assert removed == [_OWNED_ID]
