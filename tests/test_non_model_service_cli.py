# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Contract tests for lightweight service entry points and their signal handling."""

from __future__ import annotations

import asyncio
import importlib
import importlib.util
import shutil
import signal
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

_ROOT = Path(__file__).resolve().parents[1]
_CAPTURE_COMMAND = ("services/device-io-hub", "device_io_hub.capture")
_RPC_COMMANDS = [
    ("services/openxr-service", "openxr_service"),
    ("services/video-memory-service", "video_memory_service"),
    ("agent-samples/xr-render-demo/scene", "xr_render_scene"),
]
_COMMANDS = [
    ("services/cloudxr-runtime", "cloudxr_runtime"),
    ("services/device-io-hub", "device_io_hub"),
    _CAPTURE_COMMAND,
    *_RPC_COMMANDS,
]


def _entry_point(monkeypatch, source, module):
    monkeypatch.syspath_prepend(str(_ROOT / source))
    return importlib.import_module(f"{module}.__main__")


@pytest.mark.parametrize("source,module", _COMMANDS)
@pytest.mark.parametrize("args,status", [
    (["--help"], 0),
    (["--invalid"], 2),
    (["--config"], 2),
    (["--conf", "config.yaml"], 2),
])
def test_cli_validates_before_initialization(monkeypatch, capsys, source, module, args, status):
    entry = _entry_point(monkeypatch, source, module)
    monkeypatch.setattr(entry, "setup_logging", lambda *_: pytest.fail("service startup began"))
    if module == "device_io_hub":
        monkeypatch.setattr(entry, "acquire_instance_lock", lambda: pytest.fail("Hub lock acquired"))
    monkeypatch.setattr(sys, "argv", [module, *args])
    with pytest.raises(SystemExit) as exited:
        entry.run()
    output = capsys.readouterr()
    assert exited.value.code == status
    assert "usage:" in (output.err if status else output.out)
    if not status:
        assert "--config" in output.out
        assert "--ready-file" in output.out


@pytest.mark.parametrize("config_argument", [None, "relative", "absolute", "missing"])
def test_capture_cli_loads_working_directory_or_explicit_config_without_bundled_yaml(
    tmp_path, monkeypatch, config_argument,
):
    package = tmp_path / "site-packages" / "device_io_hub" / "capture"
    package.mkdir(parents=True)
    source = _ROOT / "services/device-io-hub/device_io_hub/capture/__main__.py"
    shutil.copyfile(source, package / "__main__.py")
    spec = importlib.util.spec_from_file_location("device_io_hub.capture._test_cli", package / "__main__.py")
    assert spec is not None and spec.loader is not None
    entry = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(entry)
    assert not list((tmp_path / "site-packages").rglob("*.yaml"))

    directory = tmp_path / "deployment"
    directory.mkdir()
    (directory / "media_capture.yaml").write_text("out_dir: default-artifacts\n")
    explicit = directory / "config/capture.yaml"
    explicit.parent.mkdir()
    explicit.write_text("out_dir: explicit-artifacts\n")
    monkeypatch.chdir(directory)
    ready = directory / "ready"
    argv = ["device_io_capture", "--ready-file", str(ready)]
    if config_argument is not None:
        path = {
            "relative": "config/capture.yaml",
            "absolute": str(explicit),
            "missing": "missing.yaml",
        }[config_argument]
        argv += ["--config", path]
    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.setattr(entry, "setup_logging", lambda _: None)
    expected_output = (
        explicit.parent / "explicit-artifacts" if config_argument else directory / "default-artifacts"
    )
    events = []

    class Capture:
        def __init__(self, config):
            assert Path(config.out_dir) == expected_output

        async def start(self):
            assert not ready.exists()
            events.append("start")

        async def run(self):
            assert ready.is_file()
            events.append("run")

        async def stop(self):
            events.append("stop")

    monkeypatch.setattr(entry, "CaptureService", Capture)
    if config_argument == "missing":
        with pytest.raises(FileNotFoundError, match="missing.yaml"):
            entry.run()
        assert not ready.exists()
        assert not events
    else:
        entry.run()
        assert events == ["start", "run", "stop"]


@pytest.mark.asyncio
@pytest.mark.parametrize("source,module", _RPC_COMMANDS)
async def test_rpc_cli_cancels_serving_and_finishes_cleanup_after_repeated_term(
    tmp_path, monkeypatch, source, module,
):
    entry = _entry_point(monkeypatch, source, module)
    ready_file = tmp_path / "ready"
    started = asyncio.Event()
    cleaning_up = asyncio.Event()
    finish_cleanup = asyncio.Event()
    loop = asyncio.get_running_loop()
    handlers = {}
    monkeypatch.setattr(loop, "add_signal_handler", lambda sig, callback: handlers.update({sig: callback}))
    monkeypatch.setattr(loop, "remove_signal_handler", lambda sig: handlers.pop(sig))

    async def serve(config, ready):
        assert config["test"] and ready == ready_file
        try:
            started.set()
            await asyncio.Event().wait()
        finally:
            cleaning_up.set()
            await finish_cleanup.wait()

    monkeypatch.setattr(entry, "_serve", serve)
    task = asyncio.create_task(entry._run({"test": True}, ready_file))
    try:
        await asyncio.wait_for(started.wait(), timeout=1)
        handlers[signal.SIGTERM]()
        await asyncio.wait_for(cleaning_up.wait(), timeout=1)
        handlers[signal.SIGINT]()
        finish_cleanup.set()
        await asyncio.wait_for(task, timeout=1)
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
    assert not handlers


@pytest.mark.asyncio
async def test_capture_interruption_during_start_does_not_announce_ready(tmp_path, monkeypatch):
    entry = _entry_point(monkeypatch, *_CAPTURE_COMMAND)
    ready_file = tmp_path / "ready"
    started = asyncio.Event()
    handlers = {}
    loop = asyncio.get_running_loop()
    monkeypatch.setattr(loop, "add_signal_handler", lambda sig, callback: handlers.update({sig: callback}))
    monkeypatch.setattr(loop, "remove_signal_handler", lambda sig: handlers.pop(sig))

    async def start():
        started.set()
        await asyncio.Event().wait()

    fake = SimpleNamespace(start=start, stop=AsyncMock(), run=AsyncMock())
    monkeypatch.setattr(entry, "CaptureService", lambda _: fake)
    monkeypatch.setattr(entry, "setup_logging", lambda _: None)
    monkeypatch.setattr(entry, "load_capture_config", lambda _: None)
    task = asyncio.create_task(entry.main(config_path=tmp_path / "config", ready_file=ready_file))
    try:
        await asyncio.wait_for(started.wait(), timeout=1)
        handlers[signal.SIGTERM]()
        await asyncio.wait_for(task, timeout=1)
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
    assert not handlers
    assert not ready_file.exists()
    fake.run.assert_not_awaited()
    fake.stop.assert_awaited_once()
