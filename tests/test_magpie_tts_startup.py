# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise the foreground Magpie CLI and HTTP startup without model weights."""

import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import httpx
import pytest
import yaml

_MAGPIE_PROJECT = Path(__file__).resolve().parents[1] / "services" / "magpie-tts"
_TEST_ENTRYPOINT = """
import asyncio
import sys
import time
from pathlib import Path

import uvicorn

sys.path.insert(0, sys.argv.pop(1))
state = Path(sys.argv.pop(1))
from magpie_tts_server import __main__ as magpie


def load_model(backend):
    (state / "loading").touch()
    if (state / "gate-startup").exists():
        while not (state / "model-release").exists():
            time.sleep(0.01)
    backend._model = object()


magpie._TtsBackend._ensure_loaded = load_model
original_startup = uvicorn.Server.startup


async def startup(server, sockets=None):
    (state / "starting-http").touch()
    if (state / "gate-startup").exists():
        while not (state / "http-release").exists():
            await asyncio.sleep(0.01)
    await original_startup(server, sockets=sockets)


uvicorn.Server.startup = startup
magpie.run()
"""


def _command(tmp_path: Path, *args: str) -> list[str]:
    return [sys.executable, "-c", _TEST_ENTRYPOINT, str(_MAGPIE_PROJECT), str(tmp_path), *args]


def _config(tmp_path: Path, port: int) -> Path:
    config = tmp_path / "voice.yaml"
    config.write_text(yaml.safe_dump({
        "model": "fixture-model",
        "device": "cpu",
        "host": "127.0.0.1",
        "port": port,
        "model_cache": "model-cache",
    }))
    return config


def _env(tmp_path: Path) -> dict[str, str]:
    return os.environ | {"XR_AI_LOG_ROOT": str(tmp_path / "logs")}


def _wait_for_path(path: Path, proc: subprocess.Popen) -> None:
    deadline = time.monotonic() + 15
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            stdout, stderr = proc.communicate()
            pytest.fail(f"Magpie exited with {proc.returncode}: {stdout}{stderr}")
        if path.exists():
            return
        time.sleep(0.02)
    pytest.fail(f"Magpie did not create {path.name}")


def test_magpie_reserves_port_then_signals_after_http_starts(tmp_path):
    (tmp_path / "gate-startup").touch()
    with socket.create_server(("127.0.0.1", 0)) as listener:
        port = listener.getsockname()[1]
    config = _config(tmp_path, port)
    ready = tmp_path / "magpie.ready"
    proc = subprocess.Popen(
        _command(tmp_path, "--config", str(config), "--ready-file", str(ready)),
        cwd=tmp_path,
        env=_env(tmp_path),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        _wait_for_path(tmp_path / "loading", proc)
        with pytest.raises(OSError), socket.create_server(("127.0.0.1", port)):
            pytest.fail("Magpie did not reserve its port before model loading")
        assert not ready.exists()
        (tmp_path / "model-release").touch()

        _wait_for_path(tmp_path / "starting-http", proc)
        assert not ready.exists()
        (tmp_path / "http-release").touch()
        _wait_for_path(ready, proc)

        response = httpx.get(f"http://127.0.0.1:{port}/health", trust_env=False)
        assert response.status_code == 200
        assert response.json() == {"status": "ok"}
    finally:
        if proc.poll() is None:
            proc.terminate()
        try:
            proc.communicate(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.communicate(timeout=5)

    assert not ready.exists()
    with socket.create_server(("127.0.0.1", port)):
        pass


def test_magpie_fails_before_inference_when_port_is_owned(tmp_path):
    ready = tmp_path / "magpie.ready"
    with socket.create_server(("127.0.0.1", 0)) as owner:
        address = owner.getsockname()
        config = _config(tmp_path, address[1])
        proc = subprocess.run(
            _command(tmp_path, "--config", str(config), "--ready-file", str(ready)),
            cwd=tmp_path,
            env=_env(tmp_path),
            capture_output=True,
            text=True,
            timeout=15,
        )
        assert proc.returncode != 0
        assert not (tmp_path / "loading").exists()
        assert not ready.exists()
        assert f"Cannot listen on 127.0.0.1:{address[1]}" in proc.stderr
        with socket.create_connection(address, timeout=2):
            owner.settimeout(2)
            peer, _ = owner.accept()
            peer.close()
