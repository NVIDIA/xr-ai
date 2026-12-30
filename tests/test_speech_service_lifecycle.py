# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run the foreground entry points with real sockets and lightweight model loads."""

from __future__ import annotations

import errno
import os
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

import httpx
import pytest
import yaml

from _helpers_subprocess import pick_free_port, port_is_free

_ROOT = Path(__file__).resolve().parents[1]
_BLOCKING_LOADERS = [
    ("magpie-tts", "magpie_tts_server"),
    ("speaker-stt", "speaker_stt"),
]
_SERVICES = [
    ("stt-server", "stt_server"),
    ("pocket-tts", "pocket_tts_server"),
    *_BLOCKING_LOADERS,
    ("clef-server", "clef_server"),
]

# Keep configuration, port binding, HTTP serving, and signal handling in the
# entry points. Substitute only the costly model startup.
_RUNNER = """
import asyncio
import os
import sys
import time
from contextlib import asynccontextmanager
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace

from fastapi import FastAPI

if os.environ.get("XR_AI_TEST_DUALSTACK"):
    # Some CI hosts list only the IPv4 loopback in /etc/hosts. Use real
    # listeners for both families, substituting just the hostname lookup.
    import socket
    resolve = socket.getaddrinfo

    def lookup(host, port, *args, **kwargs):
        if host == "localhost":
            return resolve("127.0.0.1", port, *args, **kwargs) + resolve("::1", port, *args, **kwargs)
        return resolve(host, port, *args, **kwargs)

    socket.getaddrinfo = lookup

name, path, started, release, *args = sys.argv[1:]
sys.path.insert(0, path)
sys.argv = [name, *args]
service = import_module(f"{name}.__main__")

def load():
    Path(started).write_text(str(os.getpid()))
    deadline = time.monotonic() + 20
    while not Path(release).exists():
        if time.monotonic() >= deadline:
            raise RuntimeError("test did not release model startup")
        time.sleep(0.01)

@asynccontextmanager
async def lifespan(app):
    await asyncio.to_thread(load)
    yield

def app(**kwargs):
    server = FastAPI(**kwargs)

    @server.get("/health")
    def health():
        return {"pid": os.getpid(), "group": os.getpgrp()}

    return server

if name == "speaker_stt":
    import_module("speaker_stt._inference")._Models = lambda cfg: load()
    service._build_app = lambda _server, _cfg: app()
    service._run()
else:
    if name == "clef_server":
        service.create_app = lambda _cfg: app(lifespan=lifespan)
    else:
        service._build_app = lambda _cfg, _cache: (
            app(), SimpleNamespace(_ensure_loaded=load, warmup=lambda: None),
        )
    service.run()
"""


def _command(service, root: Path, ready: Path, *, prefix: str = "") -> list[str]:
    project, module = service
    return [
        sys.executable,
        "-c",
        _RUNNER,
        module,
        str(_ROOT / "services" / project),
        str(root / f"{prefix}loading"),
        str(root / "release"),
        "--config",
        str(root / "service.yaml"),
        "--ready-file",
        str(ready),
    ]


def _wait_for_file(path: Path, process: subprocess.Popen[str]) -> None:
    deadline = time.monotonic() + 10
    while not path.exists():
        if process.poll() is not None:
            output, _ = process.communicate()
            pytest.fail(f"service exited with {process.returncode}\n{output}")
        if time.monotonic() >= deadline:
            pytest.fail(f"service did not create {path.name}")
        time.sleep(0.02)


def _write_config(service, root: Path, port: int, **overrides) -> None:
    project, module = service
    defaults = _ROOT / "services" / project / module / "default.yaml"
    config = yaml.safe_load(defaults.read_text())
    config.update(host="127.0.0.1", port=port, model_cache=str(root / "models"))
    config.update(overrides)
    (root / "service.yaml").write_text(yaml.safe_dump(config))


@pytest.mark.integration
@pytest.mark.parametrize("service", _SERVICES, ids=[item[1] for item in _SERVICES])
@pytest.mark.parametrize("signum", [signal.SIGTERM, signal.SIGINT])
def test_foreground_service_owns_port_and_readiness(service, signum, tmp_path, monkeypatch):
    monkeypatch.setenv("XR_AI_LOG_ROOT", str(tmp_path / "logs"))
    port = pick_free_port()
    _write_config(service, tmp_path, port)
    ready = tmp_path / "ready"
    with subprocess.Popen(
        _command(service, tmp_path, ready),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        start_new_session=True,
    ) as owner:
        try:
            _wait_for_file(tmp_path / "loading", owner)
            assert not ready.exists()
            assert not port_is_free(port)

            contender_ready = tmp_path / "contender-ready"
            contender_ready.write_text("existing owner")
            contender = subprocess.run(
                _command(service, tmp_path, contender_ready, prefix="contender-"),
                capture_output=True,
                text=True,
                timeout=5,
            )
            assert contender.returncode != 0
            assert "in use" in contender.stderr + contender.stdout
            assert not (tmp_path / "contender-loading").exists()
            assert contender_ready.read_text() == "existing owner"

            (tmp_path / "release").touch()
            _wait_for_file(ready, owner)
            with httpx.Client(trust_env=False) as client:
                response = client.get(f"http://127.0.0.1:{port}/health")
            assert response.json() == {"pid": owner.pid, "group": owner.pid}
            assert owner.poll() is None

            os.killpg(owner.pid, signum)
            output, _ = owner.communicate(timeout=5)
            assert owner.returncode == 0, output
            assert not ready.exists()
            assert port_is_free(port)
        finally:
            if owner.poll() is None:
                os.killpg(owner.pid, signal.SIGKILL)
                owner.wait(timeout=5)


@pytest.mark.integration
@pytest.mark.parametrize("service", _SERVICES[:2], ids=["stt_server", "pocket_tts_server"])
def test_startup_timeout_releases_listener(service, tmp_path, monkeypatch):
    monkeypatch.setenv("XR_AI_LOG_ROOT", str(tmp_path / "logs"))
    port = pick_free_port()
    _write_config(service, tmp_path, port, startup_timeout_s=0.2)
    ready = tmp_path / "ready"
    result = subprocess.run(
        _command(service, tmp_path, ready),
        capture_output=True,
        text=True,
        timeout=5,
    )
    assert result.returncode != 0
    assert "did not become ready within 0.2 seconds" in result.stderr
    assert not ready.exists()
    assert port_is_free(port)


@pytest.mark.integration
@pytest.mark.parametrize("service", _BLOCKING_LOADERS, ids=lambda service: service[1])
@pytest.mark.parametrize("signum", [signal.SIGTERM, signal.SIGINT])
def test_signal_during_blocked_model_load_releases_port(service, signum, tmp_path):
    port = pick_free_port()
    _write_config(service, tmp_path, port)
    ready = tmp_path / "ready"
    with subprocess.Popen(_command(service, tmp_path, ready), start_new_session=True) as owner:
        try:
            _wait_for_file(tmp_path / "loading", owner)
            owner.send_signal(signum)
            assert owner.wait(timeout=5) == -signum
            assert port_is_free(port)
            assert not ready.exists()
        finally:
            if owner.poll() is None:
                owner.kill()


def _require_ipv6_loopback():
    try:
        with socket.create_server(("::1", 0), family=socket.AF_INET6):
            pass
    except OSError:
        pytest.skip("IPv6 loopback unavailable")


@pytest.mark.integration
@pytest.mark.parametrize("service", [s for s in _SERVICES if s[1] != "speaker_stt"], ids=lambda s: s[1])
def test_hostname_serves_both_loopback_addresses(service, tmp_path, monkeypatch):
    _require_ipv6_loopback()
    monkeypatch.setenv("XR_AI_TEST_DUALSTACK", "1")
    monkeypatch.setenv("XR_AI_LOG_ROOT", str(tmp_path / "logs"))
    port = pick_free_port()
    _write_config(service, tmp_path, port, host="localhost")
    ready = tmp_path / "ready"
    with subprocess.Popen(_command(service, tmp_path, ready), start_new_session=True) as owner:
        try:
            _wait_for_file(tmp_path / "loading", owner)
            assert not ready.exists()
            (tmp_path / "release").touch()
            _wait_for_file(ready, owner)
            with httpx.Client(trust_env=False) as client:
                for host in ("127.0.0.1", "[::1]"):
                    response = client.get(f"http://{host}:{port}/health")
                    assert response.json()["pid"] == owner.pid
            owner.terminate()
            assert owner.wait(timeout=5) == 0
            assert not ready.exists()
            with socket.create_server(("::1", port), family=socket.AF_INET6), socket.create_server(("127.0.0.1", port)):
                pass
        finally:
            if owner.poll() is None:
                owner.kill()


def test_listener_conflict_releases_prior_addresses(monkeypatch):
    from _xr_ai_service_config.listeners import bind_listeners

    _require_ipv6_loopback()
    with socket.create_server(("::1", 0), family=socket.AF_INET6) as existing:
        port = existing.getsockname()[1]
        addresses = socket.getaddrinfo("127.0.0.1", port, type=socket.SOCK_STREAM)
        addresses += socket.getaddrinfo("::1", port, type=socket.SOCK_STREAM)
        monkeypatch.setattr(socket, "getaddrinfo", lambda *_a, **_kw: addresses)
        with pytest.raises(OSError, match="Cannot listen on localhost") as error, bind_listeners("localhost", port):
            pytest.fail("an occupied address must abort the entire listener set")
        assert error.value.__cause__.errno == errno.EADDRINUSE
        with socket.create_server(("127.0.0.1", port)):
            pass


def test_listener_skips_unavailable_family_and_deduplicates(monkeypatch):
    from _xr_ai_service_config.listeners import bind_listeners

    port = pick_free_port()
    ipv4 = (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", port))
    ipv6 = (socket.AF_INET6, socket.SOCK_STREAM, 6, "", ("::1", port, 0, 0))
    create = socket.create_server

    def no_ipv6(address, *, family):
        if family == socket.AF_INET6:
            raise OSError(errno.EAFNOSUPPORT, "IPv6 disabled")
        return create(address, family=family)

    monkeypatch.setattr(socket, "create_server", no_ipv6)
    monkeypatch.setattr(socket, "getaddrinfo", lambda *_a, **_kw: [ipv6, ipv4, ipv4])
    with bind_listeners("localhost", port) as listeners:
        assert [s.getsockname() for s in listeners] == [("127.0.0.1", port)]
    assert port_is_free(port)
