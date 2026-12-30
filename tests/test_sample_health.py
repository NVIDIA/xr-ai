# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Aggregate health belongs to source samples, independent of launcher internals."""

import asyncio
import json
import os
import signal
import socket
import subprocess
import sys
from http.client import HTTPConnection

import pytest
import xr_ai_launcher._stack as stack
from xr_ai_sample_helpers import readiness as health
from xr_ai_sample_helpers.readiness import serve_readiness

from _helpers_subprocess import pick_free_port


def response(port, path="/healthz", method="GET", headers=None):
    connection = HTTPConnection("127.0.0.1", port, timeout=1)
    try:
        connection.request(method, path, headers=headers or {})
        result = connection.getresponse()
        return result.status, result.getheader("Cache-Control"), result.read()
    finally:
        connection.close()


@pytest.fixture
def port(monkeypatch):
    monkeypatch.setattr(stack, "load_credentials", lambda: None)
    return pick_free_port()


async def test_ready_only_within_active_app_scope(port, caplog):
    with caplog.at_level("INFO"), serve_readiness(port) as app_ready:
        assert f"http://127.0.0.1:{port}/healthz" in caplog.text
        assert response(port)[:2] == (503, "no-store")
        assert json.loads(response(port)[2]) == {"status": "not_ready"}
        services = [stack.Process("external", "/no/such/service", launch_mode="reuse")]
        async with stack.run_stack(services), app_ready() as marker:
            assert response(port, method="HEAD")[0] == 503
            marker.touch()
            assert json.loads(response(port)[2]) == {"status": "ready"}
            for path in ("/healthz", "/healthz/", "/healthz?probe=1"):
                assert response(port, path)[:2] == (200, "no-store")
                assert response(port, path, method="HEAD") == (200, "no-store", b"")
            for host in ("attacker.example", "localhost:invalid", "user@localhost", "localhost/path"):
                assert response(port, headers={"Host": host})[0] == 400
            assert response(port, headers={"Host": "localhost"})[0] == 200
            assert response(port, "/metrics")[0] == 404
        assert not marker.parent.exists()
        assert response(port)[0] == 503
    with pytest.raises(OSError):
        response(port)


@pytest.mark.parametrize("failure", ["app", "child", "startup"])
async def test_failure_withdraws_health_before_service_cleanup(monkeypatch, port, tmp_path, failure):
    pid = tmp_path / "pid"
    command = (sys.executable, "-c", "from pathlib import Path; import os, sys, time; "
               "Path(sys.argv[1]).write_text(str(os.getpid())); Path(sys.argv[-1]).touch(); time.sleep(20)", str(pid))
    services = [stack.Process("worker", command)]
    if failure == "startup":
        services.append(stack.Process("absent", "/no/such/service"))
    expected = {"app": RuntimeError, "child": subprocess.CalledProcessError, "startup": FileNotFoundError}
    snapshots = []
    shutdown = stack._shutdown

    async def observe(children):
        try:
            snapshots.append(response(port)[0])
        finally:
            await shutdown(children)

    monkeypatch.setattr(stack, "_shutdown", observe)
    with pytest.raises(expected[failure]), serve_readiness(port) as app_ready:
        async with asyncio.timeout(5), stack.run_stack(services), app_ready() as marker:
            marker.touch()
            assert response(port)[0] == 200
            if failure == "app":
                raise RuntimeError("application failed")
            os.kill(int(pid.read_text()), signal.SIGTERM)
            await asyncio.Future()
    assert snapshots == [503]
    with pytest.raises(OSError):
        response(port)


@pytest.mark.parametrize("port_value", [0, 65536, -1, "8093", True, 8093.0])
def test_invalid_health_port_fails_before_startup(port_value):
    with pytest.raises(ValueError, match="health_port"), serve_readiness(port_value):
        pytest.fail("invalid health port")


def test_occupied_health_port_fails_before_startup():
    with socket.socket() as occupied:
        occupied.bind(("127.0.0.1", 0))
        occupied.listen()
        port = occupied.getsockname()[1]
        with pytest.raises(OSError, match=f"health_port={port}"), serve_readiness(port):
            pytest.fail("occupied health port")


async def test_disabled_health_creates_no_server_or_app_marker(monkeypatch):
    def unexpected(*args):
        pytest.fail("disabled health tried to start a listener")
    monkeypatch.setattr(health, "ThreadingHTTPServer", unexpected)
    with serve_readiness(None) as app_ready:
        async with app_ready() as marker:
            assert marker is None


def test_health_listener_bound_to_loopback_and_idle_connection_bounded(port, monkeypatch):
    server_class = health.ThreadingHTTPServer

    def create(address, handler):
        assert address == ("127.0.0.1", port)
        assert 0 < handler.timeout < float("inf")
        handler.timeout = .05
        return server_class(address, handler)

    monkeypatch.setattr(health, "ThreadingHTTPServer", create)
    with serve_readiness(port), socket.create_connection(("127.0.0.1", port), timeout=1) as client:
        client.sendall(b"GET /healthz HTTP/1.1\r\n")
        assert client.recv(1) == b""


@pytest.mark.parametrize("error", [BrokenPipeError(), ConnectionResetError(), ValueError("unexpected")])
def test_disconnected_health_client_is_quiet(port, monkeypatch, error):
    def disconnected(_self):
        raise error

    server_class = health.ThreadingHTTPServer
    servers = []

    def capture(*args):
        servers.append(server_class(*args))
        return servers[0]

    monkeypatch.setattr(health, "ThreadingHTTPServer", capture)
    with serve_readiness(port):
        handler_class = servers[0].RequestHandlerClass
        monkeypatch.setattr(health.BaseHTTPRequestHandler, "handle", disconnected)
        handler = object.__new__(handler_class)
        if isinstance(error, ConnectionError):
            handler.handle()
        else:
            with pytest.raises(ValueError, match="unexpected"):
                handler.handle()


@pytest.mark.parametrize("signum", [signal.SIGINT, signal.SIGTERM])
def test_inline_sample_finishes_cleanup_on_repeated_shutdown_signals(signum, tmp_path):
    # Use a separate interpreter so an accidentally unhandled signal cannot stop pytest.
    result = subprocess.run(
        [sys.executable, "-I", "-c", """
import asyncio, signal, sys
from pathlib import Path
from unittest.mock import patch
from xr_ai_launcher import run_with_signal_shutdown

signum = int(sys.argv[1])
repeat_handled = asyncio.Event()
add_handler = asyncio.SelectorEventLoop.add_signal_handler
calls = 0

def observe_handler(loop, registered_signal, callback, *args):
    def observed():
        global calls
        callback(*args)
        if registered_signal == signum:
            calls += 1
            if calls == 2:
                repeat_handled.set()

    add_handler(loop, registered_signal, observed)

async def main():
    try:
        signal.raise_signal(signum)
        await asyncio.Future()
    finally:
        signal.raise_signal(signum)
        await asyncio.wait_for(repeat_handled.wait(), timeout=2)
        Path("cleaned").touch()

with patch.object(asyncio.SelectorEventLoop, "add_signal_handler", observe_handler):
    run_with_signal_shutdown(main())
""", str(int(signum))],
        cwd=tmp_path, timeout=10, capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr
    assert (tmp_path / "cleaned").exists()


@pytest.mark.parametrize("order", ["signal-child", "child-signal", "timeout-child", "timeout-signal"])
def test_shutdown_withdraws_health_during_app_cleanup(tmp_path, port, order):
    result = subprocess.run([sys.executable, "-I", "-c", """
import asyncio, os, signal, subprocess, sys
from http.client import HTTPConnection
from pathlib import Path
from xr_ai_launcher import Process, run_stack
from xr_ai_launcher import _stack
from xr_ai_sample_helpers.readiness import serve_readiness
from xr_ai_launcher import run_with_signal_shutdown

# Confirm both callbacks have run before allowing cleanup to complete.
signal_delivered = asyncio.Event()
add_handler = asyncio.SelectorEventLoop.add_signal_handler

def observe_handler(loop, signum, callback, *args):
    def observed():
        callback(*args)
        signal_delivered.set()
    add_handler(loop, signum, observed)

asyncio.SelectorEventLoop.add_signal_handler = observe_handler

def health():
    conn = HTTPConnection("127.0.0.1", int(sys.argv[1]), timeout=2)
    try:
        conn.request("GET", "/healthz")
        return conn.getresponse().status
    finally:
        conn.close()

async def main():
    command = '''
import signal, sys, os
from pathlib import Path
signal.alarm(10)
signal.signal(signal.SIGUSR1, lambda *_: sys.exit(37))
Path(sys.argv[1]).write_text(str(os.getpid()))
Path(sys.argv[-1]).touch()
signal.pause()
'''
    child_delivered = asyncio.Event()
    first_exit = _stack._first_exit

    def observe(children):
        failed = first_exit(children)
        if failed is not None:
            child_delivered.set()
        return failed

    _stack._first_exit = observe
    services = [Process(name, (sys.executable, "-c", command, name)) for name in ("peer", "child")]
    with serve_readiness(int(sys.argv[1])) as ready:
        async with run_stack(services), ready() as marker:
            pid = int(Path("child").read_text())
            marker.touch()
            assert health() == 200
            def trigger(source):
                if source == "signal":
                    os.kill(os.getpid(), signal.SIGTERM)
                    return signal_delivered
                os.kill(pid, signal.SIGUSR1)
                return child_delivered

            first, second = sys.argv[2].split("-")
            try:
                if first == "timeout":
                    # Hold the timeout's cancellation open until the actual
                    # shutdown request arrives. The timeout must not eat it.
                    try:
                        async with asyncio.timeout(0):
                            try:
                                await asyncio.Future()
                            finally:
                                await trigger(second).wait()
                    except TimeoutError:
                        Path("resumed").touch()
                else:
                    trigger(first)
                    await asyncio.Future()
            finally:
                if first != "timeout":
                    await asyncio.wait_for(trigger(second).wait(), timeout=4)
                assert health() == 503
                os.kill(int(Path("peer").read_text()), 0)
                Path("cleaned").touch()

async def cli():
    try:
        await main()
    except subprocess.CalledProcessError:
        if signal_delivered.is_set():
            try:
                async with run_stack([]):
                    raise AssertionError("retry after shutdown signal")
            except asyncio.CancelledError:
                pass
        raise
    finally:
        if signal_delivered.is_set():
            # A repeated signal is still a repeat after leaving run_stack.
            signal_delivered.clear()
            os.kill(os.getpid(), signal.SIGTERM)
            await asyncio.wait_for(signal_delivered.wait(), timeout=4)
        Path("cli-cleaned").touch()

run_with_signal_shutdown(cli())
""", str(port), order], cwd=tmp_path, timeout=12, capture_output=True, text=True)
    assert result.returncode == (0 if order == "timeout-signal" else 37), result.stderr
    assert (tmp_path / "cli-cleaned").exists(), result.stderr
    assert not (tmp_path / "resumed").exists(), result.stderr
    assert (tmp_path / "cleaned").exists(), result.stderr
    for name in ("peer", "child"):
        with pytest.raises(ProcessLookupError):
            os.kill(int((tmp_path / name).read_text()), 0)


def test_inline_environment_filters_host_cudnn_before_app_import(tmp_path):
    conflict = tmp_path / "host"
    conflict.mkdir()
    (conflict / "libcudnn.so.9").touch()
    script = tmp_path / "sample.py"
    script.write_text("""
import os, sys
from xr_ai_sample_helpers.shutdown import prepare_inline_environment
prepare_inline_environment()
print(os.getpid(), os.environ["LD_LIBRARY_PATH"], sys.argv[1])
""")
    with subprocess.Popen(
        [sys.executable, "-I", str(script), "literal argument"],
        env={**os.environ, "LD_LIBRARY_PATH": os.pathsep.join([str(conflict), str(tmp_path)])},
        text=True, stdout=subprocess.PIPE,
    ) as sample:
        stdout, _ = sample.communicate(timeout=5)
        assert sample.returncode == 0
        assert stdout.strip() == f"{sample.pid} {tmp_path} literal argument"
