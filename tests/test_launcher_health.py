# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Live process-health reporting for applications using run_stack."""

import json
import os
import signal
import socket
from http.client import HTTPConnection
from unittest.mock import Mock

import pytest
import xr_ai_launcher._health as health
import xr_ai_launcher._stack as stack


def response(port, path="/healthz", method="GET", headers=None):
    connection = HTTPConnection("127.0.0.1", port, timeout=1)
    try:
        connection.request(method, path, headers=headers or {})
        result = connection.getresponse()
        return result.status, result.getheader("Cache-Control"), result.read()
    finally:
        connection.close()


@pytest.fixture
def listener(monkeypatch):
    servers = []
    original = health.ThreadingHTTPServer

    def create(address, handler):
        server = original(address, handler)
        servers.append(server)
        return server

    monkeypatch.setattr(health, "ThreadingHTTPServer", create)
    return servers


def test_health_is_live_and_bound_to_loopback(listener):
    process = Mock()
    process.poll.return_value = None
    with health.stack_health({"worker": process}, 0, ("model",)) as initialized:
        address, port = listener[0].server_address
        assert address == "127.0.0.1"
        assert response(port)[:2] == (503, "no-store")
        assert json.loads(response(port)[2]) == {
            "status": "not_ready", "processes": {"worker": "running"}, "unchecked_reuse": ["model"],
        }
        initialized.set()
        assert response(port)[:2] == (200, "no-store")
        assert json.loads(response(port)[2])["status"] == "ready"
        process.poll.return_value = 1
        assert response(port)[0] == 503
        assert json.loads(response(port)[2])["processes"] == {"worker": "exited"}
        assert response(port, "/metrics")[0] == 404
        initialized.clear()
        assert response(port)[0] == 503
    with pytest.raises(OSError):
        response(port)


def test_disabled_health_does_not_open_listener(listener):
    with health.stack_health({}, None) as initialized:
        initialized.set()
    assert listener == []


@pytest.fixture
def foreground(monkeypatch):
    monkeypatch.setattr(stack, "load_credentials", lambda: None)
    process = Mock()
    process.poll.return_value = None
    def register(proc, *_args, launched, **_kwargs):
        launched[proc.name] = process
        return process

    spawn = Mock(side_effect=register)
    monkeypatch.setattr(stack, "_spawn", spawn)
    monkeypatch.setattr(stack, "_print_ready_banner", lambda *_args: None)
    monkeypatch.setattr(stack, "_wait_ready", Mock(side_effect=AssertionError("unexpected startup")))
    return spawn, process


@pytest.mark.parametrize("stop", ["exit", "signal"])
def test_stack_exposes_startup_ready_failure_and_shutdown_states(foreground, monkeypatch, tmp_path, listener, stop):
    # Use an OS-assigned port while exercising the actual run_stack integration.
    original = stack.stack_health

    def bind(processes, port, unchecked_reuse):
        assert port == 8093
        assert unchecked_reuse == ("model",)
        return original(processes, 0, unchecked_reuse)

    monkeypatch.setattr(stack, "stack_health", bind)
    spawn, process = foreground

    def status():
        return response(listener[0].server_address[1])[0]

    def wait_ready(*_args, ready_processes_may_exit, launched, ready_files):
        assert status() == 503

    def monitor(_processes, cancellation):
        assert status() == 200
        if stop == "signal":
            cancellation._request(stack.signal.SIGTERM, None)
        else:
            process.poll.return_value = 1
            assert status() == 503

    def shutdown(*_args, **_kwargs):
        process.poll.return_value = None
        assert status() == 503

    monkeypatch.setattr(stack, "_wait_ready", wait_ready)
    monkeypatch.setattr(stack, "_monitor", monitor)
    monkeypatch.setattr(stack, "_shutdown", shutdown)
    stack.run_stack([stack.Process("model", ".", "model", launch_mode="reuse"),
                     stack.Process("worker", ".", "worker")], tmp_path, health_port=8093)
    spawn.assert_called_once()
    with pytest.raises(OSError):
        response(listener[0].server_address[1])


@pytest.mark.parametrize("port", [0, 65536, -1, "8093", True, 8093.0])
@pytest.mark.parametrize("exit_after_ready", [False, True])
def test_invalid_health_port_fails_before_spawn(foreground, tmp_path, port, exit_after_ready):
    with pytest.raises(ValueError, match="health_port"):
        stack.run_stack([stack.Process("worker", ".", "worker")], tmp_path,
                        exit_after_ready=exit_after_ready, health_port=port)
    foreground[0].assert_not_called()


def test_startup_failure_closes_health_listener(foreground, monkeypatch, tmp_path, listener):
    original = stack.stack_health

    def bind(processes, port, unchecked_reuse):
        assert port == 8093
        return original(processes, 0, unchecked_reuse)

    monkeypatch.setattr(stack, "stack_health", bind)

    def fail(*_args, ready_processes_may_exit, launched, ready_files):
        raise KeyboardInterrupt

    monkeypatch.setattr(stack, "_wait_ready", fail)
    monkeypatch.setattr(stack, "_shutdown", lambda *_args, **_kwargs: None)
    with pytest.raises(SystemExit) as failure:
        stack.run_stack([stack.Process("worker", ".", "worker")], tmp_path, health_port=8093)
    assert failure.value.code == 130
    with pytest.raises(OSError):
        response(listener[0].server_address[1])


def test_occupied_health_port_fails_before_spawn(foreground, tmp_path):
    with socket.socket() as occupied:
        occupied.bind(("127.0.0.1", 0))
        occupied.listen()
        port = occupied.getsockname()[1]
        with pytest.raises(OSError, match=f"health_port={port}"):
            stack.run_stack([stack.Process("worker", ".", "worker")], tmp_path, health_port=port)
    foreground[0].assert_not_called()


def test_exit_after_ready_does_not_start_health(foreground, monkeypatch, tmp_path, listener):
    monkeypatch.setattr(stack, "_wait_ready", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(stack, "_shutdown", lambda *_args, **_kwargs: None)
    stack.run_stack([stack.Process("model", ".", "model", launch_mode="persist")],
                    tmp_path, exit_after_ready=True, health_port=8093)
    assert listener == []


def test_idle_health_connection_is_bounded(listener):
    with health.stack_health({}, 0):
        server = listener[0]
        assert server.RequestHandlerClass.timeout == 2.0
        server.RequestHandlerClass.timeout = 0.05
        with socket.create_connection(server.server_address, timeout=1) as client:
            client.sendall(b"GET /healthz HTTP/1.1\r\n")
            assert client.recv(1) == b""


@pytest.mark.parametrize("error", [BrokenPipeError(), ConnectionResetError(), ValueError("unexpected")])
def test_disconnected_health_client_is_quiet(listener, monkeypatch, error):
    def disconnected(_self):
        raise error

    with health.stack_health({}, 0):
        monkeypatch.setattr(health.BaseHTTPRequestHandler, "handle", disconnected)
        handler = object.__new__(listener[0].RequestHandlerClass)
        if isinstance(error, ConnectionError):
            handler.handle()
        else:
            with pytest.raises(ValueError, match="unexpected"):
                handler.handle()


def test_health_routes_head_and_host_validation(listener, caplog):
    with caplog.at_level("INFO"), health.stack_health({}, 0) as initialized:
        port = listener[0].server_address[1]
        assert f"http://127.0.0.1:{port}/healthz" in caplog.text
        initialized.set()
        for path in ("/healthz", "/healthz/", "/healthz?probe=1"):
            assert response(port, path)[0] == 200
            assert response(port, path, method="HEAD") == (200, "no-store", b"")
        for host in ("attacker.example", "localhost:invalid", "user@localhost", "localhost/path"):
            assert response(port, headers={"Host": host})[0] == 400
        assert response(port, headers={"Host": "localhost"})[0] == 200
        initialized.clear()
        assert response(port, method="HEAD")[0] == 503


@pytest.mark.parametrize("sig", [stack.signal.SIGINT, stack.signal.SIGTERM])
def test_monitor_returns_on_signal(monkeypatch, sig):
    handlers = {}
    monkeypatch.setattr(stack.signal, "getsignal", lambda _sig: None)
    monkeypatch.setattr(stack.signal, "signal", lambda number, handler: handlers.__setitem__(number, handler))
    process = Mock()
    process.poll.return_value = None

    def interrupt(_seconds):
        handlers[sig](sig, None)

    monkeypatch.setattr(stack.time, "sleep", interrupt)
    with stack._Cancellation() as cancellation:
        assert stack._monitor({"worker": process}, cancellation) is None
        assert cancellation.signum == sig


def test_stack_health_is_disabled_by_default(foreground, monkeypatch, tmp_path, listener):
    monkeypatch.setattr(stack, "_wait_ready", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(stack, "_monitor", lambda *_args: None)
    monkeypatch.setattr(stack, "_shutdown", lambda *_args, **_kwargs: None)
    stack.run_stack([stack.Process("worker", ".", "worker")], tmp_path)
    assert listener == []


@pytest.mark.integration
def test_health_exit_observation_keeps_group_leader_waitable(monkeypatch, tmp_path, listener):
    (tmp_path / "health_worker.py").write_text("""
import signal
import sys
from pathlib import Path

def stop(*_):
    raise SystemExit(7)

signal.signal(signal.SIGUSR1, stop)
signal.alarm(5)
Path(sys.argv[sys.argv.index('--ready-file') + 1]).touch()
while True:
    signal.pause()
""")
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))
    monkeypatch.setattr(stack.shutil, "which", lambda _: None)
    monkeypatch.setattr(stack, "load_credentials", lambda: None)
    original_health = stack.stack_health
    monkeypatch.setattr(stack, "stack_health", lambda procs, _port, reuse: original_health(procs, 0, reuse))
    original_monitor = stack._monitor
    original_signal_group = stack._signal_group
    term_targets = []

    def observe_exit(procs, cancellation):
        child = procs["worker"]
        port = listener[0].server_address[1]
        assert response(port)[0] == 200
        os.kill(child.pid, signal.SIGUSR1)
        assert os.waitid(os.P_PID, child.pid, os.WEXITED | os.WNOWAIT).si_status == 7
        status, _, body = response(port)
        assert status == 503
        assert json.loads(body)["processes"] == {"worker": "exited"}
        return original_monitor(procs, cancellation)

    def signal_group(child, signum):
        if signum == signal.SIGTERM:
            term_targets.append(child.pid)
            assert os.waitid(os.P_PID, child.pid, os.WEXITED | os.WNOWAIT).si_status == 7
        return original_signal_group(child, signum)

    monkeypatch.setattr(stack, "_monitor", observe_exit)
    monkeypatch.setattr(stack, "_signal_group", signal_group)
    with pytest.raises(SystemExit) as excinfo:
        stack.run_stack([stack.Process("worker", ".", "health_worker")], tmp_path, health_port=8093)
    assert excinfo.value.code == 7
    assert len(term_targets) == 1
    with pytest.raises(ChildProcessError):
        os.waitid(os.P_PID, term_targets[0], os.WEXITED | os.WNOHANG | os.WNOWAIT)
