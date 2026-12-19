# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for xr_ai_launcher._stack data structures and pure helpers."""
from __future__ import annotations

import json
import os
import re
import signal
import socket
import stat
import subprocess
import sys
import tomllib
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock, call

import pytest

import xr_ai_launcher._stack as _stack
from xr_ai_launcher import configure_sample_services


_LIVEKIT = _stack.Process(
    "livekit", "../../services/livekit-server", "livekit_server",
    environment={"LIVEKIT_TEST_SETTING": "server"},
)
_FRONTEND = _stack.Process(
    "web-frontend", "../../services/web-frontend", "web_frontend", config="frontend.yaml",
    environment={"FRONTEND_TEST_SETTING": "web"},
)


@pytest.fixture
def stock_livekit_ports(monkeypatch):
    ports = {"lk_port_ws": 7880, "lk_port_tcp": 7881, "https_port": 7883}
    monkeypatch.setattr(_stack, "_sample_livekit_ports", Mock(return_value=ports))


@pytest.mark.parametrize(("settings", "message"), [
    ("[livekit", "Expected ']'"),
    ("[live-kit]", "unknown service 'live-kit'. Use [livekit] or [web-frontend]."),
    ('livekit = "yes"', "must be a table"),
    ('[livekit]\nmode = "reuse"', "must be a table"),
    ('[livekit]\nlaunch_mode = "external"', "launch_mode must be own or reuse"),
    ('[livekit]\nconfig = ""', "config must be a YAML path"),
    ('[livekit]\nconfig = false', "config must be a YAML path"),
    ('[livekit]\nconfig = "missing.yaml"', "which is not a file"),
    ('[livekit]\nlaunch_mode = "reuse"\nconfig = "livekit.yaml"', "has no effect when launch_mode is reuse"),
])
def test_sample_service_config_refuses_invalid_overrides(tmp_path, settings, message):
    config = tmp_path / "services.toml"
    config.write_text(settings)
    with pytest.raises(SystemExit, match=rf"{re.escape(str(config))}: .*{re.escape(message)}"):
        configure_sample_services([_LIVEKIT, _FRONTEND], tmp_path)


@pytest.mark.parametrize("location", ["relative", "absolute", "home"])
def test_sample_service_config_resolves_config_paths_and_keeps_other_entries(monkeypatch, tmp_path, caplog, location):
    caplog.set_level("INFO", logger="xr_ai_launcher._sample_services")
    override = tmp_path / "service.yaml"
    override.touch()
    monkeypatch.setattr(os.path, "expanduser", lambda user: str(tmp_path) if user == "~" else user)
    setting = {"relative": override.name, "absolute": str(override), "home": f"~/{override.name}"}[location]
    parallel = _stack.Parallel([_stack.Process("worker", "worker", "sample_worker")])
    processes = [_LIVEKIT, parallel, _FRONTEND]
    assert configure_sample_services(processes, tmp_path) is processes
    assert "Applying" not in caplog.text
    (tmp_path / "services.toml").write_text(
        f'[livekit]\nconfig = "{setting}"\n[web-frontend]\nlaunch_mode = "reuse"\n'
    )

    assert configure_sample_services(processes, tmp_path) == [
        replace(_LIVEKIT, config=override), parallel, replace(_FRONTEND, launch_mode="reuse"),
    ]
    assert f"Applying {tmp_path / 'services.toml'}." in caplog.text


@pytest.mark.parametrize("config", [None, "custom.yaml"])
def test_frontend_preflights_pass_only_explicit_config(monkeypatch, tmp_path, config):
    frontend = replace(_FRONTEND, config=config)
    hub = _stack.Process("hub", "hub", "device_io_hub", config="hub.yaml")
    cancellation = Mock()
    preflight = Mock(return_value="")
    monkeypatch.setattr(_stack, "_run_preflight", preflight)
    monkeypatch.setattr(_stack, "_project_command", lambda _project, command, **_: [command])

    _stack._prepare_development_tls(tmp_path, frontend, cancellation)
    _stack._sample_hub_web_port(tmp_path, hub, frontend, cancellation)
    _stack._check_frontend(tmp_path, frontend, cancellation, {})

    web_args = ["--config", str(tmp_path / config)] if config else []
    hub_args = ["--frontend-config", str(tmp_path / config)] if config else []
    assert [entry.args[0] for entry in preflight.call_args_list] == [
        ["web_frontend", *web_args, "--prepare-tls"],
        ["check_hub_web_settings", "--config", str(tmp_path / "hub.yaml"), *hub_args],
        ["web_frontend", *web_args, "--check-config"],
    ]


def test_declared_service_reuse_skips_local_checks_and_processes(monkeypatch, tmp_path):
    monkeypatch.setattr(_stack, "load_credentials", Mock())
    prepare_frontend = Mock()
    prepare_livekit = Mock()
    check_ports = Mock()
    check_hub_web = Mock()
    check_frontend = Mock()
    monkeypatch.setattr(_stack, "_prepare_development_tls", prepare_frontend)
    monkeypatch.setattr(_stack, "_prepare_livekit_tls", prepare_livekit)
    monkeypatch.setattr(_stack, "_sample_livekit_ports", check_ports)
    monkeypatch.setattr(_stack, "_sample_hub_web_port", check_hub_web)
    monkeypatch.setattr(_stack, "_check_frontend", check_frontend)
    monkeypatch.setattr(_stack, "_wait_ready", Mock())
    monkeypatch.setattr(_stack, "_shutdown", Mock())
    spawn = Mock(return_value=_FakePopen("hub"))
    monkeypatch.setattr(_stack, "_spawn", spawn)
    hub = _stack.Process("hub", "hub", "device_io_hub", config="hub.yaml")

    _stack.run_stack(
        [replace(_LIVEKIT, launch_mode="reuse"), hub, replace(_FRONTEND, launch_mode="reuse")],
        tmp_path, exit_after_ready=True,
    )

    assert [entry.args[0] for entry in spawn.call_args_list] == [hub]
    for preflight in (prepare_frontend, prepare_livekit, check_ports, check_hub_web, check_frontend):
        preflight.assert_not_called()


def test_spawn_marks_the_launcher_owned_process_group(monkeypatch, tmp_path):
    spawned = Mock()
    spawned.stdout = None
    spawned.stderr = None
    popen = Mock(return_value=spawned)
    thread = Mock()
    monkeypatch.setattr(_stack.shutil, "which", lambda _command: "/usr/bin/uv")
    monkeypatch.setattr(_stack.subprocess, "Popen", popen)
    monkeypatch.setattr(_stack.threading, "Thread", Mock(return_value=thread))

    process = _stack.Process("tts", tmp_path, "pocket_tts_server")
    failure_contexts = {}
    result = _stack._spawn(
        process,
        tmp_path,
        tmp_path / "ready",
        failure_contexts=failure_contexts,
    )

    assert result is spawned
    assert failure_contexts["tts"].service == "tts"
    kwargs = popen.call_args.kwargs
    assert kwargs["start_new_session"] is True
    assert (
        kwargs["env"][_stack._PROCESS_GROUP_OWNER_ENV]
        == "pocket_tts_server"
    )
    assert _stack._READY_PROCESS_MAY_EXIT_ENV not in kwargs["env"]

    _stack._spawn(
        process,
        tmp_path,
        tmp_path / "ready",
        ready_process_may_exit=True,
    )
    assert (
        popen.call_args.kwargs["env"][_stack._READY_PROCESS_MAY_EXIT_ENV]
        == "1"
    )


class TestProcessDataclass:
    def test_defaults(self):
        p = _stack.Process("hub", "../../services/device-io-hub", "device_io_hub")
        assert p.name == "hub"
        assert p.project == "../../services/device-io-hub"
        assert p.command == "device_io_hub"
        assert p.config is None
        assert p.gpu is None
        assert p.launch_mode == "own"
        assert p.port is None

    def test_all_fields(self):
        p = _stack.Process(
            "vlm", "../../services/vlm-server", "vlm_server",
            config="yaml/vlm.yaml",
            gpu="0",
            launch_mode="persist",
            port=8100,
        )
        assert p.config == "yaml/vlm.yaml"
        assert p.gpu == "0"
        assert p.launch_mode == "persist"
        assert p.port == 8100

    def test_frozen_immutability(self):
        p = _stack.Process("hub", "../../services/device-io-hub", "device_io_hub")
        with pytest.raises((AttributeError, TypeError)):
            p.name = "other"  # type: ignore[misc]

    def test_reuse_launch_mode(self):
        p = _stack.Process("stt", "../../services/stt-server", "stt_server",
                    launch_mode="reuse")
        assert p.launch_mode == "reuse"


class TestParallelDataclass:
    def test_stores_processes_as_tuple(self):
        p1 = _stack.Process("stt", "../../services/stt-server", "stt_server")
        p2 = _stack.Process("tts", "../../services/pocket-tts", "pocket_tts_server")
        group = _stack.Parallel([p1, p2])
        assert isinstance(group.processes, tuple)
        assert group.processes == (p1, p2)

    def test_accepts_single_process(self):
        p = _stack.Process("stt", "../../services/stt-server", "stt_server")
        group = _stack.Parallel([p])
        assert len(group.processes) == 1

    def test_empty_parallel_ok(self):
        group = _stack.Parallel([])
        assert group.processes == ()

    def test_frozen_immutability(self):
        group = _stack.Parallel([])
        with pytest.raises((AttributeError, TypeError)):
            group.processes = ()  # type: ignore[misc]


@pytest.mark.parametrize("reap_delay", [0.25, None])
def test_shutdown_escalates_all_children_with_shared_budgets(monkeypatch, reap_delay):
    now = 0.0
    signals = []
    waits = []
    events = []

    class Child:
        def __init__(self, name, exit_at=None):
            self.name = name
            self.exit_at = exit_at
            self.reaped = False

        def poll(self):
            if self.exit_at is not None and now >= self.exit_at:
                self.reaped = True
                return 0
            return None

        def wait(self, timeout):
            nonlocal now
            waits.append((self.name, now, timeout))
            events.append(("wait", self.name))
            if self.exit_at is not None and self.exit_at <= now + timeout:
                now = max(now, self.exit_at)
                self.reaped = True
                return 0
            now += timeout
            raise subprocess.TimeoutExpired(self.name, timeout)

    def send_signal(child, sig):
        signals.append((child.name, sig, now))
        if sig == signal.SIGKILL:
            events.append(("kill", child.name))
            if reap_delay is not None:
                child.exit_at = now + reap_delay

    children = {"ordinary": Child("ordinary", exit_at=1.0)}
    children.update({name: Child(name) for name in ("first", "second", "third", "retained")})
    children["exited"] = Child("exited", exit_at=0.0)
    monkeypatch.setattr(_stack.time, "monotonic", lambda: now)
    monkeypatch.setattr(_stack, "_killpg", send_signal)

    _stack._shutdown(children, no_kill={"retained"})

    assert signals == [
        (name, sig, when)
        for sig, when, names in (
            (signal.SIGTERM, 0.0, ("ordinary", "first", "second", "third")),
            (signal.SIGKILL, _stack._STOP_TIMEOUT, ("first", "second", "third")),
        )
        for name in names
    ]
    assert events[:6] == [
        ("wait", "ordinary"), ("wait", "first"),
        ("kill", "first"), ("kill", "second"), ("kill", "third"),
        ("wait", "first"),
    ]
    assert children["ordinary"].reaped
    assert not children["retained"].reaped
    assert not any(name == "retained" for name, _, _ in waits)
    assert waits[:2] == [
        ("ordinary", 0.0, _stack._STOP_TIMEOUT),
        ("first", 1.0, _stack._STOP_TIMEOUT - 1.0),
    ]
    assert now == _stack._STOP_TIMEOUT + (reap_delay if reap_delay is not None else _stack._KILL_TIMEOUT)
    assert all(children[name].reaped == (reap_delay is not None) for name in ("first", "second", "third"))


class _FakePopen:
    """Minimal Popen stand-in: alive (poll()->None), spawned without subprocess."""
    def __init__(self, name: str, returncode: int | None = None) -> None:
        self.name = name
        self.returncode = returncode

    def poll(self):
        return None


@pytest.mark.parametrize(("uv_path", "output", "port"), [
    ("/usr/bin/uv", "8096", 8096),
    ("/usr/bin/uv", "", None),
    (None, "8096", 8096),
])
def test_hub_web_preflight_passes_both_configs(monkeypatch, tmp_path, caplog, uv_path, output, port):
    caplog.set_level("INFO", logger=_stack.__name__)
    hub = _stack.Process("hub", "hub", "device_io_hub", config="hub.yaml")
    frontend = _stack.Process("web-frontend", "frontend", "web_frontend", config="frontend.yaml")
    cancellation = Mock()
    preflight = Mock(return_value=output)
    monkeypatch.setattr(_stack.shutil, "which", lambda _command: uv_path)
    monkeypatch.setattr(_stack, "_run_preflight", preflight)

    assert _stack._sample_hub_web_port(tmp_path, hub, frontend, cancellation) == port

    assert str(tmp_path / "hub.yaml") in caplog.text
    assert str(tmp_path / "frontend.yaml") in caplog.text
    argv, process, checked_cancellation = preflight.call_args.args
    assert (process, checked_cancellation) == (hub, cancellation)
    assert argv[-4:] == [
        "--config", str(tmp_path / "hub.yaml"), "--frontend-config", str(tmp_path / "frontend.yaml"),
    ]
    if uv_path:
        project = Path(__file__).resolve().parents[1] / "utils/xr-ai-dev-tls/pyproject.toml"
        scripts = tomllib.loads(project.read_text())["project"]["scripts"]
        assert argv[:-5] == ["uv", "run", "--quiet", "--project", str(tmp_path / "hub")]
        assert scripts[argv[-5]] == "xr_ai_dev_tls.__main__:run"
    else:
        assert argv[:-4] == [sys.executable, "-m", "xr_ai_dev_tls"]


@pytest.mark.parametrize(("parallel", "use_tls"), [(False, True), (True, True), (False, False)])
def test_stock_sample_prepares_tls_then_starts_livekit_hub_and_frontend(
    monkeypatch, tmp_path, parallel, use_tls, stock_livekit_ports,
):
    monkeypatch.setattr(_stack, "_LOCAL_LIVEKIT_LOCK", tmp_path / "livekit.lock")
    monkeypatch.setattr(_stack.socket, "create_connection", Mock(side_effect=ConnectionRefusedError))
    monkeypatch.setattr(_stack, "load_credentials", Mock())
    monkeypatch.setattr(_stack, "_monitor", Mock(return_value=None))
    monkeypatch.setenv("LIVEKIT_API_KEY", "devkey")
    monkeypatch.setenv("LIVEKIT_API_SECRET", "secret")
    events = []
    specs = []
    monkeypatch.setattr(_stack, "_sample_hub_web_port", Mock(return_value=None))
    check_listener = Mock()
    monkeypatch.setattr(_stack, "_check_frontend", check_listener)

    tls_paths = tuple(str(tmp_path / name) for name in ("web-server.crt", "web-server.key", "root-ca.crt"))

    def prepare_tls(command, **kwargs):
        assert command == [
            "uv", "run", "--quiet", "--project", str((tmp_path / "../../services/web-frontend").resolve()),
            "web_frontend", "--config", str(tmp_path / "frontend.yaml"), "--prepare-tls",
        ]
        assert kwargs["start_new_session"]
        assert "XR_AI_TEST_HUB_SETTING" not in kwargs["env"]
        events.append("prepare TLS")
        process = Mock(returncode=0)
        process.communicate.return_value = (json.dumps(tls_paths) if use_tls else "", None)
        return process

    monkeypatch.setattr(_stack.shutil, "which", lambda _name: "/usr/bin/uv")
    monkeypatch.setattr(_stack.subprocess, "Popen", prepare_tls)

    def spawn(process, *_args, **_kwargs):
        if process.command in {"device_io_hub", "livekit_server"}:
            assert not {"LIVEKIT_API_KEY", "LIVEKIT_API_SECRET"} & _stack._child_environment(process).keys()
        specs.append(process)
        events.append(f"start {process.name}")
        return _FakePopen(process.name)

    def ready(name, *_args, **_kwargs):
        events.append(f"ready {name}")

    def shutdown(processes, **_kwargs):
        events.append(f"stop {', '.join(processes)}")

    monkeypatch.setattr(_stack, "_spawn", spawn)
    monkeypatch.setattr(_stack, "_wait_ready", ready)
    monkeypatch.setattr(_stack, "_shutdown", shutdown)
    hub = _stack.Process(
        "hub", "hub", "device_io_hub", config="yaml/device_io_hub.yaml",
        environment={"XR_AI_TEST_HUB_SETTING": "hub-only"},
    )
    worker = _stack.Process("worker", "worker", "worker")

    def parallel_ready(group, *_args, **_kwargs):
        for name, *_rest in group:
            ready(name)

    monkeypatch.setattr(_stack, "_wait_ready_parallel", parallel_ready)
    processes = (
        [_stack.Parallel([_LIVEKIT]), _stack.Parallel([hub, worker]), _stack.Parallel([_FRONTEND])]
        if parallel else [_LIVEKIT, hub, worker, _FRONTEND]
    )

    _stack.run_stack(processes, tmp_path)
    check_listener.assert_called_once()
    assert check_listener.call_args.args[3] == {
        7880: "LiveKit signaling", 7881: "LiveKit WebRTC TCP fallback",
        7883: "the LiveKit token and signaling endpoint",
    }

    child_order = (
        ["start hub", "start worker", "ready hub", "ready worker"] if parallel
        else ["start hub", "ready hub", "start worker", "ready worker"]
    )
    assert events == [
        "prepare TLS", "start livekit", "ready livekit", *child_order, "start web-frontend", "ready web-frontend",
        "stop hub, worker, web-frontend", "stop livekit",
    ]
    livekit, launched_hub, launched_worker, frontend = specs
    assert frontend.command == "web_frontend"
    assert frontend.config == "frontend.yaml"
    assert livekit.config == _LIVEKIT.config
    shared_environment = {"_XR_AI_PREPARED_DEV_TLS": json.dumps(tls_paths)} if use_tls else {}
    assert frontend.environment == {**_FRONTEND.environment, **shared_environment}
    assert launched_hub.environment == {**hub.environment, **shared_environment}
    assert livekit.environment == {**_LIVEKIT.environment, **shared_environment}
    assert not launched_worker.environment
    assert hub.environment == {"XR_AI_TEST_HUB_SETTING": "hub-only"}


def test_prepare_livekit_tls_invokes_preflight(monkeypatch, tmp_path):
    command = ["uv", "run", "--module", "xr_ai_dev_tls"]
    monkeypatch.setattr(_stack, "_project_command", Mock(return_value=command))
    paths = '["/leaf", "/key", "/root"]'
    preflight = Mock(return_value=paths)
    monkeypatch.setattr(_stack, "_run_preflight", preflight)

    with _stack._Cancellation() as cancellation:
        assert _stack._prepare_livekit_tls(tmp_path, _LIVEKIT, cancellation) == {"_XR_AI_PREPARED_DEV_TLS": paths}

    _stack._project_command.assert_called_once_with(
        (tmp_path / _LIVEKIT.project).resolve(), "check_hub_web_settings", module="xr_ai_dev_tls",
    )
    assert preflight.call_args.args[0] == [*command, "--prepare-tls"]


@pytest.mark.parametrize("development_tls", [False, True])
def test_livekit_port_preflight_passes_tls_setting(monkeypatch, tmp_path, development_tls):
    monkeypatch.setattr(_stack, "_project_command", Mock(return_value=["uv", "run", "livekit_server"]))
    ports = {"lk_port_ws": 7880, "lk_port_tcp": 7881, "https_port": 7883}
    preflight = Mock(return_value=json.dumps(ports))
    monkeypatch.setattr(_stack, "_run_preflight", preflight)
    hub = _stack.Process("hub", "hub", "device_io_hub", config="hub.yaml")

    with _stack._Cancellation() as cancellation:
        assert _stack._sample_livekit_ports(
            tmp_path, hub, _LIVEKIT, cancellation, development_tls=development_tls,
        ) == ports

    _stack._project_command.assert_called_once_with(
        (tmp_path / _LIVEKIT.project).resolve(), "livekit_server",
    )
    command = preflight.call_args.args[0]
    assert "--check-stack" in command
    assert ("--development-tls" in command) == development_tls
    assert command[-2:] == ["--hub-config", str(tmp_path / "hub.yaml")]
    assert "--config" not in command


@pytest.mark.parametrize(("frontend", "development_tls", "reuse_livekit", "config", "mode", "https_port", "names"), [
    pytest.param(False, True, False, "hub.yaml", "own", 7883, ("livekit", "hub"), id="no-frontend"),
    pytest.param(False, True, False, None, "reuse", 7883, ("livekit",), id="reuse-hub"),
    pytest.param(False, True, False, None, "own", 7883, None, id="https-hub-needs-yaml"),
    pytest.param(False, True, False, None, "own", 8783, None, id="custom-https-port-hub-needs-yaml"),
    pytest.param(False, True, True, "hub.yaml", "own", 7883, ("hub",), id="reuse-livekit-no-frontend"),
    pytest.param(True, True, True, "hub.yaml", "own", 7883, ("hub", "web-frontend"), id="reuse-livekit-with-frontend"),
    pytest.param(True, False, False, None, "own", 7883, ("livekit", "hub", "web-frontend"), id="http-hub-defaults"),
])
def test_local_livekit_prepares_tls_and_checks_reused_server(
    monkeypatch, tmp_path, stock_livekit_ports,
    frontend, development_tls, reuse_livekit, config, mode, https_port, names,
):
    monkeypatch.setattr(_stack, "_LOCAL_LIVEKIT_LOCK", tmp_path / "livekit.lock")
    _stack._sample_livekit_ports.return_value["https_port"] = https_port
    probe = Mock(return_value=Mock()) if reuse_livekit else Mock(side_effect=ConnectionRefusedError)
    monkeypatch.setattr(_stack.socket, "create_connection", probe)
    monkeypatch.setattr(_stack, "load_credentials", Mock())
    prepared_tls_paths = '["/leaf", "/key", "/root"]'
    tls = {"_XR_AI_PREPARED_DEV_TLS": prepared_tls_paths} if development_tls else {}
    prepare_livekit = Mock(return_value=tls)
    prepare_frontend = Mock(return_value=tls)
    monkeypatch.setattr(_stack, "_prepare_livekit_tls", prepare_livekit)
    monkeypatch.setattr(_stack, "_prepare_development_tls", prepare_frontend)
    monkeypatch.setattr(_stack, "_sample_hub_web_port", Mock(return_value=None))
    monkeypatch.setattr(_stack, "_check_frontend", Mock())
    verify_https = Mock()
    monkeypatch.setattr(_stack, "_require_reused_livekit_https", verify_https)
    monkeypatch.setattr(_stack, "_wait_ready", Mock())
    monkeypatch.setattr(_stack, "_shutdown", Mock())
    spawn = Mock(side_effect=lambda process, *_args, **_kwargs: _FakePopen(process.name))
    monkeypatch.setattr(_stack, "_spawn", spawn)
    hub = _stack.Process("hub", "hub", "device_io_hub", config=config, launch_mode=mode)
    processes = [_LIVEKIT, hub]
    if frontend:
        processes.append(_FRONTEND)
    if names is None:
        with pytest.raises(SystemExit) as caught:
            _stack.run_stack(processes, tmp_path, exit_after_ready=True)
        message = str(caught.value)
        assert "default http://127.0.0.1:7883/token" in message
        assert f"HTTPS on port {https_port}" in message
        assert f"lk_token_url: https://127.0.0.1:{https_port}/token" in message
        spawn.assert_not_called()
    else:
        _stack.run_stack(processes, tmp_path, exit_after_ready=True)
        expected = {process.name: {**process.environment, **tls} for process in processes}
        children = [call.args[0] for call in spawn.call_args_list]
        assert [(p.name, p.environment) for p in children] == [(name, expected[name]) for name in names]

    assert prepare_frontend.call_count == int(frontend)
    assert prepare_livekit.call_count == int(not frontend)
    assert _stack._sample_livekit_ports.call_args.kwargs == {"development_tls": development_tls}
    if reuse_livekit:
        verify_https.assert_called_once_with(prepared_tls_paths)
    else:
        verify_https.assert_not_called()


@pytest.mark.parametrize("mode", ["own", "reuse"])
def test_frontend_without_livekit_reserves_only_declared_services(monkeypatch, tmp_path, mode):
    monkeypatch.setattr(_stack, "_LOCAL_LIVEKIT_LOCK", tmp_path / "livekit.lock")
    monkeypatch.setattr(_stack.socket, "create_connection", Mock(side_effect=ConnectionRefusedError))
    monkeypatch.setattr(_stack, "load_credentials", Mock())
    monkeypatch.setattr(_stack, "_prepare_development_tls", Mock(return_value={
        "_XR_AI_PREPARED_DEV_TLS": '["/leaf", "/key", "/root"]',
    }))
    monkeypatch.setattr(_stack, "_wait_ready", Mock())
    monkeypatch.setattr(_stack, "_shutdown", Mock())
    monkeypatch.setattr(_stack, "_sample_hub_web_port", Mock(return_value=8096))
    check_listener = Mock()
    monkeypatch.setattr(_stack, "_check_frontend", check_listener)
    monkeypatch.delenv("NV_DEVICE_PROFILE", raising=False)
    spawned = {}

    def spawn(process, *_args, **_kwargs):
        spawned[process.name] = process
        return _FakePopen(process.name)

    monkeypatch.setattr(_stack, "_spawn", spawn)
    hub = _stack.Process("hub", "hub", "device_io_hub", config="hub.yaml")
    cloudxr = _stack.Process("cloudxr", "cloudxr", "cloudxr_runtime", config="cloudxr.yaml", launch_mode=mode)
    _stack.run_stack(
        [hub, cloudxr, _FRONTEND], tmp_path, exit_after_ready=True,
    )
    flag = "XR_AI_CLOUDXR_EXTERNAL_WEB_SIGNALING"
    assert not spawned["hub"].environment
    frontend = spawned["web-frontend"]
    assert flag not in frontend.environment
    assert check_listener.call_args.args[1] == frontend
    reserved = check_listener.call_args.args[3]
    assert (49100 in reserved) is (mode == "own")
    assert 7880 not in reserved
    assert "livekit" not in spawned
    assert not (tmp_path / "livekit.lock").exists()
    _stack.socket.create_connection.assert_not_called()
    assert reserved[8096] == (
        f"the DeviceIOHub web server in {tmp_path / 'hub.yaml'}. "
        "To keep the hub page, set web-frontend.launch_mode to reuse in the sample's services.toml. "
        "To use the frontend, set enable_web_server: false in the hub YAML."
    )
    if mode == "own":
        assert spawned["cloudxr"] == cloudxr
    else:
        assert "cloudxr" not in spawned


def test_livekit_preflight_defaults_match_the_two_services(tmp_path):
    from device_io_hub.transport.livekit.config import LiveKitConnectorConfig
    from livekit_server.config import LiveKitServerConfig
    from livekit_server._preflight import livekit_ports

    hub = LiveKitConnectorConfig()
    livekit = LiveKitServerConfig("test-key", "test-secret")
    assert (
        _stack._STOCK_LIVEKIT_SIGNALING, _stack._STOCK_LIVEKIT_HTTPS,
    ) == (livekit.lk_port_ws, livekit.https_port)
    livekit_yaml = tmp_path / "livekit.yaml"
    hub_yaml = tmp_path / "hub.yaml"
    actual_ports = {
        key: getattr(livekit, key) for key in ("lk_port_ws", "lk_port_tcp", "https_port")
    }
    livekit_yaml.write_text(json.dumps({
        **actual_ports, "room_name": livekit.room_name,
    }))

    hub_yaml.write_text("{}")
    assert livekit_ports(hub_yaml, livekit_yaml) == actual_ports

    hub_yaml.write_text(json.dumps({
        key: getattr(hub, key) for key in ("lk_internal_url", "lk_token_url", "room_name")
    }))
    assert livekit_ports(hub_yaml, None) == actual_ports


@pytest.mark.parametrize(("hub_yaml", "message"), [
    (
        "lk_internal_url: ws://lk.example:7880\n",
        "lk_internal_url must be ws://127.0.0.1:7880 or ws://localhost:7880",
    ),
    (
        "lk_token_url: https://issuer.example/token\n",
        "lk_token_url must be http://127.0.0.1:7883/token or http://localhost:7883/token",
    ),
    ("room_name: other-room\n", "room_name 'other-room' must match room_name 'xr-room'"),
])
def test_livekit_settings_mismatch_stops_before_spawn(monkeypatch, tmp_path, capfd, hub_yaml, message):
    monkeypatch.setattr(_stack, "_LOCAL_LIVEKIT_LOCK", tmp_path / "livekit.lock")
    monkeypatch.setattr(_stack, "load_credentials", Mock())
    monkeypatch.setattr(_stack, "_project_command", lambda *_args, **_kwargs: [sys.executable, "-m", "livekit_server"])
    monkeypatch.setattr(_stack, "_prepare_development_tls", Mock(return_value={}))
    spawn = Mock()
    monkeypatch.setattr(_stack, "_spawn", spawn)
    (tmp_path / "hub.yaml").write_text(hub_yaml)
    (tmp_path / "livekit.yaml").write_text("{}")
    hub = _stack.Process("hub", "hub", "device_io_hub", config="hub.yaml")
    livekit = replace(_LIVEKIT, config="livekit.yaml")
    with pytest.raises(SystemExit, match="Could not check sample LiveKit settings"):
        _stack.run_stack([livekit, hub, _FRONTEND], tmp_path)
    spawn.assert_not_called()
    assert message in capfd.readouterr().err


@pytest.mark.parametrize(("hub_url", "development_tls", "certificate", "host", "error"), [
    ("https://127.0.0.1:7883/token", False, False, "127.0.0.1", "must be http://127.0.0.1:7883"),
    ("http://127.0.0.1:7883/token", True, False, "127.0.0.1", "must be https://127.0.0.1:7883"),
    (None, True, False, "127.0.0.1", "must be https://127.0.0.1:7883"),
    ("http://127.0.0.1:7883/token", False, True, "127.0.0.1", "must be https://127.0.0.1:7883"),
    ("https://127.0.0.1:7883/token", False, True, "192.0.2.4", "https_host must include loopback"),
    ("https://127.0.0.1:7883/token", False, True, "0.0.0.0", None),
])
def test_token_url_matches_livekit_listener(tmp_path, hub_url, development_tls, certificate, host, error):
    from livekit_server._preflight import livekit_ports

    server = tmp_path / "livekit.yaml"
    hub = tmp_path / "hub.yaml"
    settings = {"https_host": host}
    if certificate:
        settings.update(cert_file="leaf.crt", key_file="leaf.key")
    server.write_text(json.dumps(settings))
    hub.write_text(json.dumps({"lk_token_url": hub_url} if hub_url else {}))
    if error is None:
        assert livekit_ports(hub, server, development_tls=development_tls)["https_port"] == 7883
    else:
        with pytest.raises(ValueError, match=re.escape(error)):
            livekit_ports(hub, server, development_tls=development_tls)


@pytest.mark.parametrize(("contents", "message"), [
    ("[", "invalid YAML"),
    ("https_port: 0", "https_port must be a port"),
])
def test_livekit_preflight_reports_errors_in_server_config(tmp_path, contents, message):
    from livekit_server._preflight import livekit_ports

    config = tmp_path / "livekit.yaml"
    config.write_text(contents)
    with pytest.raises(ValueError, match=rf"{re.escape(str(config))}: {message}"):
        livekit_ports(None, config)


def test_livekit_preflight_reads_default_ports_through_the_loader(monkeypatch, tmp_path):
    import livekit_server.config
    from livekit_server._preflight import livekit_ports

    default = tmp_path / "default.yaml"
    default.write_text("lk_port_ws: 9880\n")
    monkeypatch.setattr(livekit_server.config, "_DEFAULT_CONFIG", default)
    assert livekit_ports(None, None)["lk_port_ws"] == 9880


def test_custom_livekit_locks_and_reserves_configured_ports(monkeypatch, tmp_path):
    lock = tmp_path / "livekit.lock"
    monkeypatch.setattr(_stack, "_LOCAL_LIVEKIT_LOCK", lock)
    probe = Mock()
    monkeypatch.setattr(_stack.socket, "create_connection", probe)
    monkeypatch.setattr(_stack, "_project_command", lambda *_args, **_kwargs: [sys.executable, "-m", "livekit_server"])
    monkeypatch.setattr(_stack, "_prepare_development_tls", Mock(return_value={}))
    monkeypatch.setattr(_stack, "_sample_hub_web_port", Mock(return_value=None))
    monkeypatch.setattr(_stack, "_check_frontend", Mock())
    monkeypatch.setattr(_stack, "_wait_ready", Mock())
    monkeypatch.setattr(_stack, "_shutdown", Mock())
    spawn = Mock(side_effect=lambda process, *_args, **_kwargs: _FakePopen(process.name))
    monkeypatch.setattr(_stack, "_spawn", spawn)
    (tmp_path / "livekit.yaml").write_text(
        "lk_port_ws: 8780\nlk_port_tcp: 8781\nhttps_port: 8783\n",
    )
    (tmp_path / "hub.yaml").write_text(
        "lk_internal_url: ws://127.0.0.1:8780\nlk_token_url: http://127.0.0.1:8783/token\n",
    )
    hub = _stack.Process("hub", "hub", "device_io_hub", config="hub.yaml")
    _stack.run_stack([replace(_LIVEKIT, config="livekit.yaml"), hub, _FRONTEND], tmp_path, exit_after_ready=True)

    assert lock.exists()
    probe.assert_not_called()
    assert _stack._check_frontend.call_args.args[3] == {
        8780: "LiveKit signaling", 8781: "LiveKit WebRTC TCP fallback",
        8783: "the LiveKit token and signaling endpoint",
    }


@pytest.mark.parametrize("reject", [False, True])
def test_reused_livekit_checks_https_with_the_development_ca(monkeypatch, reject):
    import ssl
    from unittest.mock import MagicMock

    context = MagicMock()
    create_context = Mock(return_value=context)
    monkeypatch.setattr(ssl, "create_default_context", create_context)
    socket_context = MagicMock()
    connect = Mock(return_value=socket_context)
    monkeypatch.setattr(_stack.socket, "create_connection", connect)
    if reject:
        context.wrap_socket.side_effect = ssl.SSLCertVerificationError("wrong issuer")
        with pytest.raises(SystemExit, match="127.0.0.1:7883.*wrong issuer"):
            _stack._require_reused_livekit_https('["/leaf", "/key", "/root"]')
    else:
        _stack._require_reused_livekit_https('["/leaf", "/key", "/root"]')
    create_context.assert_called_once_with(cafile="/root")
    assert context.minimum_version == ssl.TLSVersion.TLSv1_2
    connect.assert_called_once_with(("127.0.0.1", 7883), timeout=2)
    context.wrap_socket.assert_called_once_with(socket_context.__enter__.return_value, server_hostname="127.0.0.1")


def test_child_environment_uses_only_the_launchers_explicit_sample_settings(monkeypatch):
    sample_settings = {
        "XR_AI_CLOUDXR_EXTERNAL_WEB_SIGNALING": "1",
        "_XR_AI_PREPARED_DEV_TLS": '["/leaf", "/key", "/root"]',
    }
    for name in sample_settings:
        monkeypatch.setenv(name, "unrelated-shell-value")
    monkeypatch.setenv("KEEP_ME", "1")
    process = _stack.Process("hub", "hub", "device_io_hub")
    inherited = _stack._child_environment(process)
    assert not sample_settings.keys() & inherited.keys()
    assert inherited["KEEP_ME"] == "1"
    sample = replace(process, environment=sample_settings)
    environment = _stack._child_environment(sample)
    assert {name: environment[name] for name in sample_settings} == sample_settings


@pytest.mark.parametrize("status", [0, 1])
def test_launcher_runs_sample_listener_preflight_with_its_config_and_environment(monkeypatch, tmp_path, status):
    child = Mock(returncode=status)
    child.communicate.return_value = ("", None)
    popen = Mock(return_value=child)
    monkeypatch.setattr(_stack.subprocess, "Popen", popen)
    command = Mock(return_value=["uv", "run", "web_frontend"])
    monkeypatch.setattr(_stack, "_project_command", command)
    frontend = _stack.Process("web-frontend", "frontend", "web_frontend", config="frontend.yaml")
    cancellation = Mock()
    if status:
        message = r"The web frontend check failed \(status 1\); see the message above"
        with pytest.raises(SystemExit, match=message):
            _stack._check_frontend(tmp_path, frontend, cancellation, {7883: "LiveKit HTTPS"})
    else:
        _stack._check_frontend(tmp_path, frontend, cancellation, {7883: "LiveKit HTTPS"})
    command.assert_called_once_with(tmp_path / "frontend", "web_frontend")
    assert popen.call_args.args[0][-5:] == [
        "--config", str(tmp_path / "frontend.yaml"), "--check-config", "--reserved-port", "7883=LiveKit HTTPS",
    ]
    if status == 0:
        _stack._check_frontend(tmp_path, frontend, cancellation, {})
        assert popen.call_args.args[0][-3:] == ["--config", str(tmp_path / "frontend.yaml"), "--check-config"]


def test_sample_listener_preflight_failure_spawns_no_children(monkeypatch, tmp_path, stock_livekit_ports):
    failure = "listener port already in use"
    monkeypatch.setattr(_stack, "_LOCAL_LIVEKIT_LOCK", tmp_path / "livekit.lock")
    monkeypatch.setattr(_stack.socket, "create_connection", Mock(side_effect=ConnectionRefusedError))
    monkeypatch.setattr(_stack, "load_credentials", Mock())
    monkeypatch.setattr(_stack, "_prepare_development_tls", Mock(return_value={
        "_XR_AI_PREPARED_DEV_TLS": '["/leaf", "/key", "/root"]',
    }))
    monkeypatch.setattr(_stack, "_sample_hub_web_port", Mock(return_value=None))
    monkeypatch.setattr(_stack, "_check_frontend", Mock(side_effect=SystemExit(failure)))
    spawn = Mock()
    monkeypatch.setattr(_stack, "_spawn", spawn)
    hub = _stack.Process("hub", "hub", "device_io_hub", config="hub.yaml")
    with pytest.raises(SystemExit, match=failure):
        _stack.run_stack([_LIVEKIT, hub, _FRONTEND], tmp_path)
    spawn.assert_not_called()


def test_failed_development_tls_preflight_starts_no_children(monkeypatch, tmp_path, stock_livekit_ports):
    monkeypatch.setattr(_stack, "_LOCAL_LIVEKIT_LOCK", tmp_path / "livekit.lock")
    monkeypatch.setattr(_stack.socket, "create_connection", Mock(side_effect=ConnectionRefusedError))
    monkeypatch.setattr(_stack, "load_credentials", Mock())
    preflight = Mock(returncode=1)
    preflight.communicate.return_value = ("", None)
    monkeypatch.setattr(_stack.subprocess, "Popen", Mock(return_value=preflight))
    spawn = Mock()
    monkeypatch.setattr(_stack, "_spawn", spawn)
    hub = _stack.Process("hub", "hub", "device_io_hub", config="yaml/device_io_hub.yaml")

    monkeypatch.setattr(_stack, "_sample_hub_web_port", Mock(return_value=None))
    with pytest.raises(SystemExit, match="Could not prepare development TLS via services/web-frontend"):
        _stack.run_stack([_LIVEKIT, hub, _FRONTEND], tmp_path)

    spawn.assert_not_called()


@pytest.mark.parametrize("signum", [signal.SIGINT, signal.SIGTERM])
@pytest.mark.parametrize("child_exits", [False, True])
def test_interrupted_development_tls_preflight_preserves_exit_status(monkeypatch, tmp_path, signum, child_exits):
    preflight = Mock(returncode=1)
    shutdown = Mock()
    monkeypatch.setattr(_stack.subprocess, "Popen", Mock(return_value=preflight))
    monkeypatch.setattr(_stack, "_shutdown", shutdown)

    def interrupt(*, timeout):
        if preflight.communicate.call_count > 1:
            raise AssertionError("polled the preflight again after cancellation")
        signal.raise_signal(signum)
        if child_exits:
            return "", None
        raise subprocess.TimeoutExpired("check_hub_web_settings", timeout)

    preflight.communicate.side_effect = interrupt
    with _stack._Cancellation() as cancellation:
        with pytest.raises(SystemExit) as caught:
            frontend = _stack.Process("web-frontend", "frontend", "web_frontend", config="frontend.yaml")
            _stack._prepare_development_tls(tmp_path, frontend, cancellation)

    assert caught.value.code == 128 + signum
    shutdown.assert_called_once_with({"development TLS certificate": preflight})
    preflight.stdout.close.assert_called_once()


def test_local_livekit_probe_reuses_listener_with_an_issuer(monkeypatch):
    connection = Mock()
    probe = Mock(return_value=connection)
    monkeypatch.setattr(_stack.socket, "create_connection", probe)

    assert _stack._reuse_local_livekit() is True
    assert probe.call_args_list == [
        call(("127.0.0.1", 7880), timeout=0.25),
        call(("127.0.0.1", 7883), timeout=0.25),
    ]
    assert connection.close.call_count == 2


def test_local_livekit_reports_missing_issuer_before_starting_hub(monkeypatch, tmp_path):
    monkeypatch.setattr(_stack, "_LOCAL_LIVEKIT_LOCK", tmp_path / "livekit.lock")
    connection = Mock()
    probe = Mock(side_effect=[connection, ConnectionRefusedError])
    monkeypatch.setattr(_stack.socket, "create_connection", probe)

    with pytest.raises(SystemExit, match="7880.*7883") as caught:
        _stack._reuse_local_livekit()

    assert (
        "For your own deployment, set livekit.launch_mode to reuse in the sample's services.toml "
        "and set lk_internal_url and lk_token_url in the hub YAML."
    ) in str(caught.value)
    assert "docker stop xr-ai-livekit-server" in str(caught.value)
    connection.close.assert_called_once()


def test_local_livekit_lock_permission_error_names_file_and_owner(monkeypatch, tmp_path):
    path = tmp_path / "livekit.lock"
    path.touch()
    monkeypatch.setattr(_stack, "_LOCAL_LIVEKIT_LOCK", path)
    error = PermissionError(13, "Permission denied")
    open_file = Mock(side_effect=[FileExistsError, error])
    monkeypatch.setattr(_stack.os, "open", open_file)
    probe = Mock()
    monkeypatch.setattr(_stack.socket, "create_connection", probe)

    with pytest.raises(SystemExit, match="Cannot open local LiveKit launch lock") as caught:
        with _stack._local_livekit_lock(True):
            pytest.fail("entered without acquiring the lock")

    assert str(path) in str(caught.value)
    assert f"owner: UID {path.stat().st_uid}" in str(caught.value)
    flags = os.O_RDONLY | os.O_NOFOLLOW
    assert open_file.call_args_list == [
        call(path, flags | os.O_CREAT | os.O_EXCL, 0o644),
        call(path, flags),
    ]
    probe.assert_not_called()


def test_local_livekit_lock_is_readable_under_restrictive_umask(tmp_path):
    path = tmp_path / "livekit.lock"
    old_umask = os.umask(0o077)
    try:
        fd = _stack._open_local_livekit_lock(path)
    finally:
        os.umask(old_umask)

    try:
        assert stat.S_IMODE(os.fstat(fd).st_mode) == 0o644
    finally:
        os.close(fd)


def test_local_livekit_launch_lock_prevents_competing_sample_starts(monkeypatch, tmp_path):
    monkeypatch.setattr(_stack, "_LOCAL_LIVEKIT_LOCK", tmp_path / "livekit.lock")
    health = Mock()
    probe = Mock()
    monkeypatch.setattr(_stack, "stack_health", health)
    monkeypatch.setattr(_stack, "load_credentials", Mock())
    monkeypatch.setattr(_stack, "_reuse_local_livekit", probe)
    with _stack._local_livekit_lock(True):
        with pytest.raises(SystemExit, match="already holds the local LiveKit launch lock") as caught:
            _stack.run_stack([_LIVEKIT], tmp_path, health_port=8700)

    assert "Stop it with Ctrl-C and retry." in str(caught.value)
    assert f"fuser -v {_stack._LOCAL_LIVEKIT_LOCK}" in str(caught.value)
    health.assert_not_called()
    probe.assert_not_called()


class TestRunStackShutdownContract:
    """run_stack abort vs clean-exit shutdown semantics.

    Hermetic: no real subprocess, no docker, no credential I/O. We monkeypatch
    _spawn, _wait_ready*, _shutdown, and load_credentials so only the
    abort/clean-exit branch logic is exercised.
    """

    @pytest.fixture()
    def stub_stack(self, monkeypatch, tmp_path):
        original_handlers = {
            sig: _stack.signal.getsignal(sig)
            for sig in (_stack.signal.SIGINT, _stack.signal.SIGTERM, _stack.signal.SIGHUP)
        }
        # load_credentials reads real ~/.config/~/.cache — neutralize it.
        monkeypatch.setattr(_stack, "load_credentials", lambda: None)
        calls: dict[str, object] = {}
        spawn_options: dict[str, bool] = {}

        def _fake_spawn(
            proc,
            base,
            ready_file,
            *,
            ready_process_may_exit=False,
            failure_contexts=None,
            output_readers=None,
        ):
            spawn_options[proc.name] = ready_process_may_exit
            if failure_contexts is not None:
                failure_contexts[proc.name] = Mock(service=proc.name)
            if output_readers is not None:
                output_readers[proc.name] = ()
            return _FakePopen(proc.name)

        monkeypatch.setattr(_stack, "_spawn", _fake_spawn)
        monkeypatch.setattr(_stack, "_print_ready_banner", lambda names: None)
        calls["spawn_options"] = spawn_options

        def _spy_shutdown(procs, no_kill=None):
            calls["procs"] = procs
            calls["no_kill"] = no_kill

        monkeypatch.setattr(_stack, "_shutdown", _spy_shutdown)
        yield calls
        assert {
            sig: _stack.signal.getsignal(sig) for sig in original_handlers
        } == original_handlers

    def test_livekit_runtime_exit_stops_the_hub_before_reaping_livekit(
        self, stub_stack, tmp_path, monkeypatch, stock_livekit_ports,
    ):
        local = _stack.Process("livekit", "livekit", "livekit_server")
        monkeypatch.setattr(_stack, "_LOCAL_LIVEKIT_LOCK", tmp_path / "livekit.lock")
        monkeypatch.setattr(_stack.socket, "create_connection", Mock(side_effect=ConnectionRefusedError))
        monkeypatch.setattr(_stack, "_wait_ready", Mock())
        monkeypatch.setattr(_stack, "_prepare_livekit_tls", Mock(return_value={"_XR_AI_PREPARED_DEV_TLS": "tls"}))
        monkeypatch.setattr(_stack, "_emit_failure_summary", Mock())
        shutdowns = []
        monkeypatch.setattr(_stack, "_shutdown", lambda procs, **_kwargs: shutdowns.append(tuple(procs)))

        def monitor(launched, _cancellation):
            livekit = launched[local.name]
            livekit.returncode = 7
            return local.name, livekit

        monkeypatch.setattr(_stack, "_monitor", monitor)
        hub = _stack.Process("hub", "hub", "device_io_hub", config="hub.yaml")
        with pytest.raises(SystemExit) as caught:
            _stack.run_stack([local, hub], tmp_path)

        assert caught.value.code == 7
        assert shutdowns == [("hub",), ("livekit",)]

    def test_abort_during_startup_kills_unready_persist(
        self, stub_stack, tmp_path, monkeypatch, capsys,
    ):
        # Simulate Ctrl-C while waiting for the (persist) server to come up.
        def _boom(name, ready_file, proc, cancellation, *, ready_processes_may_exit, launched):
            raise KeyboardInterrupt

        monkeypatch.setattr(_stack, "_wait_ready", _boom)

        processes = [_stack.Process("vlm", "../../vlm", "vlm_server",
                             launch_mode="persist", port=8100)]

        with pytest.raises(SystemExit) as excinfo:
            _stack.run_stack(processes, tmp_path)

        assert excinfo.value.code == 130
        # Persistent processes that have not reached readiness are cleaned up.
        assert stub_stack["no_kill"] == set()
        assert "vlm" in stub_stack["procs"]
        assert stub_stack["spawn_options"] == {"vlm": False}
        assert "Process failure:" not in capsys.readouterr().err

    @pytest.mark.parametrize("parallel", [False, True])
    def test_spawn_failure_preserves_ready_persist(
        self, stub_stack, tmp_path, monkeypatch, parallel,
    ):
        spawn = _stack._spawn

        def _spawn(proc, base, ready_file, **kwargs):
            if proc.name == "later":
                raise OSError("could not spawn later service")
            child = spawn(proc, base, ready_file, **kwargs)
            if proc.name != "pending":
                ready_file.touch()
            return child

        monkeypatch.setattr(_stack, "_spawn", _spawn)
        ready = [
            _stack.Process("llm", ".", "llm", launch_mode="persist"),
            _stack.Process("vlm", ".", "vlm", launch_mode="persist"),
            _stack.Process("owned", ".", "owned"),
        ]
        pending = _stack.Process("pending", ".", "pending", launch_mode="persist")
        later = _stack.Process("later", ".", "later")
        processes = (
            [_stack.Parallel([*ready, pending, later])] if parallel
            else [*ready, _stack.Parallel([pending, later])]
        )
        with pytest.raises(OSError, match="could not spawn later service"):
            _stack.run_stack(processes, tmp_path, exit_after_ready=True)
        assert stub_stack["no_kill"] == {"llm", "vlm"}
        assert set(stub_stack["procs"]) == {"llm", "vlm", "owned", "pending"}

    def test_clean_exit_after_ready_keeps_persist_alive(
        self, stub_stack, tmp_path, monkeypatch, capsys,
    ):
        # Ready file appears immediately; no interruption.
        monkeypatch.setattr(_stack, "_wait_ready", lambda *args, **kwargs: None)

        processes = [
            _stack.Process(
                "vlm",
                "../../vlm",
                "vlm_server",
                launch_mode="persist",
                port=8100,
            ),
            _stack.Process("worker", "../../worker", "worker"),
        ]

        # exit_after_ready returns normally (no SystemExit) after readiness.
        _stack.run_stack(processes, tmp_path, exit_after_ready=True)

        # Clean exit preserves the persist set so the container outlives us.
        assert stub_stack["no_kill"] == {"vlm"}
        assert stub_stack["spawn_options"] == {"vlm": True, "worker": False}
        assert "Process failure:" not in capsys.readouterr().err

    def test_leaves_hugging_face_policy_to_model_services(
        self, stub_stack, tmp_path, monkeypatch,
    ):
        # Stacks that own no model must not probe the Hub or change the
        # Hugging Face environment their children inherit.
        monkeypatch.setattr(_stack, "_wait_ready", lambda *args, **kwargs: None)
        connect = Mock(side_effect=AssertionError("run_stack opened a socket"))
        monkeypatch.setattr(socket, "create_connection", connect)
        monkeypatch.setattr(socket.socket, "connect", connect)

        def hf_environment() -> dict[str, str]:
            return {
                key: value
                for key, value in os.environ.items()
                if key.startswith(("HF_", "HUGGINGFACE_", "TRANSFORMERS_"))
            }

        before = hf_environment()
        _stack.run_stack(
            [_stack.Process("worker", "../../worker", "worker")],
            tmp_path,
            exit_after_ready=True,
        )

        assert hf_environment() == before
        connect.assert_not_called()

    def test_parallel_exit_after_ready_allows_only_persist_zero_exit(
        self, stub_stack, tmp_path, monkeypatch,
    ):
        allowed_exits = []

        def _wait(group, cancellation, *, ready_processes_may_exit, launched):
            allowed_exits.append(ready_processes_may_exit)

        monkeypatch.setattr(_stack, "_wait_ready_parallel", _wait)
        monkeypatch.setattr(_stack, "_wait_ready", lambda *args, **kwargs: None)

        _stack.run_stack(
            [
                _stack.Process("llm", ".", "llm", launch_mode="persist"),
                _stack.Parallel(
                    [
                        _stack.Process(
                            "vlm",
                            "../../vlm",
                            "vlm_server",
                            launch_mode="persist",
                        ),
                        _stack.Process("worker", "../../worker", "worker"),
                    ]
                )
            ],
            tmp_path,
            exit_after_ready=True,
        )

        assert allowed_exits == [{"llm", "vlm"}]
        assert stub_stack["spawn_options"] == {"llm": True, "vlm": True, "worker": False}

    def test_runtime_summary_interrupt_preserves_exit_and_persist_ownership(
        self, stub_stack, tmp_path, monkeypatch,
    ):
        monkeypatch.setattr(_stack, "_wait_ready", lambda *args, **kwargs: None)

        def _monitor(procs, cancellation):
            proc = procs["vlm"]
            proc.returncode = 7
            return "vlm", proc

        monkeypatch.setattr(_stack, "_monitor", _monitor)
        monkeypatch.setattr(
            _stack,
            "emit_failure_summary",
            Mock(side_effect=KeyboardInterrupt),
        )

        with pytest.raises(SystemExit) as excinfo:
            _stack.run_stack(
                [
                    _stack.Process(
                        "vlm",
                        "../../vlm",
                        "vlm_server",
                        launch_mode="persist",
                    )
                ],
                tmp_path,
            )

        assert excinfo.value.code == 7
        assert stub_stack["no_kill"] == {"vlm"}

    def test_unexpected_zero_runtime_exit_is_failure(
        self, stub_stack, tmp_path, monkeypatch,
    ):
        monkeypatch.setattr(_stack, "_wait_ready", lambda *args, **kwargs: None)

        def _monitor(procs, cancellation):
            proc = procs["worker"]
            proc.returncode = 0
            return "worker", proc

        monkeypatch.setattr(_stack, "_monitor", _monitor)
        monkeypatch.setattr(
            _stack,
            "emit_failure_summary",
            Mock(side_effect=RuntimeError("summary failed")),
        )
        monkeypatch.setattr(
            _stack.log,
            "debug",
            Mock(side_effect=RuntimeError("logging failed")),
        )

        with pytest.raises(SystemExit) as excinfo:
            _stack.run_stack(
                [_stack.Process("worker", "../../worker", "worker")],
                tmp_path,
            )

        assert excinfo.value.code == 1

    def test_readiness_summary_interrupt_preserves_signal_exit(
        self, stub_stack, tmp_path, monkeypatch,
    ):
        monkeypatch.setattr(
            _stack,
            "_wait_ready",
            lambda name, rf, proc, cancellation, *, ready_processes_may_exit, launched: (_ for _ in ()).throw(
                _stack._ReadinessFailure(name, -15)
            ),
        )
        monkeypatch.setattr(
            _stack,
            "emit_failure_summary",
            Mock(side_effect=KeyboardInterrupt),
        )

        with pytest.raises(SystemExit) as excinfo:
            _stack.run_stack(
                [
                    _stack.Process(
                        "vlm",
                        "../../vlm",
                        "vlm_server",
                        launch_mode="persist",
                    )
                ],
                tmp_path,
            )

        assert excinfo.value.code == 143
        assert stub_stack["no_kill"] == set()


def test_cancellation_preserves_ignored_sighup():
    old_handler = signal.signal(signal.SIGHUP, signal.SIG_IGN)
    try:
        with _stack._Cancellation() as cancellation:
            signal.raise_signal(signal.SIGHUP)
            assert cancellation.signum is None
        assert signal.getsignal(signal.SIGHUP) == signal.SIG_IGN
    finally:
        signal.signal(signal.SIGHUP, old_handler)


@pytest.mark.parametrize("signum", [signal.SIGINT, signal.SIGTERM, signal.SIGHUP])
def test_monitor_prefers_cancellation_over_same_tick_child_exit(monkeypatch, signum):
    handlers = {}
    monkeypatch.setattr(_stack.signal, "getsignal", lambda _sig: None)
    monkeypatch.setattr(
        _stack.signal,
        "signal",
        lambda sig, handler: handlers.__setitem__(sig, handler),
    )

    class _ExitedDuringSignal:
        returncode = 9

        def poll(self):
            handlers[signum](signum, None)
            return self.returncode

    with _stack._Cancellation() as cancellation:
        assert _stack._monitor({"worker": _ExitedDuringSignal()}, cancellation) is None


class TestStripConflictingCudnn:
    """LD_LIBRARY_PATH sanitization so a host cuDNN can't shadow the venv one."""

    def _make_cudnn_dir(self, tmp_path, name):
        d = tmp_path / name
        d.mkdir()
        (d / "libcudnn.so.9").touch()
        return str(d)

    def test_none_and_empty_pass_through(self):
        assert _stack._strip_conflicting_cudnn(None) == (None, [])
        assert _stack._strip_conflicting_cudnn("") == ("", [])

    def test_no_cudnn_dirs_unchanged(self, tmp_path):
        plain = tmp_path / "plain"
        plain.mkdir()
        value = os.pathsep.join([str(plain), "/usr/lib"])
        assert _stack._strip_conflicting_cudnn(value) == (value, [])

    def test_drops_only_the_cudnn_dir(self, tmp_path):
        cudnn = self._make_cudnn_dir(tmp_path, "cudnn")
        keep = tmp_path / "keep"
        keep.mkdir()
        value = os.pathsep.join([cudnn, str(keep)])
        cleaned, dropped = _stack._strip_conflicting_cudnn(value)
        assert cleaned == str(keep)
        assert dropped == [cudnn]

    def test_returns_none_when_only_cudnn_dir(self, tmp_path):
        cudnn = self._make_cudnn_dir(tmp_path, "cudnn")
        cleaned, dropped = _stack._strip_conflicting_cudnn(cudnn)
        assert cleaned is None
        assert dropped == [cudnn]

    def test_preserves_empty_cwd_entry(self, tmp_path):
        cudnn = self._make_cudnn_dir(tmp_path, "cudnn")
        # Leading "" => current-directory entry; must survive untouched.
        value = os.pathsep.join(["", cudnn, "/usr/lib"])
        cleaned, dropped = _stack._strip_conflicting_cudnn(value)
        assert cleaned == os.pathsep.join(["", "/usr/lib"])
        assert dropped == [cudnn]

    def test_matches_versioned_soname(self, tmp_path):
        # glob libcudnn.so* must catch libcudnn.so.9.13.1 etc.
        d = tmp_path / "lib"
        d.mkdir()
        (d / "libcudnn.so.9.13.1").touch()
        cleaned, dropped = _stack._strip_conflicting_cudnn(str(d))
        assert cleaned is None
        assert dropped == [str(d)]
