# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for xr_ai_launcher._stack data structures and pure helpers."""
from __future__ import annotations

import os
import signal
import socket
import subprocess
import sys
from unittest.mock import Mock
from zipfile import ZipFile

import pytest

import xr_ai_launcher._stack as _stack


@pytest.mark.integration
@pytest.mark.timeout(30)
@pytest.mark.skipif(sys.platform == "win32", reason="POSIX process groups")
@pytest.mark.parametrize("override", ["absolute", "relative"])
def test_exact_child_sync_preserves_other_running_project(tmp_path, monkeypatch, override):
    monkeypatch.setenv("UV_OFFLINE", "1")
    monkeypatch.setenv("UV_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("UV_PYTHON", sys.executable)
    monkeypatch.setenv("UV_PYTHON_DOWNLOADS", "never")
    monkeypatch.delenv("UV_CONFIG_FILE", raising=False)
    shared = str(tmp_path / "shared") if override == "absolute" else "../shared"
    monkeypatch.setenv("UV_PROJECT_ENVIRONMENT", shared)
    children = {}
    readers = {}
    ready_files = {}
    try:
        for name in ("first", "second"):
            project = tmp_path / name
            project.mkdir()
            module = f"fixture_{name}"
            info = f"{module}-1.0.dist-info"
            wheel = project / f"{module}-1.0-py3-none-any.whl"
            files = {
                f"{module}.py": (
                    "import argparse, signal, sys\nfrom pathlib import Path\n"
                    "def run():\n"
                    "    parser = argparse.ArgumentParser()\n"
                    "    parser.add_argument('--ready-file', type=Path)\n"
                    "    parser.parse_args().ready_file.write_text(sys.prefix)\n"
                    "    signal.pause()\n"
                ),
                f"{info}/METADATA": f"Metadata-Version: 2.1\nName: {module}\nVersion: 1.0\n",
                f"{info}/WHEEL": "Wheel-Version: 1.0\nRoot-Is-Purelib: true\nTag: py3-none-any\n",
                f"{info}/entry_points.txt": f"[console_scripts]\nworker = {module}:run\n",
            }
            with ZipFile(wheel, "w") as archive:
                for path, contents in files.items():
                    archive.writestr(path, contents)
                archive.writestr(f"{info}/RECORD", "".join(f"{path},,\n" for path in (*files, f"{info}/RECORD")))
            (project / "pyproject.toml").write_text(
                f'[project]\nname = "{name}"\nversion = "1.0"\nrequires-python = ">=3.11"\n'
                f'dependencies = ["{module}"]\n[tool.uv.sources]\n{module} = {{path = "{wheel.name}"}}\n'
            )
            subprocess.run(["uv", "lock", "--project", project], check=True, capture_output=True)
            ready = ready_files[name] = tmp_path / f"{name}.ready"
            child = _stack._spawn(
                _stack.Process(name, project, "worker"), tmp_path, ready,
                launched=children, output_readers=readers,
            )
            _stack._wait_ready(
                name, ready, child, ready_processes_may_exit=set(), launched=children, ready_files=ready_files,
            )
            assert ready.read_text() == str(project / ".venv")
        # Both processes remain live while the first environment is read again.
        assert all(child.poll() is None for child in children.values())
        subprocess.run(
            [tmp_path / "first/.venv/bin/python", "-I", "-c", "import fixture_first"],
            check=True, capture_output=True,
        )
        assert not (tmp_path / "shared").exists()
    finally:
        _stack._shutdown(children)
        for threads in readers.values():
            _stack._drain_output_readers(threads)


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
    launched = {}
    result = _stack._spawn(
        process,
        tmp_path,
        tmp_path / "ready",
        launched=launched,
        failure_contexts=failure_contexts,
    )

    assert result is launched["tts"]
    assert result._process is spawned
    assert popen.call_args.args[0][:5] == ["uv", "run", "--locked", "--exact", "--quiet"]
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
        launched={},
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


@pytest.mark.parametrize("reap_delay", [0.25, None], ids=["delayed", "timeout"])
def test_shutdown_escalates_all_groups_before_waiting_on_children(monkeypatch, reap_delay):
    now = 0.0
    events = []
    reap_timeouts = []
    stubborn = {"first", "second"}
    group_members = {"ordinary", *stubborn}

    class Child:
        def __init__(self, name):
            self.name = name
            self.pid = name

        def poll(self):
            # The second leader has exited, but its group still has members.
            return None if self.name in ("first", "retained") else 0

        def wait(self, timeout):
            nonlocal now
            events.append(("wait", self.name, now))
            reap_timeouts.append(timeout)
            if self.name == "first":
                if reap_delay is None:
                    now += timeout
                    raise subprocess.TimeoutExpired(self.name, timeout)
                now += reap_delay
            return 0

    def send_signal(child, sig):
        if sig != 0:
            events.append((sig, child.name, now))
        return child.name in group_members

    def advance(seconds):
        nonlocal now
        now += seconds
        group_members.discard("ordinary")

    monkeypatch.setattr(_stack.time, "monotonic", lambda: now)
    monkeypatch.setattr(_stack.time, "sleep", advance)
    monkeypatch.setattr(_stack, "_signal_group", send_signal)
    monkeypatch.setattr(_stack, "_live_groups", group_members.intersection)

    names = ("ordinary", "first", "second")
    _stack._shutdown({name: Child(name) for name in (*names, "retained")}, no_kill={"retained"})

    stop_timeout = _stack._STOP_TIMEOUT
    kill_timeout = _stack._KILL_TIMEOUT
    elapsed_reaping = kill_timeout if reap_delay is None else reap_delay
    assert events == [
        *((signal.SIGTERM, name, 0.0) for name in names),
        *((signal.SIGKILL, name, stop_timeout) for name in ("first", "second")),
        ("wait", "ordinary", stop_timeout),
        ("wait", "first", stop_timeout),
        ("wait", "second", stop_timeout + elapsed_reaping),
    ]
    assert reap_timeouts == pytest.approx([kill_timeout, kill_timeout, kill_timeout - elapsed_reaping])


@pytest.mark.integration
def test_shutdown_never_signals_group_after_losing_leader(monkeypatch):
    with subprocess.Popen([sys.executable, "-c", "pass"], start_new_session=True) as proc:
        child = _stack._Child(proc)
        assert os.waitpid(proc.pid, 0) == (proc.pid, 0)
        # The numeric PGID could now belong to a replacement group.
        killpg = Mock()
        monkeypatch.setattr(os, "killpg", killpg)
        _stack._shutdown({"worker": child})

    killpg.assert_not_called()


class _FakePopen:
    """Minimal Popen stand-in: alive (poll()->None), spawned without subprocess."""
    def __init__(self, name: str, returncode: int | None = None) -> None:
        self.name = name
        self.returncode = returncode

    def poll(self):
        return None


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
            for sig in (_stack.signal.SIGINT, _stack.signal.SIGTERM)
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
            launched,
            ready_process_may_exit=False,
            failure_contexts=None,
            output_readers=None,
        ):
            spawn_options[proc.name] = ready_process_may_exit
            if failure_contexts is not None:
                failure_contexts[proc.name] = Mock(service=proc.name)
            if output_readers is not None:
                output_readers[proc.name] = ()
            child = launched[proc.name] = _FakePopen(proc.name)
            return child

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

    def test_abort_during_startup_kills_unready_persist(
        self, stub_stack, tmp_path, monkeypatch, capsys,
    ):
        # Simulate Ctrl-C while waiting for the (persist) server to come up.
        def _boom(name, ready_file, proc, cancellation, *, ready_processes_may_exit, launched, ready_files):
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

        def _wait(group, cancellation, *, ready_processes_may_exit, launched, ready_files):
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
        def fail(name, *_args, **_kwargs):
            raise _stack._ReadinessFailure(name, -15)

        monkeypatch.setattr(_stack, "_wait_ready", fail)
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


def test_monitor_prefers_cancellation_over_same_tick_child_exit(monkeypatch):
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
            handlers[_stack.signal.SIGINT](_stack.signal.SIGINT, None)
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
