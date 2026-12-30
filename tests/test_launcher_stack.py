# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for xr_ai_launcher._stack data structures and pure helpers."""
from __future__ import annotations

import asyncio
import json
import os
import sys
from unittest.mock import Mock

import pytest

import xr_ai_launcher._stack as _stack
from xr_ai_launcher import _credentials, _ownership, has_ownership_marker


def test_listener_ownership_requires_both_exact_environment_markers(tmp_path, monkeypatch):
    proc = tmp_path / "1234"
    proc.mkdir()
    monkeypatch.setattr(_ownership, "Path", lambda path: tmp_path / path.removeprefix("/proc/"))
    (proc / "cmdline").write_bytes(b"python\0TEST_MANAGED=1\0TEST_PORT=8120\0")
    assert not has_ownership_marker(1234, 8120, "TEST")
    environment = proc / "environ"
    environment.write_bytes(b"OTHER_TEST_MANAGED=1\0TEST_PORT=8120\0")
    assert not has_ownership_marker(1234, 8120, "TEST")
    environment.write_bytes(b"TEST_MANAGED=1\0TEST_PORT=8120\0")
    assert has_ownership_marker(1234, 8120, "TEST")
    assert not has_ownership_marker(1234, 812, "TEST")


@pytest.mark.parametrize("exported", [False, True])
async def test_stack_forwards_only_explicit_hf_token(tmp_path, monkeypatch, exported):
    login = tmp_path / "login"
    login.write_text("local-login")
    monkeypatch.setattr(_credentials, "_HF_TOKEN_FILE", login)
    if exported:
        monkeypatch.setenv("HF_TOKEN", "explicit")
    else:
        monkeypatch.delenv("HF_TOKEN", raising=False)
    service = """
import os, sys, time
from pathlib import Path
assert os.getenv("HF_TOKEN") == ("explicit" if sys.argv[1] == "True" else None)
Path(sys.argv[-1]).touch()
time.sleep(10)
"""
    process = _stack.Process("child", (sys.executable, "-I", "-c", service, str(exported)))
    async with asyncio.timeout(5), _stack.run_stack([process]):
        assert os.getenv("HF_TOKEN") == ("explicit" if exported else None)


@pytest.mark.parametrize("ambient_gpus", [None, "", "2,5"])
async def test_spawn_isolates_terminal_and_forwards_service_config(monkeypatch, tmp_path, ambient_gpus):
    if ambient_gpus is None:
        monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    else:
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", ambient_gpus)
    config = tmp_path / "service.yaml"
    config.write_text("cuda_visible_devices: '0'\nsetting: !service-owned value\n")
    trace = tmp_path / "child.json"
    service = """
import json
import os
import signal
import sys
from pathlib import Path

trace, config_flag, config, ready_flag, ready = sys.argv[1:]
assert (config_flag, ready_flag) == ("--config", "--ready-file")
Path(trace).write_text(json.dumps({
    "session_isolated": os.getsid(0) == os.getpid(),
    "gpus": os.environ.get("CUDA_VISIBLE_DEVICES"),
    "config": Path(config).read_text(),
}))
Path(ready).touch()
while True:
    signal.pause()
"""
    process = _stack.Process(
        "model", (sys.executable, "-I", "-c", service, str(trace)), config=config.name,
    )

    async with asyncio.timeout(5), _stack.run_stack([process], tmp_path):
        assert json.loads(trace.read_text()) == {
            "session_isolated": True,
            "gpus": ambient_gpus,
            "config": config.read_text(),
        }


async def test_reader_setup_failure_reaps_the_unregistered_child(monkeypatch, tmp_path):
    spawned = Mock()
    monkeypatch.setattr(_stack.subprocess, "Popen", Mock(return_value=spawned))
    monkeypatch.setattr(_stack.threading.Thread, "start", Mock(side_effect=RuntimeError("reader failed")))
    with pytest.raises(RuntimeError, match="reader failed"):
        _stack._spawn(_stack.Process("service", "/opt/services/bin/service"), tmp_path, tmp_path / "ready")
    spawned.kill.assert_called_once()
    spawned.wait.assert_called_once()
    spawned.stdout.close.assert_called_once()
    spawned.stderr.close.assert_called_once()


async def test_shutdown_failure_does_not_skip_peer_or_block_forever(monkeypatch, caplog):
    peer = _stack._Child(Mock(returncode=None), Mock(service="peer"), [])
    failing = _stack._Child(Mock(returncode=None), Mock(service="failing"), [])
    peer.process.poll.return_value = 0
    failing.process.poll.side_effect = OSError("poll failed")
    failing.process.terminate.side_effect = PermissionError("denied")
    failing.process.kill.side_effect = PermissionError("denied")
    monkeypatch.setattr(_stack, "_STOP_TIMEOUT", 0)
    monkeypatch.setattr(_stack, "_KILL_TIMEOUT", 0)
    async with asyncio.timeout(1):
        await _stack._shutdown([peer, failing])
    peer.process.terminate.assert_called_once()
    peer.process.kill.assert_not_called()
    failing.process.kill.assert_called_once()
    assert "[failing] poll failed" in caplog.text
    assert "[failing] still running" in caplog.text


async def test_duplicate_labels_rejected_before_spawn(monkeypatch, tmp_path):
    monkeypatch.setattr(_stack, "_spawn", lambda *_a, **_kw: pytest.fail("must reject before spawn"))
    one = _stack.Process("model", "/opt/services/bin/first")
    two = _stack.Process("model", "/opt/services/bin/second")
    with pytest.raises(ValueError, match="unique"):
        async with _stack.run_stack([one, _stack.Parallel([two])], tmp_path):
            pytest.fail("invalid stack entered")


class TestProcessDataclass:
    def test_defaults(self):
        p = _stack.Process("hub", "/opt/services/bin/device_io_hub")
        assert p.name == "hub"
        assert p.command == "/opt/services/bin/device_io_hub"
        assert p.config is None
        assert p.launch_mode == "own"
        assert p.port is None

    def test_all_fields(self):
        p = _stack.Process(
            "vlm", "/opt/services/bin/vlm_server",
            config="yaml/vlm.yaml",
            launch_mode="reuse",
            port=8100,
        )
        assert p.config == "yaml/vlm.yaml"
        assert p.launch_mode == "reuse"
        assert p.port == 8100

    def test_frozen_immutability(self):
        p = _stack.Process("hub", "/opt/services/bin/device_io_hub")
        with pytest.raises((AttributeError, TypeError)):
            p.name = "other"  # type: ignore[misc]

    def test_reuse_launch_mode(self):
        p = _stack.Process("stt", "/opt/services/bin/stt_server",
                    launch_mode="reuse")
        assert p.launch_mode == "reuse"


class TestParallelDataclass:
    def test_stores_processes_as_tuple(self):
        p1 = _stack.Process("stt", "/opt/services/bin/stt_server")
        p2 = _stack.Process("tts", "/opt/services/bin/pocket_tts_server")
        group = _stack.Parallel([p1, p2])
        assert isinstance(group.processes, tuple)
        assert group.processes == (p1, p2)

    def test_accepts_single_process(self):
        p = _stack.Process("stt", "/opt/services/bin/stt_server")
        group = _stack.Parallel([p])
        assert len(group.processes) == 1

    def test_empty_parallel_ok(self):
        group = _stack.Parallel([])
        assert group.processes == ()

    def test_frozen_immutability(self):
        group = _stack.Parallel([])
        with pytest.raises((AttributeError, TypeError)):
            group.processes = ()  # type: ignore[misc]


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
