# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for xr_ai_vllm configuration and lifecycle helpers."""
from __future__ import annotations

import os
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path
from textwrap import dedent
from unittest.mock import MagicMock, patch

import pytest

from xr_ai_vllm._config import gpu_is_dgx_spark, gpu_compute_major, parse_config_bool, setup_hf_env
from xr_ai_vllm import _pip
from xr_ai_vllm._lifecycle import _ShutdownRequest, health_ok, health_url, wait_until_healthy


class TestParseConfigBool:
    @pytest.mark.parametrize(
        ("value", "expected"),
        [
            (True, True),
            (False, False),
            ("true", True),
            ("YES", True),
            ("1", True),
            ("on", True),
            ("false", False),
            ("No", False),
            ("0", False),
            (" off ", False),
        ],
    )
    def test_accepts_booleans_and_known_strings(self, value, expected):
        assert parse_config_bool(value, "enforce_eager") is expected

    @pytest.mark.parametrize("value", ["sometimes", 0, None])
    def test_rejects_other_values(self, value):
        with pytest.raises(ValueError, match="enforce_eager"):
            parse_config_bool(value, "enforce_eager")


@pytest.mark.parametrize("selected", ["", "1", "1,0", "GPU-selected", "MIG-selected"])
def test_compute_major_queries_selected_gpu(monkeypatch, selected):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", selected)
    with patch("xr_ai_vllm._config.subprocess.check_output", return_value="12.1\n") as query:
        assert gpu_compute_major() == 12
    expected = ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader,nounits"]
    if selected:
        expected += ["--id", selected.split(",")[0]]
    assert query.call_args.args[0] == expected


def test_compute_major_failure_is_unknown():
    with patch("xr_ai_vllm._config.subprocess.check_output", side_effect=OSError("unavailable")):
        assert gpu_compute_major() == 0


@pytest.mark.parametrize(
    ("gpu_rows", "selected", "expected"),
    [
        ("0, GPU-ada, NVIDIA RTX 6000 Ada\n", "", False),
        ("0, GPU-rtx, NVIDIA RTX PRO 6000 Blackwell\n", "", False),
        ("0, GPU-ada, NVIDIA RTX 6000 Ada\n1, GPU-gb10, NVIDIA GB10\n", "1", True),
        ("0, GPU-gb10, NVIDIA DGX Spark\n", "GPU-gb10", True),
    ],
)
def test_dgx_spark_detection_uses_selected_gpu(
    monkeypatch: pytest.MonkeyPatch,
    gpu_rows: str,
    selected: str,
    expected: bool,
) -> None:
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", selected)
    monkeypatch.setattr(
        "xr_ai_vllm._config.subprocess.check_output",
        lambda *_args, **_kwargs: gpu_rows,
    )

    assert gpu_is_dgx_spark() is expected


class TestSetupHfEnv:
    _ENV_KEYS = (
        "CUDA_VISIBLE_DEVICES",
        "HF_TOKEN",
        "HF_XET_HIGH_PERFORMANCE",
        "HF_HUB_DISABLE_XET",
        "HF_HUB_ENABLE_HF_TRANSFER",
        "HF_HOME",
        "TRANSFORMERS_CACHE",
    )

    @pytest.fixture(autouse=True)
    def _guard_hf_environment(self, monkeypatch):
        # monkeypatch only restores keys that existed at setup; setup_hf_env
        # writes new ones, so pop those explicitly.
        for key in self._ENV_KEYS:
            monkeypatch.delenv(key, raising=False)
        yield
        for key in self._ENV_KEYS:
            os.environ.pop(key, None)

    @pytest.mark.parametrize(
        ("inherited", "configured", "expected"),
        [
            (None, None, None),
            ("1", None, "1"),
            ("1,0", None, "1,0"),
            ("GPU-selected", None, "GPU-selected"),
            ("1", 0, "0"),
            ("0", "1", "1"),
        ],
    )
    def test_returns_effective_device_selection(self, monkeypatch, tmp_path, inherited, configured, expected):
        if inherited is not None:
            monkeypatch.setenv("CUDA_VISIBLE_DEVICES", inherited)
        cfg = {} if configured is None else {"cuda_visible_devices": configured}

        assert setup_hf_env(cfg, tmp_path) == expected
        assert os.environ.get("CUDA_VISIBLE_DEVICES") == expected

    def test_env_token_beats_yaml_token(self, tmp_path, monkeypatch):
        monkeypatch.setenv("HF_TOKEN", "env_tok")

        setup_hf_env({"hf_token": "yaml_tok"}, tmp_path)

        assert os.environ["HF_TOKEN"] == "env_tok"

    def test_yaml_token_used_when_env_unset(self, tmp_path):
        setup_hf_env({"hf_token": "yaml_tok"}, tmp_path)

        assert os.environ["HF_TOKEN"] == "yaml_tok"

    def test_empty_env_token_falls_back_to_yaml(self, tmp_path, monkeypatch):
        monkeypatch.setenv("HF_TOKEN", "")

        setup_hf_env({"hf_token": "yaml_tok"}, tmp_path)

        assert os.environ["HF_TOKEN"] == "yaml_tok"

    def test_no_token_leaves_env_unset(self, tmp_path):
        setup_hf_env({"hf_token": ""}, tmp_path)

        assert "HF_TOKEN" not in os.environ

    def test_env_hf_home_beats_model_cache(self, tmp_path, monkeypatch):
        monkeypatch.setenv("HF_HOME", "/external/cache")

        setup_hf_env({}, tmp_path)

        assert os.environ["HF_HOME"] == "/external/cache"

    def test_preserves_legacy_transfer_opt_in(self, tmp_path, monkeypatch):
        monkeypatch.setenv("HF_HUB_ENABLE_HF_TRANSFER", "1")

        setup_hf_env({}, tmp_path)

        assert os.environ["HF_XET_HIGH_PERFORMANCE"] == "1"
        assert os.environ["HF_HUB_ENABLE_HF_TRANSFER"] == "1"
        assert os.environ["HF_HOME"] == str(tmp_path)
        assert os.environ["TRANSFORMERS_CACHE"] == str(tmp_path)

    def test_preserves_xet_high_performance_override(self, tmp_path, monkeypatch):
        monkeypatch.setenv("HF_XET_HIGH_PERFORMANCE", "0")

        setup_hf_env({}, tmp_path)

        assert os.environ["HF_XET_HIGH_PERFORMANCE"] == "0"

    def test_preserves_xet_disable_override(self, tmp_path, monkeypatch):
        monkeypatch.setenv("HF_HUB_DISABLE_XET", "1")

        setup_hf_env({}, tmp_path)

        assert os.environ["HF_HUB_DISABLE_XET"] == "1"


class TestHealthUrl:
    def test_always_probes_localhost(self):
        # The host param is intentionally ignored — always 127.0.0.1.
        assert health_url("0.0.0.0", 8100) == "http://127.0.0.1:8100/health"
        assert health_url("192.168.1.1", 9000) == "http://127.0.0.1:9000/health"


class TestHealthOk:
    def test_returns_true_on_200(self):
        mock_resp = MagicMock()
        mock_resp.__enter__ = lambda s: s
        mock_resp.__exit__ = MagicMock(return_value=False)
        mock_resp.status = 200
        with patch("xr_ai_vllm._lifecycle._HEALTH_OPENER.open", return_value=mock_resp):
            assert health_ok("http://127.0.0.1:8100/health")

    def test_returns_false_on_non_200(self):
        mock_resp = MagicMock()
        mock_resp.__enter__ = lambda s: s
        mock_resp.__exit__ = MagicMock(return_value=False)
        mock_resp.status = 503
        with patch("xr_ai_vllm._lifecycle._HEALTH_OPENER.open", return_value=mock_resp):
            assert not health_ok("http://127.0.0.1:8100/health")

    def test_returns_false_on_connection_error(self):
        with patch(
            "xr_ai_vllm._lifecycle._HEALTH_OPENER.open",
            side_effect=OSError("connection refused"),
        ):
            assert not health_ok("http://127.0.0.1:8100/health")


class TestWaitUntilHealthy:
    def test_returns_immediately_when_healthy(self):
        with patch("xr_ai_vllm._lifecycle.health_ok", return_value=True):
            wait_until_healthy(
                "http://127.0.0.1:8100/health", is_alive=lambda: True, shutdown=_ShutdownRequest(),
            )

    def test_raises_system_exit_when_process_dies(self):
        with pytest.raises(SystemExit):
            wait_until_healthy(
                "http://127.0.0.1:8100/health", is_alive=lambda: False, shutdown=_ShutdownRequest(),
            )

    def test_polls_until_healthy(self):
        with patch("xr_ai_vllm._lifecycle.health_ok", side_effect=[False, True]) as probe:
            wait_until_healthy(
                "http://127.0.0.1:8100/health",
                is_alive=lambda: True,
                shutdown=_ShutdownRequest(),
                poll_s=0,
            )
        assert probe.call_count == 2


def _wait_for_file(path: Path, process: subprocess.Popen) -> None:
    deadline = time.monotonic() + 10
    while not path.exists():
        assert process.poll() is None, f"pip service exited early with {process.returncode}"
        assert time.monotonic() < deadline, f"pip service did not create {path.name}"
        time.sleep(0.02)


@pytest.mark.parametrize("after_readiness", [False, True])
@pytest.mark.parametrize("signal_group", [False, True])
def test_pip_shutdown_reaps_isolated_group_child(tmp_path, unused_tcp_port, after_readiness, signal_group):
    child_info = tmp_path / "child"
    ready_file = tmp_path / "ready"
    child_program = dedent('''
        import os
        import signal
        import sys
        from http.server import BaseHTTPRequestHandler, HTTPServer
        from pathlib import Path

        signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
        path = Path(sys.argv[1])
        temporary = path.with_suffix(".tmp")
        temporary.write_text(f"{os.getpid()} {os.getpgrp()}")
        temporary.replace(path)

        if sys.argv[3] == "False":
            signal.pause()
        else:
            class HealthHandler(BaseHTTPRequestHandler):
                def do_GET(self):
                    self.send_response(200)
                    self.end_headers()

            HTTPServer(("127.0.0.1", int(sys.argv[2])), HealthHandler).serve_forever()
    ''')
    wrapper_program = dedent('''
        import sys
        from pathlib import Path

        from xr_ai_vllm._pip import run

        port = int(sys.argv[1])
        run(
            log_prefix="test",
            vllm_argv=[sys.executable, "-c", sys.argv[3], *sys.argv[4:]],
            host="127.0.0.1",
            port=port,
            ready_file=Path(sys.argv[2]),
        )
    ''')
    proc = subprocess.Popen(
        [
            sys.executable, "-c", wrapper_program, str(unused_tcp_port), str(ready_file),
            child_program, str(child_info), str(unused_tcp_port), str(after_readiness),
        ],
        start_new_session=True,
    )
    try:
        _wait_for_file(child_info, proc)
        child_pid, child_group = map(int, child_info.read_text().split())
        assert child_group == child_pid != proc.pid
        if after_readiness:
            _wait_for_file(ready_file, proc)

        if signal_group:
            os.killpg(proc.pid, signal.SIGTERM)
        else:
            proc.terminate()
        assert proc.wait(timeout=10) == 128 + signal.SIGTERM

        with pytest.raises(ProcessLookupError):
            os.kill(child_pid, 0)
        assert not ready_file.exists()
    finally:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.wait(timeout=5)


@pytest.mark.skipif(sys.platform != "linux", reason="Linux subreaper")
@pytest.mark.parametrize("exit_early", [False, True])
def test_pip_reaps_engine_worker_even_if_cli_exits_first(tmp_path, unused_tcp_port, exit_early):
    marker = tmp_path / "worker"
    engine = dedent("""
        import os, signal, sys
        from pathlib import Path
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        path = Path(sys.argv[1])
        tmp = path.with_suffix(".tmp")
        tmp.write_text(str(os.getpid()))
        tmp.replace(path)
        signal.pause()
    """)
    cli = dedent("""
        import signal, subprocess, sys, time
        from pathlib import Path
        if sys.argv[3] == "False":
            signal.signal(signal.SIGTERM, signal.SIG_IGN)
        subprocess.Popen([sys.executable, "-c", sys.argv[1], sys.argv[2]])
        while not Path(sys.argv[2]).exists():
            time.sleep(0.01)
        if sys.argv[3] == "True":
            sys.exit(21)
        signal.pause()
    """)
    wrapper = dedent("""
        import sys
        from xr_ai_vllm import _lifecycle, _pip
        _pip._STOP_TIMEOUT = 0.2
        try:
            _pip.run(log_prefix="test", host="127.0.0.1", port=int(sys.argv[1]),
                     ready_file=None, vllm_argv=[sys.executable, "-c", *sys.argv[2:]])
        except _lifecycle.BackendExited:
            sys.exit(21)
    """)
    proc = subprocess.Popen(
        [sys.executable, "-c", wrapper, str(unused_tcp_port), cli, engine, str(marker), str(exit_early)],
        start_new_session=True,
    )
    try:
        _wait_for_file(marker, proc)
        worker = int(marker.read_text())
        if not exit_early:
            proc.terminate()
        assert proc.wait(timeout=10) == (21 if exit_early else 128 + signal.SIGTERM)
        with pytest.raises(ProcessLookupError):
            os.kill(worker, 0)
    except BaseException:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)
        if marker.exists():
            try:
                os.kill(int(marker.read_text()), signal.SIGKILL)
            except ProcessLookupError:
                pass
        raise


def test_pip_shutdown_force_kills_and_reaps_child_ignoring_sigterm(tmp_path):
    ready = tmp_path / "ignoring-term"
    child_program = dedent('''
        import signal
        import sys
        from pathlib import Path

        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        Path(sys.argv[1]).touch()
        signal.pause()
    ''')
    with subprocess.Popen(
        [sys.executable, "-c", child_program, str(ready)], start_new_session=True,
    ) as child:
        try:
            _wait_for_file(ready, child)
            _pip._stop_child(child)
            assert child.returncode == -signal.SIGKILL
        finally:
            if child.poll() is None:
                child.kill()
            child.wait(timeout=5)


def test_pip_busy_port_refuses_to_spawn(monkeypatch, tmp_path):
    popen = MagicMock()
    monkeypatch.setattr(_pip.subprocess, "Popen", popen)
    with socket.create_server(("127.0.0.1", 0)) as listener:
        with pytest.raises(RuntimeError, match="Address already in use"):
            _pip.run(
                log_prefix="test",
                vllm_argv=["vllm", "serve", "model"],
                host="127.0.0.1",
                port=listener.getsockname()[1],
                ready_file=tmp_path / "ready",
            )
    popen.assert_not_called()


def test_pip_launch_reports_original_os_error(monkeypatch, caplog, unused_tcp_port):
    error = OSError("missing pip executable")
    monkeypatch.setattr(_pip.subprocess, "Popen", MagicMock(side_effect=error))
    with pytest.raises(OSError) as exc:
        _pip.run(
            log_prefix="test",
            vllm_argv=["vllm", "serve", "model"],
            host="127.0.0.1",
            port=unused_tcp_port,
            ready_file=None,
        )
    assert exc.value is error
    expected = str(Path(sys.executable).with_name("vllm"))
    assert _pip.subprocess.Popen.call_args.args[0] == [expected, "serve", "model"]
    assert f"could not start pip vLLM executable {expected}" in caplog.text


def test_pip_startup_exit_reports_rc_and_endpoint(caplog, unused_tcp_port):
    with pytest.raises(SystemExit, match="1"):
        _pip.run(
            log_prefix="test",
            vllm_argv=[sys.executable, "-c", "raise SystemExit(17)"],
            host="127.0.0.1",
            port=unused_tcp_port,
            ready_file=None,
        )
    assert f"127.0.0.1:{unused_tcp_port}/health" in caplog.text
    assert "rc=17" in caplog.text



def test_ready_marker_leaves_replacement_untouched(tmp_path):
    from xr_ai_vllm import _lifecycle

    path = tmp_path / "ready"
    with _lifecycle.ready_marker(path):
        assert path.exists()
        path.unlink()
        path.write_text("other service")
    assert path.read_text() == "other service"
