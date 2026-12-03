# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise native-service supervision with a real, lightweight fixture executable.

The fixture speaks readiness HTTP but does not run speech inference. Model and
transport integration are separately checked against the installed C++ runtime.
"""
from __future__ import annotations

import importlib.util
import json
import os
import socket
import subprocess
import sys
import textwrap
import time
from contextlib import contextmanager
from pathlib import Path

import pytest
import yaml

_ROOT = Path(__file__).resolve().parents[1]
_SERVICE = _ROOT / "services/nemo-speech-cpp/nemo_speech_cpp_server/__main__.py"
_spec = importlib.util.spec_from_file_location("nemo_cpp_service", _SERVICE)
_service = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_service)


@pytest.fixture
def native(tmp_path):
    binary = tmp_path / "nemo-speech"
    binary.write_text(f"#!{sys.executable}\n" + textwrap.dedent('''\
        import json, os, sys
        from pathlib import Path
        from http.server import BaseHTTPRequestHandler, HTTPServer
        import yaml
        mode = os.environ.get("FAKE_NATIVE_MODE", "ready")
        if "--version" in sys.argv:
            print("nemo-speech 9.9.9" if mode == "wrong-version" else "nemo-speech 0.3.1")
            raise SystemExit(0)
        Path(os.environ["FAKE_NATIVE_PID"]).write_text(str(os.getpid()))
        if mode == "exit":
            raise SystemExit(23)
        config = yaml.safe_load(Path(sys.argv[sys.argv.index("--config") + 1]).read_text())
        Path(os.environ["FAKE_NATIVE_OBSERVED"]).write_text(json.dumps({"config": config, "env": dict(os.environ)}))
        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                self.send_response(503 if mode == "unready" else 200)
                self.end_headers()
                capabilities = ["transcription"] if mode == "missing-tts" else ["transcription", "speech"]
                body = {"ready": True}
                if self.path == "/v1/models":
                    body = {"data": [{"capability": value} for value in capabilities]}
                self.wfile.write(json.dumps(body).encode())
            def log_message(self, *args):
                pass
        HTTPServer(("127.0.0.1", config["http"]["port"]), Handler).serve_forever()
    '''))
    binary.chmod(0o700)
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    config = tmp_path / "server.yaml"
    config.write_text(yaml.safe_dump({
        "binary": str(binary), "port": port, "device": "cpu", "model_cache": str(tmp_path / "cache"),
        "startup_timeout_s": 3.0, "native": {"asr": {"enabled": True}, "tts": {"enabled": True}},
    }))
    return binary, config, tmp_path / "native.pid", tmp_path / "observed.json"


@contextmanager
def _wrapper(native, mode="ready"):
    _, config, pid_path, observed = native
    if mode in {"unready", "missing-tts"}:
        settings = yaml.safe_load(config.read_text())
        settings["startup_timeout_s"] = 0.5
        config.write_text(yaml.safe_dump(settings))
    env = dict(os.environ)
    env.pop("NEMO_SPEECH_CPP_BIN", None)
    env.update(FAKE_NATIVE_MODE=mode, FAKE_NATIVE_PID=str(pid_path), FAKE_NATIVE_OBSERVED=str(observed),
               NEMO_SPEECH_HTTP_PORT="1", NEMO_SPEECH_ASR_MODEL_PATH="untrusted-override")
    paths = [_ROOT / "services/nemo-speech-cpp", *(_ROOT / "utils").iterdir()]
    env["PYTHONPATH"] = os.pathsep.join(map(str, paths))
    ready = config.with_suffix(".ready")
    process = subprocess.Popen([sys.executable, str(_SERVICE), "--config", str(config), "--ready-file", str(ready)],
                               env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    try:
        yield process, ready
    finally:
        if process.poll() is None:
            process.terminate()
        process.communicate(timeout=15)


def _wait_for(predicate, process):
    deadline = time.monotonic() + 10
    while not predicate():
        if process.poll() is not None:
            pytest.fail(f"wrapper exited early: {process.communicate()[0]}")
        if time.monotonic() >= deadline:
            pytest.fail("wrapper did not reach the expected state")
        time.sleep(0.01)


def _assert_gone(pid):
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)


def test_ready_requires_both_capabilities_and_shutdown_joins_native_child(native):
    with _wrapper(native) as (wrapper, ready):
        _wait_for(ready.exists, wrapper)
        _, _, pid_path, observed_path = native
        pid = int(pid_path.read_text())
        observed = json.loads(observed_path.read_text())
        assert observed["config"]["http"]["port"] != 1
        assert "NEMO_SPEECH_HTTP_PORT" not in observed["env"]
        assert "NEMO_SPEECH_ASR_MODEL_PATH" not in observed["env"]
        assert observed["env"]["XR_AI_NEMO_SPEECH_MANAGED"] == "1"
        assert observed["env"]["NEMO_SPEECH_MODEL_DIR"].endswith("cache/nemo-speech-cpp")
        wrapper.terminate()
        assert wrapper.wait(timeout=15) == 0
        _assert_gone(pid)
        assert not ready.exists()


@pytest.mark.parametrize(("mode", "message"), [
    ("wrong-version", "expected nemo-speech 0.3.1"),
    ("exit", "exited during startup (23)"),
    ("unready", "startup timed out"),
    ("missing-tts", "startup timed out"),
])
def test_startup_failure_never_reports_ready_and_reaps_started_child(native, mode, message):
    with _wrapper(native, mode) as (wrapper, ready):
        output, _ = wrapper.communicate(timeout=15)
        assert wrapper.returncode != 0
        assert message in output
        assert not ready.exists()
        if native[2].exists():
            _assert_gone(int(native[2].read_text()))


def test_foreign_listener_is_not_reused_even_when_port_is_available_to_http(native):
    config = yaml.safe_load(native[1].read_text())
    with socket.socket() as foreign:
        foreign.bind(("127.0.0.1", config["port"]))
        foreign.listen()
        with _wrapper(native) as (wrapper, ready):
            output, _ = wrapper.communicate(timeout=15)
            assert wrapper.returncode != 0
            assert "unmanaged or differently configured" in output
            assert not ready.exists()
            assert not native[2].exists()


def test_reuse_requires_matching_owner_port_and_effective_config(monkeypatch):
    entries = [b"XR_AI_NEMO_SPEECH_MANAGED=1", b"XR_AI_NEMO_SPEECH_PORT=8113",
               b"XR_AI_NEMO_SPEECH_CONFIG_SHA256=expected"]
    monkeypatch.setattr(Path, "read_bytes", lambda _: b"\0".join(entries))
    assert _service._owned_configuration(123, 8113, "expected")
    assert not _service._owned_configuration(123, 8114, "expected")
    assert not _service._owned_configuration(123, 8113, "changed")
    entries[0] = b"XR_AI_NEMO_SPEECH_MANAGED=0"
    assert not _service._owned_configuration(123, 8113, "expected")


def test_reuse_fingerprint_accounts_for_inherited_gpu_placement(native, monkeypatch):
    cfg = _service._load_config(native[1])
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    first = _service._fingerprint(cfg, _service._native_environment(cfg))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    assert _service._fingerprint(cfg, _service._native_environment(cfg)) != first


def test_reused_endpoint_replacement_is_detected_even_if_http_stays_ready(native, monkeypatch):
    cfg = _service._load_config(native[1])
    identities = iter([(123, True, True), (456, True, True)])
    monkeypatch.setattr(_service, "pid_on_port_checked", lambda _: next(identities))
    monkeypatch.setattr(_service, "_owned_configuration", lambda *_: True)
    monkeypatch.setattr(_service, "_ready", lambda _: True)
    with pytest.raises(RuntimeError, match="ownership changed"):
        _service._serve(cfg, None, native[1].with_suffix(".log"))
    assert not native[2].exists()


@pytest.mark.parametrize(("key", "value"), [("port", True), ("port", 0), ("device", "typo"),
                                           ("startup_timeout_s", float("inf")), ("unexpected", 1)])
def test_invalid_wrapper_settings_fail_before_launch(native, key, value):
    config = yaml.safe_load(native[1].read_text())
    config[key] = value
    native[1].write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError):
        _service._load_config(native[1])
    assert not native[2].exists()
