# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Supervise the installed native ASR and Magpie TTS HTTP server."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import signal
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

import yaml
from xr_ai_launcher import pid_on_port_checked
from xr_ai_logging import setup_logging

_VERSION = "0.3.1"
_MARKER = "XR_AI_NEMO_SPEECH"
_KEYS = {"binary", "device", "host", "port", "model_cache", "startup_timeout_s", "cuda_visible_devices", "native"}
_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _load_config(path: Path) -> dict:
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(cfg, dict) or set(cfg) - _KEYS:
        raise ValueError("native speech config must be a mapping containing only supported wrapper settings")
    cfg = {"binary": "nemo-speech", "device": "auto", "host": "127.0.0.1", "port": 8113,
           "model_cache": "../../models", "startup_timeout_s": 1200, **cfg}
    if isinstance(cfg["port"], bool) or not isinstance(cfg["port"], int) or not 1 <= cfg["port"] <= 65535:
        raise ValueError("port must be an integer between 1 and 65535")
    timeout = cfg["startup_timeout_s"]
    if isinstance(timeout, bool) or not isinstance(timeout, (float, int)) or not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("startup_timeout_s must be finite and positive")
    for key in ("binary", "host", "device", "model_cache"):
        if not isinstance(cfg[key], str) or not cfg[key].strip():
            raise ValueError(f"{key} must be a nonempty string")
    if not re.fullmatch(r"auto|cpu|metal|cuda(?::\d+)?|vulkan(?::\d+)?", cfg["device"]):
        raise ValueError("device must be auto, cpu, metal, cuda[:N], or vulkan[:N]")
    native = cfg.get("native")
    if not isinstance(native, dict) or set(native) - {"asr", "tts", "nmt", "diar"}:
        raise ValueError("native must contain only asr, tts, nmt, or diar engine settings")
    if any(not isinstance(value, dict) for value in native.values()):
        raise ValueError("native engine settings must be mappings")
    cache = Path(cfg["model_cache"]).expanduser()
    cfg["model_cache"] = str((path.parent / cache).resolve())
    binary = os.environ.get("NEMO_SPEECH_CPP_BIN", cfg["binary"])
    if not binary.strip():
        raise ValueError("NEMO_SPEECH_CPP_BIN must name an installed v0.3.1 executable")
    if os.sep in binary:
        candidate = Path(binary).expanduser()
        binary = str((path.parent / candidate).resolve())
    resolved = shutil.which(binary)
    if resolved is None:
        raise ValueError(f"NeMo-Speech.cpp executable not found: {binary}; set NEMO_SPEECH_CPP_BIN")
    cfg["binary"] = str(Path(resolved).resolve())
    return cfg


def _native_environment(cfg: dict) -> dict[str, str]:
    # Engine environment overrides would bypass the checked-in effective config.
    env = {key: value for key, value in os.environ.items() if not key.startswith("NEMO_SPEECH_")}
    env["NEMO_SPEECH_MODEL_DIR"] = str(Path(cfg["model_cache"]) / "nemo-speech-cpp")
    if "cuda_visible_devices" in cfg:
        env["CUDA_VISIBLE_DEVICES"] = str(cfg["cuda_visible_devices"])
    return env


def _fingerprint(cfg: dict, env: dict[str, str]) -> str:
    effective = {key: value for key, value in cfg.items() if key != "startup_timeout_s"}
    effective["cuda_visible_devices"] = env.get("CUDA_VISIBLE_DEVICES")
    return hashlib.sha256(json.dumps(effective, sort_keys=True).encode()).hexdigest()


def _json_response(url: str) -> dict:
    with _OPENER.open(url, timeout=2) as response:
        result = json.load(response)
    if not isinstance(result, dict):
        raise ValueError("native speech status must be a JSON object")
    return result


def _ready(base_url: str) -> bool:
    try:
        _json_response(f"{base_url}/ready")
        models = _json_response(f"{base_url}/v1/models").get("data", [])
        return {"transcription", "speech"}.issubset(
            {item.get("capability") for item in models if isinstance(item, dict)}
        )
    except (urllib.error.URLError, TimeoutError, ConnectionError):
        return False


def _owned_configuration(pid: int, port: int, fingerprint: str) -> bool:
    try:
        entries = set(Path(f"/proc/{pid}/environ").read_bytes().split(b"\0"))
    except OSError:
        return False
    return all(entry.encode() in entries for entry in (
        f"{_MARKER}_MANAGED=1", f"{_MARKER}_PORT={port}", f"{_MARKER}_CONFIG_SHA256={fingerprint}",
    ))


def _stop(child: subprocess.Popen) -> None:
    previous = {signum: signal.signal(signum, signal.SIG_IGN) for signum in (signal.SIGINT, signal.SIGTERM)}
    try:
        if child.poll() is None:
            child.terminate()
            try:
                child.wait(timeout=10)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait(timeout=10)
    finally:
        for signum, handler in previous.items():
            signal.signal(signum, handler)


def _serve(cfg: dict, ready_file: Path | None, log_path: Path) -> None:
    env = _native_environment(cfg)
    version = subprocess.run([cfg["binary"], "--version"], env=env, text=True,
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=10, check=True).stdout.strip()
    if version != f"nemo-speech {_VERSION}":
        raise RuntimeError(f"expected nemo-speech {_VERSION}, got {version!r}")
    fingerprint = _fingerprint(cfg, env)
    host = cfg["host"]
    probe_host = "127.0.0.1" if host == "0.0.0.0" else "[::1]" if host == "::" else host
    base_url = f"http://{probe_host}:{cfg['port']}"
    pid, inspected, listening = pid_on_port_checked(cfg["port"])
    if not inspected:
        raise RuntimeError("cannot inspect native speech port ownership")
    if listening:
        if pid is None or not _owned_configuration(pid, cfg["port"], fingerprint):
            raise RuntimeError(
                "native speech port is occupied by an unmanaged or differently configured process; stop it first"
            )
        if not _ready(base_url):
            raise RuntimeError("managed native speech server is not ready; wait for startup or stop it first")
        if ready_file is not None:
            ready_file.touch()
        while True:
            current_pid, checked, _ = pid_on_port_checked(cfg["port"])
            if not checked or current_pid != pid or not _owned_configuration(pid, cfg["port"], fingerprint):
                raise RuntimeError("reused native speech server ownership changed")
            if not _ready(base_url):
                raise RuntimeError("reused native speech server is no longer ready")
            time.sleep(1)
    cache = Path(env["NEMO_SPEECH_MODEL_DIR"])
    cache.mkdir(parents=True, exist_ok=True)
    env.update({f"{_MARKER}_MANAGED": "1", f"{_MARKER}_PORT": str(cfg["port"]),
                f"{_MARKER}_CONFIG_SHA256": fingerprint})
    native = {"http": {"host": host, "port": cfg["port"], "playground": False}, **cfg["native"]}
    # Keep the native config alive for this process, independently of launcher temp files.
    with tempfile.TemporaryDirectory(prefix="server-", dir=cache) as directory:
        native_path = Path(directory) / "native.yaml"
        native_path.write_text(yaml.safe_dump(native, sort_keys=False), encoding="utf-8")
        native_path.chmod(0o600)
        command = [cfg["binary"], "serve", "--config", str(native_path), "--device", cfg["device"]]
        with log_path.open("a", encoding="utf-8") as native_log:
            child = subprocess.Popen(command, env=env, stdout=native_log, stderr=subprocess.STDOUT)
            try:
                deadline = time.monotonic() + cfg["startup_timeout_s"]
                while True:
                    if child.poll() is not None:
                        raise RuntimeError(f"native speech exited during startup ({child.returncode}); see {log_path}")
                    if _ready(base_url):
                        listening_pid, checked, _ = pid_on_port_checked(cfg["port"])
                        if not checked or listening_pid != child.pid:
                            raise RuntimeError(
                                "native speech readiness listener does not belong to the launched process"
                            )
                        break
                    if time.monotonic() >= deadline:
                        raise RuntimeError(f"native speech startup timed out; see {log_path}")
                    time.sleep(0.1)
                if ready_file is not None:
                    ready_file.touch()
                code = child.wait()
                if code not in (0, -signal.SIGTERM, -signal.SIGINT):
                    raise RuntimeError(f"native speech exited ({code}); see {log_path}")
            finally:
                _stop(child)


def run() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(__file__).parent.parent / "nemo_speech_cpp_server.yaml")
    parser.add_argument("--ready-file", type=Path)
    args = parser.parse_args()
    log_path = setup_logging("nemo-speech-cpp").with_suffix(".native.log")
    previous = {}

    def terminate(signum, _frame):
        raise SystemExit(0)

    for signum in (signal.SIGINT, signal.SIGTERM):
        previous[signum] = signal.signal(signum, terminate)
    try:
        _serve(_load_config(args.config.resolve()), args.ready_file, log_path)
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        raise SystemExit(f"[nemo_speech_cpp_server] {exc}") from exc
    finally:
        for signum, handler in previous.items():
            signal.signal(signum, handler)
        if args.ready_file is not None:
            args.ready_file.unlink(missing_ok=True)


if __name__ == "__main__":
    run()
