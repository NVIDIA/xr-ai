# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Endpoint tests for services/stt-server with a mocked ASR backend.

No GPU or NeMo: the module is imported via pythonpath and the backend's
``transcribe`` is replaced, so these run in CI. The GPU smoke test that
boots the real model lives in test_gpu_stt_server.py.
"""
from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import AsyncMock, Mock

import pytest
import yaml
from fastapi.testclient import TestClient
from stt_server import __main__ as stt_main
from stt_server.__main__ import _build_app

_WAV = ("file", ("audio.wav", b"RIFF....WAVE", "audio/wav"))
_REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture()
def app_and_backend(tmp_path):
    return _build_app({"model": "dummy"}, tmp_path)


def test_transcription_success(app_and_backend, monkeypatch):
    app, backend = app_and_backend
    monkeypatch.setattr(backend, "transcribe", lambda path: "hello world")
    with TestClient(app) as client:
        resp = client.post("/v1/audio/transcriptions", files=[_WAV])
    assert resp.status_code == 200
    assert resp.json() == {"text": "hello world"}


def test_backend_failure_returns_500(app_and_backend, monkeypatch):
    """A backend exception surfaces as a 5xx with a generic detail: not an
    empty 200, and not the exception text (backend internals must not leak)."""
    app, backend = app_and_backend

    def _boom(path):
        raise RuntimeError("INTERNAL ASSERT FAILED at /internal/path CUDACachingAllocator")

    monkeypatch.setattr(backend, "transcribe", _boom)
    with TestClient(app, raise_server_exceptions=False) as client:
        resp = client.post("/v1/audio/transcriptions", files=[_WAV])
    assert resp.status_code == 500
    assert resp.json()["detail"] == "transcription failed"
    assert "CUDACachingAllocator" not in resp.text


def test_transcription_text_format_success(app_and_backend, monkeypatch):
    app, backend = app_and_backend
    monkeypatch.setattr(backend, "transcribe", lambda path: "hello world")
    with TestClient(app) as client:
        resp = client.post(
            "/v1/audio/transcriptions",
            files=[_WAV],
            data={"response_format": "text"},
        )
    assert resp.status_code == 200
    assert resp.text == "hello world"
    assert resp.headers["content-type"].startswith("text/plain")


def test_default_startup_timeout_allows_cold_download():
    assert stt_main._DEFAULT_STARTUP_TIMEOUT_S == 600


def test_shipped_stt_config_exposes_startup_timeout():
    config = yaml.safe_load((_REPO_ROOT / "services/stt-server/stt_server/default.yaml").read_text())
    assert config["startup_timeout_s"] == stt_main._DEFAULT_STARTUP_TIMEOUT_S


@pytest.mark.parametrize("config_kind", ["source", "wheel", "explicit", "missing"])
def test_cli_selects_config_and_resolves_model_cache(tmp_path, monkeypatch, capsys, config_kind):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(stt_main, "setup_logging", Mock())
    serve = AsyncMock()
    monkeypatch.setattr(stt_main, "_run", serve)
    arguments = ["stt_server"]
    if config_kind == "wheel":
        package = tmp_path / "stt_server"
        package.mkdir()
        (package / "default.yaml").write_bytes(Path(stt_main.__file__).with_name("default.yaml").read_bytes())
        monkeypatch.setattr(stt_main, "__file__", str(package / "__main__.py"))
    elif config_kind in {"explicit", "missing"}:
        config = tmp_path / "config" / "stt.yaml"
        arguments += ["--config", str(config)]
        config.parent.mkdir()
        if config_kind == "explicit":
            config.write_text("model: custom-model\nmodel_cache: weights\n")
    monkeypatch.setattr(sys, "argv", arguments)

    if config_kind == "missing":
        with pytest.raises(SystemExit):
            stt_main.run()
        assert str(config) in capsys.readouterr().err
        serve.assert_not_called()
        return

    stt_main.run()

    cfg, yaml_dir = serve.await_args.args
    assert serve.await_args.kwargs == {"ready_file": None}
    expected_cache = {
        "source": (Path.home() / ".cache/xr-ai/models").resolve(),
        "wheel": (Path.home() / ".cache/xr-ai/models").resolve(),
        "explicit": tmp_path / "config" / "weights",
    }[config_kind]
    assert (yaml_dir / cfg["model_cache"]).resolve() == expected_cache
    if config_kind == "explicit":
        assert cfg["model"] == "custom-model"
        assert cfg["startup_timeout_s"] == 600
        assert cfg["port"] == 8103
    else:
        assert cfg["model"] == "nvidia/parakeet-tdt-0.6b-v3"


@pytest.mark.parametrize(
    "value",
    [float("nan"), float("inf"), float("-inf"), "nan", "inf", "-inf"],
)
def test_startup_timeout_rejects_non_finite_values(value):
    with pytest.raises(ValueError, match="finite number greater than zero"):
        stt_main._parse_startup_timeout(value)


@pytest.mark.parametrize("cache_name", ["packaged", "legacy", "hf", "missing"])
def test_gpu_smoke_cache_discovery_without_inference(tmp_path, monkeypatch, cache_name):
    import importlib.util

    home = tmp_path / "home"
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("HF_HOME", "~/hf-cache")
    source = _REPO_ROOT / "tests/test_gpu_stt_server.py"
    spec = importlib.util.spec_from_file_location("stt_gpu_cache_discovery", source)
    smoke = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(smoke)

    packaged = home / ".cache/xr-ai/models"
    assert smoke._DEFAULT_CACHE == packaged.resolve()
    assert smoke._CANDIDATE_CACHES == (packaged.resolve(), smoke._REPO_CACHE, home / "hf-cache")
    caches = {"packaged": packaged, "legacy": tmp_path / "models", "hf": home / "hf-cache"}
    monkeypatch.setattr(smoke, "_CANDIDATE_CACHES", tuple(caches.values()))
    monkeypatch.setattr(smoke, "_pick_free_port", lambda: 8103)
    if cache_name != "missing":
        weights = caches[cache_name] / "huggingface/hub/snapshot/model.safetensors"
        weights.parent.mkdir(parents=True)
        weights.touch()
    assert smoke._resolve_cached_cache_root() == caches.get(cache_name)
    config_path, port = smoke.stt_yaml.__wrapped__(tmp_path)
    assert port == 8103
    assert yaml.safe_load(config_path.read_text())["model_cache"] == str(caches.get(cache_name, packaged))
