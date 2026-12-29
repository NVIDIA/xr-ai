# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise service-specific CLI checks and merged settings before model startup."""

import importlib
import json
import os
import sys
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import pytest
import yaml
from _helpers_model_servers import inspect_model_launch, model_service_defaults
from _xr_ai_service_config import load_overlay

_ROOT = Path(__file__).resolve().parents[1]
_SIMPLE_VLM = _ROOT / "agent-samples" / "simple-vlm-example" / "model-servers"


def _entry_point(monkeypatch, project, package):
    monkeypatch.syspath_prepend(str(_ROOT / "services" / project))
    module = importlib.import_module(f"{package}.__main__")
    return module, module._run if package == "speaker_stt" else module.run


def _configure(monkeypatch, tmp_path, **values):
    config = tmp_path / "config.yaml"
    config.write_text(yaml.safe_dump(values))
    monkeypatch.setattr(sys, "argv", ["server", "--config", str(config)])


@pytest.mark.parametrize(("project", "package", "setting", "value"), (
    ("clef-server", "clef_server", "dtype", "invalid"),
    ("embedding-server", "embedding_server", "tensor_parallel_size", 0),
    ("magpie-tts", "magpie_tts_server", "sample_rate", -1),
    ("magpie-tts", "magpie_tts_server", "device", "invalid"),
    ("nemotron-omni-llm", "nemotron_omni_llm_server", "video_num_frames", 0),
    ("nemotron-omni-llm", "nemotron_omni_llm_server", "video_pruning_rate", 1.1),
    ("nemotron3-nano-llm", "nemotron3_nano_llm_server", "max_model_len", "invalid"),
    ("pocket-tts", "pocket_tts_server", "voice", "invalid"),
    ("pocket-tts", "pocket_tts_server", "startup_timeout_s", False),
    ("speaker-stt", "speaker_stt", "max_sessions", 0),
    ("speaker-stt", "speaker_stt", "precision", "invalid"),
    ("stt-server", "stt_server", "startup_timeout_s", 0),
    ("stt-server", "stt_server", "device", "invalid"),
    ("vlm-server", "vlm_server", "gpu_memory_utilization", float("nan")),
    ("vlm-server", "vlm_server", "enforce_eager", "invalid"),
    ("vlm-server", "vlm_server", "max_images_per_prompt", -1),
))
def test_service_settings_fail_before_startup(monkeypatch, tmp_path, capsys, project, package, setting, value):
    module, run = _entry_point(monkeypatch, project, package)
    _configure(monkeypatch, tmp_path, **{setting: value})
    monkeypatch.setattr(module, "setup_logging", lambda *_: pytest.fail("started setup"))
    with pytest.raises(SystemExit, match="2"):
        run()
    assert setting in capsys.readouterr().err


@pytest.mark.parametrize("project,package", [
    ("vlm-server", "vlm_server"),
    ("nemotron-omni-llm", "nemotron_omni_llm_server"),
])
@pytest.mark.parametrize("value", [True, 0, -1, "invalid"])
def test_invalid_kv_cache_rejected_before_setup(monkeypatch, tmp_path, capsys, project, package, value):
    module, run = _entry_point(monkeypatch, project, package)
    _configure(monkeypatch, tmp_path, kv_cache_memory_bytes=value)
    monkeypatch.setattr(module, "setup_logging", lambda *_: pytest.fail("started setup"))
    with pytest.raises(SystemExit, match="2"):
        run()
    assert "kv_cache_memory_bytes" in capsys.readouterr().err


@pytest.fixture
def vlm(monkeypatch, tmp_path):
    module, run = _entry_point(monkeypatch, "vlm-server", "vlm_server")
    monkeypatch.setattr(module, "setup_logging", lambda *_: None)
    monkeypatch.setattr(module, "resolve_model_cache", lambda *_a, **_kw: tmp_path)
    monkeypatch.setattr(module, "setup_hf_env", lambda *_: None)
    monkeypatch.setattr(module, "gpu_compute_major", lambda: 12)
    serve = Mock()
    monkeypatch.setattr(module, "serve", serve)
    return run, serve


@pytest.mark.parametrize("overrides", [{}, {"hf_overrides": {"architectures": ["CustomModel"]}}])
def test_vlm_model_swap_does_not_inherit_cosmos_architecture(monkeypatch, tmp_path, vlm, overrides):
    run, serve = vlm
    _configure(monkeypatch, tmp_path, model="vendor/vision", **overrides)
    run()
    options = serve.call_args.kwargs
    assert options["model"] == "vendor/vision"
    args = options["extra_serve_args"]
    if overrides:
        assert json.loads(args[args.index("--hf-overrides") + 1]) == overrides["hf_overrides"]
    else:
        assert "--hf-overrides" not in args


@pytest.mark.parametrize("overrides", [{}, {"model_revision": "custom-revision"}])
def test_magpie_model_swap_does_not_inherit_revision(monkeypatch, tmp_path, overrides):
    module, run = _entry_point(monkeypatch, "magpie-tts", "magpie_tts_server")
    monkeypatch.setattr(module, "setup_logging", lambda *_: None)
    backend = AsyncMock()
    monkeypatch.setattr(module, "_run", backend)
    _configure(monkeypatch, tmp_path, model="vendor/speech", **overrides)
    run()
    config = backend.await_args.args[0]
    assert config["model"] == "vendor/speech"
    if overrides:
        assert config["model_revision"] == overrides["model_revision"]
    else:
        assert "model_revision" not in config


def test_magpie_can_explicitly_unpin_packaged_model(monkeypatch, tmp_path):
    module, run = _entry_point(monkeypatch, "magpie-tts", "magpie_tts_server")
    monkeypatch.setattr(module, "setup_logging", lambda *_: None)
    backend = AsyncMock()
    monkeypatch.setattr(module, "_run", backend)
    _configure(monkeypatch, tmp_path, model_revision=None)
    run()
    assert backend.await_args.args[0]["model_revision"] is None


def test_vlm_optional_null_retains_hardware_default(monkeypatch, tmp_path, vlm):
    run, serve = vlm
    _configure(monkeypatch, tmp_path, attention_backend=None, max_model_len="-1", vllm_backend="docker")
    run()
    args = serve.call_args.kwargs["extra_serve_args"]
    assert args[args.index("--attention-backend") + 1] == "TRITON_ATTN"
    assert args[args.index("--max-model-len") + 1] == "-1"


def test_vlm_requires_service_slice_and_applies_spark_settings(monkeypatch, capsys, vlm):
    run, serve = vlm
    profile = _SIMPLE_VLM / "yaml" / "spark_128G.yaml"
    monkeypatch.setattr(sys, "argv", ["vlm_server", "--config", str(profile)])
    with pytest.raises(SystemExit, match="2"):
        run()
    assert "unknown settings" in capsys.readouterr().err
    serve.assert_not_called()

    def inspect(processes):
        process = next(p for p in processes if p.name == "vlm_server")
        monkeypatch.setattr(sys, "argv", ["vlm_server", "--config", str(process.config)])
        run()

    inspect_model_launch(_SIMPLE_VLM, profile.stem, monkeypatch, inspect)
    options = serve.call_args.kwargs
    args = options["extra_serve_args"]
    expected = yaml.safe_load(profile.read_text())["vlm_server"]
    assert args[args.index("--gpu-memory-utilization") + 1] == str(expected["gpu_memory_utilization"])
    assert args[args.index("--kv-cache-memory-bytes") + 1] == str(expected["kv_cache_memory_bytes"])
    assert options["spark_uma"] is expected["spark_uma"]
    assert options["backend"] == "docker"


@pytest.mark.parametrize("device", ["auto", "cpu"])
def test_pocket_explicit_device_without_cuda(monkeypatch, tmp_path, device):
    module, run = _entry_point(monkeypatch, "pocket-tts", "pocket_tts_server")
    loaded = []

    def load_model(*, language):
        loaded.append(language)
        return SimpleNamespace(
            has_voice_cloning=False, sample_rate=24000,
            get_state_for_audio_prompt=lambda _: object(),
        )

    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False)))
    monkeypatch.setitem(sys.modules, "pocket_tts", SimpleNamespace(TTSModel=SimpleNamespace(load_model=load_model)))
    monkeypatch.setattr(module, "_cached_artifacts", lambda *_: None)
    monkeypatch.setattr(module, "setup_logging", lambda _: None)

    async def serve(config, directory, ready_file):
        assert config["device"] == device
        _, backend = module._build_app(config, tmp_path)
        backend._ensure_loaded()

    monkeypatch.setattr(module, "_run", serve)
    _configure(monkeypatch, tmp_path, device=device)
    run()
    assert len(loaded) == 1


def test_embedding_pip_ignores_docker_image(monkeypatch, tmp_path):
    module, run = _entry_point(monkeypatch, "embedding-server", "embedding_server")
    monkeypatch.setattr(module, "setup_logging", lambda _: None)
    monkeypatch.setattr(module, "resolve_model_cache", lambda *_a, **_kw: tmp_path)
    monkeypatch.setattr(module, "setup_hf_env", lambda *_: None)
    serve = Mock()
    monkeypatch.setattr(module, "serve", serve)
    _configure(monkeypatch, tmp_path, vllm_backend="pip", vllm_image=None)
    run()
    assert serve.call_args.kwargs["backend"] == "pip"


def test_clef_resolves_relative_cache_from_config_symlink_target(monkeypatch, tmp_path):
    module, run = _entry_point(monkeypatch, "clef-server", "clef_server")
    monkeypatch.setattr(module, "setup_logging", lambda _: None)
    serve = AsyncMock()
    monkeypatch.setattr(module, "_serve", serve)
    target = tmp_path / "configs/clef.yaml"
    target.parent.mkdir()
    target.write_text("model_cache: ./weights\n")
    link = tmp_path / "linked.yaml"
    link.symlink_to(target)
    monkeypatch.setattr(sys, "argv", ["clef_server", "--config", str(link)])
    run()
    assert serve.await_args.args[0].model_cache == target.parent / "weights"


def test_installed_cache_uses_home_unless_overridden(tmp_path):
    package = tmp_path / "site-packages" / "vlm_server"
    package.mkdir(parents=True)
    source = _ROOT / "services/vlm-server/vlm_server/default.yaml"
    (package / "default.yaml").write_bytes(source.read_bytes())
    module = str(package / "__main__.py")
    path = tmp_path / "custom.yaml"
    path.write_text("port: 8190\n")
    config, directory = load_overlay(module, path)
    assert (directory / config["model_cache"]).resolve() == (Path.home() / ".cache/xr-ai/models").resolve()
    path.write_text("model_cache: weights\n")
    config, directory = load_overlay(module, path)
    assert directory / config["model_cache"] == tmp_path / "weights"


@pytest.mark.parametrize(("project", "package", "settings"), [
    ("vlm-server", "vlm_server", {
        "enforce_eager": False, "async_scheduling": False, "max_images_per_prompt": 1,
        "mm_encoder_tp_mode": None,
    }),
    ("nemotron-omni-llm", "nemotron_omni_llm_server", {"max_model_len": 131072, "video_num_frames": 256}),
    ("nemotron3-nano-llm", "nemotron3_nano_llm_server", {}),
    ("embedding-server", "embedding_server", {"enforce_eager": False}),
])
def test_explicit_vllm_settings_override_packaged_defaults(monkeypatch, tmp_path, project, package, settings):
    module, _ = _entry_point(monkeypatch, project, package)
    monkeypatch.setattr(sys, "argv", [package])
    defaults = module._load_config()[0]
    assert defaults["vllm_backend"] == "docker"

    path = tmp_path / "custom.yaml"
    explicit = settings | {"vllm_backend": "pip", "model_cache": "weights"}
    path.write_text(yaml.safe_dump(explicit | {"cuda_visible_devices": None}))
    monkeypatch.setattr(sys, "argv", [package, "--config", str(path)])
    config, _, _ = module._load_config()
    assert config == defaults | explicit


def _startup_settings(monkeypatch, package, config):
    """Run the real CLI through argument construction, replacing model and container startup."""
    source, = (_ROOT / "services").glob(f"*/{package}/default.yaml")
    with monkeypatch.context() as local, patch.dict(os.environ):
        module, run = _entry_point(local, source.parents[1].name, package)
        argv = [package]
        if config is not None:
            argv.extend(["--config", str(config)])
        local.setattr(sys, "argv", argv)
        local.setattr(module, "setup_logging", lambda _: None)
        if hasattr(module, "serve"):
            local.delenv("HF_TOKEN", raising=False)
            local.setattr(module, "setup_hf_env", lambda cfg, _: cfg.get("cuda_visible_devices"))
            local.setattr(module, "resolve_model_cache", lambda cfg, base, **_: (base / cfg["model_cache"]).resolve())
            if hasattr(module, "gpu_compute_major"):
                local.setattr(module, "gpu_compute_major", lambda: 12)
            if hasattr(module, "gpu_is_dgx_spark"):
                local.setattr(module, "gpu_is_dgx_spark", lambda: False)
            if hasattr(module, "_ensure_reasoning_parser"):
                local.setattr(module, "_ensure_reasoning_parser", lambda cache, _: cache / "parser.py")
            backend = Mock()
            local.setattr(module, "serve", backend)
            run()
            backend.assert_called_once()
            return backend.call_args.kwargs

        backend = AsyncMock()
        target = "_serve" if package in ("speaker_stt", "clef_server") else "_run"
        local.setattr(module, target, backend)
        run()
        backend.assert_awaited_once()
        settings = backend.await_args.args[0]
        return asdict(settings) if package == "clef_server" else settings


@pytest.mark.parametrize("package", sorted(
    path.parent.name for path in (_ROOT / "services").glob("*/*/default.yaml")
    if "model_cache" in yaml.safe_load(path.read_text(encoding="utf-8"))
))
def test_port_override_changes_only_the_port(monkeypatch, tmp_path, package):
    path = tmp_path / "port.yaml"
    path.write_text("port: 8190\n")
    defaults = _startup_settings(monkeypatch, package, None)
    assert _startup_settings(monkeypatch, package, path) == defaults | {"port": 8190}


_PROFILES = sorted((_ROOT / "agent-samples").glob("*/model-servers/yaml/*.yaml"))


@pytest.mark.parametrize("profile", _PROFILES, ids=lambda p: f"{p.parents[2].name}-{p.stem}")
def test_partial_profile_matches_full_service_settings(monkeypatch, tmp_path, profile):
    """Compare each launcher's actual service slices with fully materialized configurations."""
    partial = {}

    def capture(processes):
        for process in processes:
            # The launcher deletes the slices when the async stack exits.
            path = None
            if process.config is not None:
                path = tmp_path / process.config.name
                path.write_bytes(process.config.read_bytes())
            partial[process.name] = path

    inspect_model_launch(profile.parents[1], profile.stem, monkeypatch, capture)
    overrides = yaml.safe_load(profile.read_text())
    for name, path in partial.items():
        settings = model_service_defaults(name)
        values = overrides.get(name, {})
        settings.update(values)
        if "model_cache" in values:
            cache = profile.parent / Path(values["model_cache"]).expanduser()
        else:
            source, = (_ROOT / "services").glob(f"*/{name}/default.yaml")
            cache = source.parent / Path(settings["model_cache"]).expanduser()
        settings["model_cache"] = str(cache.resolve())
        full = tmp_path / f"full-{name}.yaml"
        full.write_text(yaml.safe_dump(settings))
        assert _startup_settings(monkeypatch, name, path) == _startup_settings(monkeypatch, name, full), name
