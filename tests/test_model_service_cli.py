# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise model service command parsing without starting inference."""

import importlib
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml
from xr_ai_model_server_stack import _stack

_ROOT = Path(__file__).resolve().parents[1]
_SIMPLE_VLM_STACK = _ROOT / "agent-samples" / "simple-vlm-example" / "model-servers"
_SPARK_PROFILE = _SIMPLE_VLM_STACK / "yaml" / "spark_128G.yaml"
_SERVICES = (
    ("clef-server", "clef_server", 8120, "dtype: invalid"),
    ("embedding-server", "embedding_server", 8109, "vllm_backend: invalid"),
    ("magpie-tts", "magpie_tts_server", 8104, "sample_rate: -1"),
    ("nemotron-omni-llm", "nemotron_omni_llm_server", 8108, "vllm_backend: invalid"),
    ("nemotron3-nano-llm", "nemotron3_nano_llm_server", 8107, "vllm_backend: invalid"),
    ("pocket-tts", "pocket_tts_server", 8105, "voice: invalid"),
    ("speaker-stt", "speaker_stt", 8102, "max_sessions: 0"),
    ("stt-server", "stt_server", 8103, "startup_timeout_s: 0"),
    ("vlm-server", "vlm_server", 8100, "vllm_backend: invalid"),
)


def _entry_point(monkeypatch, project, package):
    monkeypatch.syspath_prepend(str(_ROOT / "services" / project))
    module = importlib.import_module(f"{package}.__main__")
    return module, module._run if package == "speaker_stt" else module.run


@pytest.mark.parametrize("project,package,port,invalid", _SERVICES)
@pytest.mark.parametrize("mode", ("help", "typo", "missing", "malformed", "invalid", "unknown"))
def test_service_cli_errors_precede_startup(
    monkeypatch, tmp_path, capsys, project, package, port, invalid, mode,
):
    def unexpected(*args, **kwargs):
        pytest.fail("CLI handling reached model or container startup")

    module, entry_point = _entry_point(monkeypatch, project, package)
    monkeypatch.setattr(os, "execvpe", unexpected)
    monkeypatch.setattr(subprocess, "Popen", unexpected)
    for name in ("serve", "_serve", "gpu_compute_major", "setup_logging"):
        if hasattr(module, name):
            monkeypatch.setattr(module, name, unexpected)
    if package != "speaker_stt" and hasattr(module, "_run"):
        monkeypatch.setattr(module, "_run", unexpected)

    path = tmp_path / "config.yaml"
    content = {"malformed": "port: [", "invalid": invalid, "unknown": "gpu_memory_utilizaton: 0.20"}
    if mode in content:
        path.write_text(content[mode])
    argv, message = {
        "help": (["--help"], "--config"),
        "typo": (["--confi", str(path)], "unrecognized arguments"),
        "missing": (["--config", str(path)], "could not read config"),
        "malformed": (["--config", str(path)], "could not read config"),
        "invalid": (["--config", str(path)], invalid.split(":")[0]),
        "unknown": (["--config", str(path)], "contains unknown settings: gpu_memory_utilizaton"),
    }[mode]
    monkeypatch.setattr(sys, "argv", [package, *argv])
    with pytest.raises(SystemExit) as exc:
        entry_point()

    assert exc.value.code == (0 if mode == "help" else 2)
    captured = capsys.readouterr()
    assert message in (captured.out if mode == "help" else captured.err)


@pytest.mark.parametrize(("project", "package", "setting", "value"), (
    ("embedding-server", "embedding_server", "tensor_parallel_size", 0),
    ("nemotron-omni-llm", "nemotron_omni_llm_server", "video_num_frames", 0),
    ("nemotron3-nano-llm", "nemotron3_nano_llm_server", "max_model_len", "invalid"),
    ("vlm-server", "vlm_server", "kv_cache_memory_bytes", True),
))
def test_vllm_numeric_errors_use_the_cli_handler(
    monkeypatch, tmp_path, capsys, project, package, setting, value,
):
    def unexpected(*args, **kwargs):
        pytest.fail("invalid settings reached startup")

    module, entry_point = _entry_point(monkeypatch, project, package)
    for name in ("resolve_model_cache", "setup_hf_env", "serve", "gpu_compute_major"):
        if hasattr(module, name):
            monkeypatch.setattr(module, name, unexpected)
    config = tmp_path / "config.yaml"
    config.write_text(yaml.safe_dump({setting: value}))

    with pytest.raises(SystemExit) as exc:
        _invoke(monkeypatch, entry_point, package, config)

    assert exc.value.code == 2
    stderr = capsys.readouterr().err
    assert "usage:" in stderr
    assert setting in stderr
    assert "Traceback" not in stderr


def _capture_startup(monkeypatch, module, package, port):
    captured = SimpleNamespace()

    def capture(port, model_cache):
        captured.port = port
        captured.cache = model_cache

    monkeypatch.setattr(module, "setup_logging", lambda _: None)
    if hasattr(module, "serve"):
        def serve(**opts):
            capture(opts["port"], opts["model_cache"])
            captured.vllm = opts

        monkeypatch.setattr(module, "serve", serve)
        monkeypatch.setattr(module, "setup_hf_env", lambda *_: None)
        resolve_cache = module.resolve_model_cache

        def resolve_without_creating_cache(*args, **kwargs):
            with monkeypatch.context() as patch:
                patch.setattr(Path, "mkdir", lambda *_args, **_kwargs: None)
                return resolve_cache(*args, **kwargs)

        monkeypatch.setattr(module, "resolve_model_cache", resolve_without_creating_cache)
        for name in ("gpu_compute_major", "gpu_is_dgx_spark"):
            if hasattr(module, name):
                monkeypatch.setattr(module, name, lambda: 0)
        if hasattr(module, "_ensure_reasoning_parser"):
            monkeypatch.setattr(module, "_ensure_reasoning_parser", lambda cache, _: cache / "parser.py")
    elif package == "clef_server":
        monkeypatch.setenv("XR_AI_VLLM_MANAGED", "1")
        monkeypatch.setenv("XR_AI_VLLM_PORT", str(port))

        def reuse(cfg):
            capture(cfg.port, cfg.model_cache)
            return True

        monkeypatch.setattr(module, "_reuse_ready_server", reuse)
    elif package == "speaker_stt":
        async def serve(cfg, ready_file):
            capture(cfg["port"], Path(cfg["model_cache"]))

        monkeypatch.setattr(module, "_serve", serve)
    else:
        async def run(cfg, directory, ready_file):
            with monkeypatch.context() as patch:
                patch.setattr(Path, "mkdir", lambda *_args, **_kwargs: None)
                capture(cfg["port"], module._resolve_model_cache(cfg, directory))

        monkeypatch.setattr(module, "_run", run)
    return captured


def _invoke(monkeypatch, entry_point, package, config=None):
    argv = [package]
    if package in ("pocket_tts_server", "speaker_stt", "stt_server"):
        argv += ["--_serve"]
    if config is not None:
        argv += ["--config", str(config)]
    monkeypatch.setattr(sys, "argv", argv)
    entry_point()


@pytest.mark.parametrize("project,package,port,_invalid", _SERVICES)
@pytest.mark.parametrize("source", ("packaged", "explicit-default", "override"))
def test_service_config_reaches_startup(
    monkeypatch, tmp_path, project, package, port, _invalid, source,
):
    module, entry_point = _entry_point(monkeypatch, project, package)
    cache = (_ROOT / "models").resolve()
    config = None
    if source == "explicit-default":
        config = _ROOT / "services" / project / package / "default.yaml"
    elif source == "override":
        port += 100
        cache = tmp_path / "weights"
        config = tmp_path / "override.yaml"
        config.write_text(yaml.safe_dump({"port": port, "model_cache": "weights"}))

    captured = _capture_startup(monkeypatch, module, package, port)
    _invoke(monkeypatch, entry_point, package, config)
    assert (captured.port, captured.cache) == (port, cache)


def test_model_stack_materialized_config_reaches_service(monkeypatch, tmp_path):
    base = _ROOT / "agent-samples" / "tea-making-sample" / "model-servers"
    configs = _stack._configs(base, ("embedding",), None)
    _stack._processes(configs, tmp_path, _ROOT)
    module, entry_point = _entry_point(monkeypatch, "embedding-server", "embedding_server")
    captured = _capture_startup(monkeypatch, module, "embedding_server", 8109)
    _invoke(monkeypatch, entry_point, "embedding_server", tmp_path / "embedding_server.yaml")
    assert (captured.port, captured.cache) == (8109, (_ROOT / "models").resolve())


def test_vlm_rejects_whole_spark_stack_profile(monkeypatch, capsys):
    module, entry_point = _entry_point(monkeypatch, "vlm-server", "vlm_server")

    def unexpected(*args, **kwargs):
        pytest.fail("a whole-stack profile reached startup")

    for name in ("resolve_model_cache", "setup_hf_env", "gpu_compute_major", "serve"):
        monkeypatch.setattr(module, name, unexpected)

    with pytest.raises(SystemExit) as exc:
        _invoke(monkeypatch, entry_point, "vlm_server", _SPARK_PROFILE)

    assert exc.value.code == 2
    assert "contains unknown settings: speaker-stt, tts, vlm" in capsys.readouterr().err


@pytest.mark.parametrize("materialized", [False, True])
def test_vlm_applies_spark_settings(monkeypatch, tmp_path, materialized):
    module, entry_point = _entry_point(monkeypatch, "vlm-server", "vlm_server")
    captured = _capture_startup(monkeypatch, module, "vlm_server", 8100)
    config = tmp_path / "vlm_server.yaml"
    if materialized:
        services = ("speaker-stt", "tts", "vlm")
        configs = _stack._configs(_SIMPLE_VLM_STACK, services, _SPARK_PROFILE.stem)
        _stack._processes(configs, tmp_path, _ROOT)
    else:
        profile = yaml.safe_load(_SPARK_PROFILE.read_text())
        config.write_text(yaml.safe_dump(profile["vlm"]))

    _invoke(monkeypatch, entry_point, "vlm_server", config)

    options = captured.vllm
    args = options["extra_serve_args"]
    assert args[args.index("--gpu-memory-utilization") + 1] == "0.2"
    assert args[args.index("--kv-cache-memory-bytes") + 1] == "1610612736"
    assert options["spark_uma"] is True
    assert options["backend"] == ("docker" if materialized else "pip")


def test_vlm_optional_null_retains_hardware_default(monkeypatch, tmp_path):
    module, entry_point = _entry_point(monkeypatch, "vlm-server", "vlm_server")
    captured = _capture_startup(monkeypatch, module, "vlm_server", 8100)
    monkeypatch.setattr(module, "gpu_compute_major", lambda: 12)
    config = tmp_path / "vlm.yaml"
    config.write_text("attention_backend: null\nvllm_backend: docker\n")

    _invoke(monkeypatch, entry_point, "vlm_server", config)

    args = captured.vllm["extra_serve_args"]
    assert args[args.index("--attention-backend") + 1] == "TRITON_ATTN"


def test_pocket_standalone_config_without_device_falls_back_to_cpu(monkeypatch, tmp_path):
    module, entry_point = _entry_point(monkeypatch, "pocket-tts", "pocket_tts_server")
    config = tmp_path / "pocket.yaml"
    config.write_text("voice: bill_boerst\n")
    loaded = []

    def load_model(*, language):
        loaded.append(language)
        return SimpleNamespace(
            has_voice_cloning=False,
            sample_rate=24000,
            get_state_for_audio_prompt=lambda _: object(),
        )

    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False)))
    monkeypatch.setitem(sys.modules, "pocket_tts", SimpleNamespace(TTSModel=SimpleNamespace(load_model=load_model)))
    monkeypatch.setattr(module, "_cached_artifacts", lambda *_: None)
    monkeypatch.setattr(module, "setup_logging", lambda _: None)

    async def run(cfg, directory, ready_file):
        _, backend = module._build_app(cfg, tmp_path)
        backend._ensure_loaded()

    monkeypatch.setattr(module, "_run", run)
    _invoke(monkeypatch, entry_point, "pocket_tts_server", config)
    assert len(loaded) == 1


def test_embedding_pip_ignores_docker_image(monkeypatch, tmp_path):
    package = "embedding_server"
    module, entry_point = _entry_point(monkeypatch, "embedding-server", package)
    captured = _capture_startup(monkeypatch, module, package, 8109)
    config = tmp_path / "embedding.yaml"
    config.write_text("vllm_backend: pip\nvllm_image: null\n")

    _invoke(monkeypatch, entry_point, package, config)

    assert captured.vllm


def test_clef_resolves_relative_cache_from_config_symlink_target(monkeypatch, tmp_path):
    module, entry_point = _entry_point(monkeypatch, "clef-server", "clef_server")
    captured = _capture_startup(monkeypatch, module, "clef_server", 8120)
    target = tmp_path / "configs" / "clef.yaml"
    target.parent.mkdir()
    target.write_text("model_cache: ./weights\n")
    link = tmp_path / "linked.yaml"
    link.symlink_to(target)

    _invoke(monkeypatch, entry_point, "clef_server", link)

    assert captured.cache == target.parent / "weights"
