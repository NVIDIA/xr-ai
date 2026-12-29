# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Sample model-server composition, scoped lifecycle, and service runtime tests."""
from __future__ import annotations

import importlib
import importlib.util
import os.path
import re
import signal
import subprocess
import sys
from pathlib import Path
from urllib.parse import urlsplit

import pytest
import yaml
from _helpers_model_servers import (
    foreground_stack_stub,
    inspect_model_launch,
    load_model_launcher,
    model_service_defaults,
    profile_names,
    profile_root,
    run_model_inspection,
)
from xr_ai_launcher import Process
from xr_ai_models import load_models_config
from xr_ai_sample_helpers.service_config_overrides import temporary_service_configs

_REPO_ROOT = Path(__file__).resolve().parents[1]

_OMNI_PATH = (
    _REPO_ROOT
    / "services/nemotron-omni-llm/nemotron_omni_llm_server/__main__.py"
)
_OMNI_SPEC = importlib.util.spec_from_file_location("nemotron_omni_main", _OMNI_PATH)
assert _OMNI_SPEC and _OMNI_SPEC.loader
_omni = importlib.util.module_from_spec(_OMNI_SPEC)
_OMNI_SPEC.loader.exec_module(_omni)

_NANO_PATH = (
    _REPO_ROOT
    / "services/nemotron3-nano-llm/nemotron3_nano_llm_server/__main__.py"
)
_NANO_SPEC = importlib.util.spec_from_file_location("nemotron3_nano_main", _NANO_PATH)
assert _NANO_SPEC and _NANO_SPEC.loader
_nano = importlib.util.module_from_spec(_NANO_SPEC)
_NANO_SPEC.loader.exec_module(_nano)

_EMBEDDING_PATH = (
    _REPO_ROOT / "services/embedding-server/embedding_server/__main__.py"
)
_EMBEDDING_SPEC = importlib.util.spec_from_file_location(
    "embedding_server_main", _EMBEDDING_PATH
)
assert _EMBEDDING_SPEC and _EMBEDDING_SPEC.loader
_embedding = importlib.util.module_from_spec(_EMBEDDING_SPEC)
_EMBEDDING_SPEC.loader.exec_module(_embedding)


_VLLM_PROJECTS = [
    ("vlm-server", "vlm_server"),
    ("embedding-server", "embedding_server"),
    ("nemotron-omni-llm", "nemotron_omni_llm_server"),
    ("nemotron3-nano-llm", "nemotron3_nano_llm_server"),
]


@pytest.mark.parametrize("project, package", _VLLM_PROJECTS)
@pytest.mark.parametrize("argv,code", [
    (["--help"], 0), (["--confg", "custom.yaml"], 2), (["--conf", "custom.yaml"], 2),
    (["--config", "custom.yaml", "--typo"], 2),
])
def test_vllm_cli_rejects_invalid_arguments_before_serving(project, package, argv, code, tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(_REPO_ROOT / "services" / project))
    monkeypatch.chdir(tmp_path)
    (tmp_path / "custom.yaml").write_text("model: test\n")
    server = importlib.import_module(f"{package}.__main__")
    monkeypatch.setattr(sys, "argv", [package, *argv])
    monkeypatch.setattr(server, "setup_logging", lambda *_a, **_kw: pytest.fail("started setup"))
    monkeypatch.setattr(server, "serve", lambda **_kw: pytest.fail("must not start a server"))
    monkeypatch.setattr(server, "resolve_model_cache", lambda *_a, **_kw: pytest.fail("must not prepare inference"))
    with pytest.raises(SystemExit) as exit_info:
        server.run()
    assert exit_info.value.code == code


@pytest.mark.parametrize("project, package", _VLLM_PROJECTS)
def test_vllm_cli_applies_yaml_over_packaged_defaults(project, package, tmp_path, monkeypatch):
    project_dir = _REPO_ROOT / "services" / project
    monkeypatch.syspath_prepend(str(project_dir))
    monkeypatch.chdir(tmp_path)
    server = importlib.import_module(f"{package}.__main__")
    monkeypatch.setattr(sys, "argv", [package, "--ready-file", "ready"])
    config, directory, ready = server._load_config()
    defaults = yaml.safe_load((project_dir / package / "default.yaml").read_text())
    defaults = {key: value for key, value in defaults.items() if value is not None}
    assert config == defaults | {"model_cache": str((_REPO_ROOT / "models").resolve())}
    assert (directory / config["model_cache"]).resolve() == (_REPO_ROOT / "models").resolve()
    assert ready == Path("ready")
    monkeypatch.setattr(sys, "argv", [package, "--config", str(directory / "default.yaml")])
    assert server._load_config() == (defaults, directory, None)

    explicit = tmp_path / "custom.yaml"
    explicit.write_text("port: 9876\nmodel_cache: cache\n")
    monkeypatch.setattr(sys, "argv", [package, f"--config={explicit}"])
    # Explicit standalone files keep the defaults reviewed in #808.
    standalone = defaults | {
        "vlm_server": {"enforce_eager": False, "async_scheduling": False,
                       "max_images_per_prompt": 1, "mm_encoder_tp_mode": None},
        "embedding_server": {"enforce_eager": False},
        "nemotron_omni_llm_server": {"max_model_len": 131072, "video_num_frames": 256},
        "nemotron3_nano_llm_server": {},
    }[package] | {"vllm_backend": "pip"}
    merged = standalone | {"port": 9876, "model_cache": "cache"}
    assert server._load_config() == (merged, tmp_path, None)

    config_dir = tmp_path / "profiles"
    config_dir.mkdir()
    config_path = config_dir / "partial.yaml"
    config_path.write_text("port: 9876\n")
    monkeypatch.setattr(sys, "argv", [package, "--config", str(config_path), "--ready-file=ready"])
    config, directory, ready = server._load_config()
    assert directory == config_dir and ready == Path("ready")
    default_cache = str((_REPO_ROOT / "models").resolve())
    assert config == standalone | {"port": 9876, "model_cache": default_cache}

    config_path.write_text("{}")
    config, directory, ready = server._load_config()
    assert config == standalone | {"model_cache": default_cache}
    monkeypatch.setattr(sys, "argv", [package, "--config", "missing.yaml"])
    with pytest.raises(SystemExit, match="2"):
        server._load_config()


@pytest.mark.parametrize("project, package", _VLLM_PROJECTS)
@pytest.mark.parametrize("config, expected", [
    pytest.param(None, "docker", id="packaged"),
    pytest.param({}, "pip", id="omitted-backend"),
    pytest.param({"vllm_backend": "docker"}, "docker", id="explicit-docker"),
    pytest.param({"vllm_backend": "pip"}, "pip", id="explicit-pip"),
])
def test_vllm_cli_selects_backend(project, package, config, expected, tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(_REPO_ROOT / "services" / project))
    monkeypatch.chdir(tmp_path)
    server = importlib.import_module(f"{package}.__main__")
    argv = [package]
    if config is not None:
        (tmp_path / "custom.yaml").write_text(yaml.safe_dump(config))
        argv += ["--config", "custom.yaml"]
    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.setattr(server, "setup_logging", lambda *_a, **_kw: None)
    monkeypatch.setattr(server, "resolve_model_cache", lambda *_a, **_kw: tmp_path)
    monkeypatch.setattr(server, "setup_hf_env", lambda *_a: None)
    if hasattr(server, "gpu_compute_major"):
        monkeypatch.setattr(server, "gpu_compute_major", lambda: 12)
    if hasattr(server, "gpu_is_dgx_spark"):
        monkeypatch.setattr(server, "gpu_is_dgx_spark", lambda: False)
    if package == "nemotron3_nano_llm_server":
        (tmp_path / "nano_v3_reasoning_parser.py").touch()
        monkeypatch.setenv("CUDA_HOME", str(tmp_path))
        monkeypatch.setenv("MAX_JOBS", "1")
    backends = []
    monkeypatch.setattr(server, "serve", lambda **kwargs: backends.append(kwargs["backend"]))

    server.run()

    assert backends == [expected]


def test_vlm_override_replaces_the_entire_mapping(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(_REPO_ROOT / "services/vlm-server"))
    server = importlib.import_module("vlm_server.__main__")
    override = tmp_path / "custom.yaml"
    override.write_text("hf_overrides: {custom: true}\n")
    monkeypatch.setattr(sys, "argv", ["vlm_server", "--config", str(override)])
    config, _, _ = server._load_config()
    assert config["hf_overrides"] == {"custom": True}
    assert config["max_images_per_prompt"] == 1


@pytest.mark.parametrize("project, package", _VLLM_PROJECTS)
@pytest.mark.parametrize("contents, diagnostic", [
    ("[", "could not read config"),
    ("[]", "must contain a YAML mapping"),
    ("null", "must contain a YAML mapping"),
    ("bad_setting: yes", "unknown settings: bad_setting"),
    ("model_cache: []", "model_cache must be a non-empty string"),
    ("port: true", "port must be an integer"),
    ("vllm_backend: unknown", "vllm_backend must be"),
    ("vllm_image: []", "vllm_image must be a non-empty string"),
    ("served_model_name: ' '", "served_model_name must be a non-empty string"),
])
def test_vllm_rejects_invalid_config_before_serving(
    project, package, contents, diagnostic, tmp_path, monkeypatch, capsys,
):
    monkeypatch.syspath_prepend(str(_REPO_ROOT / "services" / project))
    server = importlib.import_module(f"{package}.__main__")
    override = tmp_path / "invalid.yaml"
    docker = "vllm_backend: docker\n" if "vllm_image" in contents or "extra_pip" in contents else ""
    override.write_text(docker + contents)
    monkeypatch.setattr(sys, "argv", [package, "--config", str(override)])
    monkeypatch.setattr(server, "setup_logging", lambda *_a, **_kw: pytest.fail("started setup"))
    monkeypatch.setattr(server, "serve", lambda **_kw: pytest.fail("must not start a server"))
    with pytest.raises(SystemExit, match="2"):
        server.run()
    assert diagnostic in capsys.readouterr().err


@pytest.mark.parametrize("project, package, contents, diagnostic", [
    ("nemotron-omni-llm", "nemotron_omni_llm_server", "extra_pip: [5]", "extra_pip must be a list"),
    ("nemotron-omni-llm", "nemotron_omni_llm_server", "model_bf16: []", "model_bf16 must be a non-empty string"),
    ("nemotron3-nano-llm", "nemotron3_nano_llm_server", "parser_url: false", "parser_url must be a non-empty string"),
    ("nemotron3-nano-llm", "nemotron3_nano_llm_server", "model_ada: null", "model_ada must be a non-empty string"),
    ("embedding-server", "embedding_server", "model: ' '", "model must be a non-empty string"),
    ("vlm-server", "vlm_server", "hf_overrides: []", "hf_overrides must be a YAML mapping"),
])
def test_vllm_checks_service_options_before_setup(
    project, package, contents, diagnostic, tmp_path, monkeypatch, capsys,
):
    monkeypatch.syspath_prepend(str(_REPO_ROOT / "services" / project))
    server = importlib.import_module(f"{package}.__main__")
    override = tmp_path / "invalid.yaml"
    docker = "vllm_backend: docker\n" if "vllm_image" in contents or "extra_pip" in contents else ""
    override.write_text(docker + contents)
    monkeypatch.setattr(sys, "argv", [package, "--config", str(override)])
    monkeypatch.setattr(server, "setup_logging", lambda *_a, **_kw: pytest.fail("started setup"))
    with pytest.raises(SystemExit, match="2"):
        server.run()
    assert diagnostic in capsys.readouterr().err


@pytest.mark.parametrize("moe_backend", ["cutlass", None])
def test_omni_only_forwards_configured_moe_backend(
    monkeypatch: pytest.MonkeyPatch,
    moe_backend: str | None,
) -> None:
    captured: dict[str, object] = {}
    monkeypatch.setattr(_omni, "setup_logging", lambda *_a, **_k: None)
    monkeypatch.setattr(
        _omni,
        "_load_config",
        lambda: (
            {"moe_backend": moe_backend} if moe_backend is not None else {},
            Path("."),
            None,
        ),
    )
    monkeypatch.setattr(_omni, "resolve_model_cache", lambda *_a, **_k: Path("models"))
    monkeypatch.setattr(_omni, "setup_hf_env", lambda *_a, **_k: None)
    monkeypatch.setattr(_omni, "gpu_compute_major", lambda: 10)
    monkeypatch.setattr(_omni, "serve", lambda **kwargs: captured.update(kwargs))

    _omni.run()

    args = captured["extra_serve_args"]
    if moe_backend is None:
        assert "--moe-backend" not in args
    else:
        assert args[args.index("--moe-backend") + 1] == moe_backend


@pytest.mark.parametrize(
    ("compute_major", "spark_uma", "expected_seqs"),
    [
        (8, False, "384"),
        (12, False, "384"),
        (12, True, "4"),
    ],
)
def test_omni_applies_spark_sequence_default(
    monkeypatch: pytest.MonkeyPatch,
    compute_major: int,
    spark_uma: bool,
    expected_seqs: str,
) -> None:
    captured: dict[str, object] = {}
    monkeypatch.setattr(_omni, "setup_logging", lambda *_a, **_k: None)
    monkeypatch.setattr(
        _omni,
        "_load_config",
        lambda: ({}, Path("."), None),
    )
    monkeypatch.setattr(_omni, "resolve_model_cache", lambda *_a, **_k: Path("models"))
    monkeypatch.setattr(_omni, "setup_hf_env", lambda *_a, **_k: None)
    monkeypatch.setattr(_omni, "gpu_compute_major", lambda: compute_major)
    monkeypatch.setattr(_omni, "gpu_is_dgx_spark", lambda: spark_uma)
    monkeypatch.setattr(_omni, "serve", lambda **kwargs: captured.update(kwargs))

    _omni.run()

    args = captured["extra_serve_args"]
    assert args[args.index("--max-num-seqs") + 1] == expected_seqs
    assert args[args.index("--gpu-memory-utilization") + 1] == "0.85"
    assert "--kv-cache-memory-bytes" not in args
    assert captured["extra_pip"] == []


@pytest.mark.parametrize(
    ("compute_major", "spark_uma", "expected_seqs"),
    [
        (8, False, "8"),
        (12, True, "4"),
    ],
)
def test_nano_standalone_applies_spark_sequence_default(
    monkeypatch: pytest.MonkeyPatch,
    compute_major: int,
    spark_uma: bool,
    expected_seqs: str,
) -> None:
    captured: dict[str, object] = {}
    monkeypatch.setattr(sys, "argv", ["server"])
    monkeypatch.setattr(_nano, "setup_logging", lambda *_a, **_k: None)
    monkeypatch.setattr(_nano, "resolve_model_cache", lambda *_a, **_k: Path("models"))
    monkeypatch.setattr(_nano, "setup_hf_env", lambda *_a, **_k: None)
    monkeypatch.setattr(_nano, "gpu_compute_major", lambda: compute_major)
    monkeypatch.setattr(_nano, "gpu_is_dgx_spark", lambda: spark_uma)
    monkeypatch.setattr(
        _nano,
        "_ensure_reasoning_parser",
        lambda *_a, **_k: Path("parser.py"),
    )
    monkeypatch.setattr(_nano, "serve", lambda **kwargs: captured.update(kwargs))

    _nano.run()

    args = captured["extra_serve_args"]
    assert args[args.index("--max-num-seqs") + 1] == expected_seqs


@pytest.mark.parametrize("spark_uma", [False, True])
def test_omni_forwards_explicit_memory_settings(monkeypatch, tmp_path, spark_uma):
    captured = {}
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump({
        "kv_cache_memory_bytes": 123456789, "gpu_memory_utilization": 0.31, "spark_uma": spark_uma,
    }))
    monkeypatch.setattr(sys, "argv", ["omni", "--config", str(config_path)])
    monkeypatch.setattr(_omni, "setup_logging", lambda *_a, **_k: None)
    monkeypatch.setattr(_omni, "resolve_model_cache", lambda *_a, **_k: Path("models"))
    monkeypatch.setattr(_omni, "setup_hf_env", lambda *_a, **_k: None)
    monkeypatch.setattr(_omni, "gpu_compute_major", lambda: 12)
    monkeypatch.setattr(_omni, "gpu_is_dgx_spark", lambda: False)
    monkeypatch.setattr(_omni, "serve", lambda **kwargs: captured.update(kwargs))

    _omni.run()

    args = captured["extra_serve_args"]
    cache_index = args.index("--kv-cache-memory-bytes")
    assert args[cache_index + 1] == "123456789"
    memory_index = args.index("--gpu-memory-utilization")
    assert args[memory_index + 1] == "0.31"
    assert captured["spark_uma"] is spark_uma


def test_embedding_default_cache_tracks_service_depth(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    resolved: list[Path] = []
    captured: dict[str, object] = {}
    project = _REPO_ROOT / "services/embedding-server"

    def resolve_cache(_cfg: dict, yaml_dir: Path, *, default: str) -> Path:
        path = Path(os.path.normpath(yaml_dir / default))
        resolved.append(path)
        return path

    monkeypatch.setattr(_embedding, "setup_logging", lambda *_a, **_k: None)
    monkeypatch.setattr(_embedding, "_load_config", lambda: ({}, project, None))
    monkeypatch.setattr(_embedding, "resolve_model_cache", resolve_cache)
    monkeypatch.setattr(_embedding, "setup_hf_env", lambda *_a, **_k: None)
    monkeypatch.setattr(_embedding, "serve", lambda **kwargs: captured.update(kwargs))

    _embedding.run()

    assert resolved == [_REPO_ROOT / "models"]
    assert captured["model"] == "nvidia/Nemotron-3-Embed-1B-BF16"


@pytest.mark.parametrize("backend", ["pip", "docker"])
@pytest.mark.parametrize("attention_backend", [None, "TRITON_ATTN", "FLASH_ATTN"])
def test_embedding_only_forwards_configured_attention_backend(
    monkeypatch: pytest.MonkeyPatch, backend: str, attention_backend: str | None,
) -> None:
    captured: dict[str, object] = {}
    config = {"vllm_backend": backend}
    if attention_backend is not None:
        config["attention_backend"] = attention_backend
    monkeypatch.setattr(_embedding, "setup_logging", lambda *_a, **_k: None)
    monkeypatch.setattr(_embedding, "_load_config", lambda: (config, Path("."), None))
    monkeypatch.setattr(_embedding, "resolve_model_cache", lambda *_a, **_k: Path("models"))
    monkeypatch.setattr(_embedding, "setup_hf_env", lambda *_a, **_k: None)
    monkeypatch.setattr(_embedding, "serve", lambda **kwargs: captured.update(kwargs))

    _embedding.run()

    assert captured["backend"] == backend
    args = captured["extra_serve_args"]
    if attention_backend is None:
        assert "--attention-backend" not in args
    else:
        assert args[args.index("--attention-backend") + 1] == attention_backend


def test_embedding_launches_default_model_with_existing_endpoint(monkeypatch):
    captured = {}
    monkeypatch.setattr(sys, "argv", ["server"])
    monkeypatch.setattr(_embedding, "setup_logging", lambda *_a, **_k: None)
    monkeypatch.setattr(
        _embedding,
        "resolve_model_cache",
        lambda *_a, **_k: Path("models"),
    )
    monkeypatch.setattr(_embedding, "setup_hf_env", lambda *_a, **_k: None)
    monkeypatch.setattr(_embedding, "serve", lambda **kwargs: captured.update(kwargs))

    _embedding.run()

    assert captured["model"] == "nvidia/Nemotron-3-Embed-1B-BF16"
    assert captured["port"] == 8109
    args = captured["extra_serve_args"]
    assert args[args.index("--served-model-name") + 1] == "embed"


_SAMPLES = {
    "conversation-example": (
        "speaker_stt", "pocket_tts_server", "nemotron_omni_llm_server", "vlm_server", "clef_server",
    ),
    "procedure-capture-guide": ("stt_server", "pocket_tts_server", "nemotron_omni_llm_server", "vlm_server"),
    "simple-vlm-example": ("speaker_stt", "pocket_tts_server", "vlm_server"),
    "lab-instrument-monitoring": ("speaker_stt", "pocket_tts_server", "nemotron_omni_llm_server", "vlm_server"),
    "tea-making-sample": (
        "speaker_stt", "pocket_tts_server", "nemotron_omni_llm_server", "clef_server", "embedding_server",
    ),
    "xr-render-demo": ("speaker_stt", "pocket_tts_server", "nemotron_omni_llm_server", "vlm_server"),
}


@pytest.mark.parametrize("sample,profile", [
    pytest.param(sample, profile, id=f"{sample}-{profile}")
    for sample in _SAMPLES
    for profile in profile_names(_REPO_ROOT / "agent-samples" / sample / "model-servers")
])
def test_sample_profiles_match_deployment(sample, profile, monkeypatch):
    commands = _SAMPLES[sample]
    base = _REPO_ROOT / "agent-samples" / sample / "model-servers"
    root = profile_root(base)
    profile_data = yaml.safe_load((root / f"{profile}.yaml").read_text(encoding="utf-8"))
    configs = []
    launched = []

    def inspect(processes):
        launched.extend(processes)
        assert tuple(process.name for process in processes) == commands
        assert tuple(process.command.name for process in processes) == commands
        assert all(process.launch_mode == "own" for process in processes)
        for process in processes:
            overrides = dict(profile_data.get(process.name, {}))
            if "model_cache" in overrides:
                overrides["model_cache"] = str((root / overrides["model_cache"]).resolve())
            if overrides:
                assert process.config.name == f"{process.name}.yaml"
                assert yaml.safe_load(process.config.read_text()) == overrides
            else:
                assert process.config is None
            configs.append({**model_service_defaults(process.name), **overrides})

    inspect_model_launch(base, profile, monkeypatch, inspect)
    assert all(process.config is None or not process.config.exists() for process in launched)
    ports = {config["port"] for config in configs}
    assert len(ports) == len(launched)
    model_file = "models.local.json" if sample == "tea-making-sample" else "models.json"
    models = load_models_config(base.parent / "yaml" / model_file)
    for spec in models.entries.values():
        endpoint = urlsplit(spec.endpoint.base_url)
        assert endpoint.hostname in {"localhost", "127.0.0.1"}
        assert endpoint.port in ports


@pytest.mark.parametrize("sample", _SAMPLES)
@pytest.mark.parametrize("argv,code", [
    (["--help"], 0),
    (["--stop"], 2),
    (["--models", "x"], 2),
    (["--allow-anonymous"], 2),
    (["--gpu", "dual_48G_ada"], 2),
    (["--gpu-profile", "../dual_48G_ada"], 2),
])
def test_cli_help_and_removed_options_do_not_touch_servers(monkeypatch, sample, argv, code):
    launcher = load_model_launcher(_REPO_ROOT / "agent-samples" / sample / "model-servers")
    monkeypatch.setattr(launcher, "run_stack", lambda *_a, **_kw: pytest.fail("must not touch services"))
    monkeypatch.setattr(launcher, "detect_gpu_config", lambda: pytest.fail("must not detect GPU"))
    monkeypatch.setattr(sys, "argv", ["models", *argv])
    with pytest.raises(SystemExit) as error:
        launcher.run_with_signal_shutdown(launcher.main())
    assert error.value.code == code


def _repository_yaml_paths(root: Path) -> list[Path]:
    paths: list[Path] = []
    for path in root.rglob("*.yaml"):
        relative_parts = path.relative_to(root).parts
        if relative_parts[:1] == ("apps",) or ".venv" in relative_parts:
            continue
        paths.append(path)
    return sorted(paths)


def test_all_shipped_vllm_images_track_dispatcher_default() -> None:
    configured_images: dict[Path, str] = {}
    for path in _repository_yaml_paths(_REPO_ROOT):
        config = yaml.safe_load(path.read_text())
        if isinstance(config, dict) and "vllm_image" in config:
            configured_images[path] = config["vllm_image"]

    assert configured_images
    assert set(configured_images.values()) == {_nano.DEFAULT_IMAGE}


def test_workflow_vllm_images_track_dispatcher_default() -> None:
    images = {
        path: re.findall(r"nvcr\.io/nvidia/vllm:[\w.-]+(?:@sha256:[0-9a-f]+)?", path.read_text())
        for path in (_REPO_ROOT / ".github" / "workflows").glob("*.yml")
    }
    assert any(images.values()), "Expected a vLLM image in the workflows"
    for path, references in images.items():
        for image in references:
            assert image == _nano.DEFAULT_IMAGE, path


def test_repository_yaml_paths_exclude_apps_and_virtual_environments(
    tmp_path: Path,
) -> None:
    included = tmp_path / "services" / "server.yaml"
    nested_apps = tmp_path / "services" / "apps" / "helper.yaml"
    app = tmp_path / "apps" / "private-app" / "config.yaml"
    virtualenv = tmp_path / "services" / "worker" / ".venv" / "config.yaml"
    for path in (included, nested_apps, app, virtualenv):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("enabled: true\n")

    assert _repository_yaml_paths(tmp_path) == sorted((included, nested_apps))


def test_magpie_source_stack_shuts_down_its_live_listener(tmp_path, monkeypatch):
    import asyncio

    from xr_ai_launcher import Process, run_stack

    from _helpers_subprocess import health_ok, pick_free_port, port_is_free

    port = pick_free_port()
    config = tmp_path / "magpie.yaml"
    config.write_text(yaml.safe_dump({
        "host": "127.0.0.1", "port": port, "device": "cpu",
        "model": "local", "model_cache": "cache",
    }))
    (tmp_path / "torch.py").touch()
    models = tmp_path / "nemo/collections/tts/models"
    models.mkdir(parents=True)
    (models / "magpietts.py").write_text(
        "class MagpieTTSModel:\n"
        "    @classmethod\n"
        "    def from_pretrained(cls, name): return cls()\n"
        "    def eval(self): pass\n"
    )
    executable_dir = tmp_path / "bin"
    executable_dir.mkdir()
    executable = executable_dir / "magpie_tts_server"
    executable.write_text(
        f"#!{sys.executable}\n"
        "from magpie_tts_server.__main__ import run\n"
        "run()\n"
    )
    executable.chmod(0o755)
    paths = [str(tmp_path), str(_REPO_ROOT / "services/magpie-tts"), os.environ.get("PYTHONPATH", "")]
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(filter(None, paths)))

    async def launch():
        async with run_stack([Process("magpie_tts_server", command=str(executable), config=config)]):
            assert health_ok(port)

    asyncio.run(launch())
    assert port_is_free(port)


@pytest.mark.parametrize("cache_override", [False, True])
def test_clef_sample_profile_resolves_cache(tmp_path, monkeypatch, cache_override):
    monkeypatch.syspath_prepend(str(_REPO_ROOT / "services" / "clef-server"))
    clef = importlib.import_module("clef_server._config")
    profile = tmp_path / "profiles"
    profile.mkdir()
    settings = {"device": "cuda:1"}
    if cache_override:
        settings["model_cache"] = "../weights"
    (profile / "local.yaml").write_text(yaml.safe_dump({"clef_server": settings}))
    declared = [Process("clef_server", "/opt/bin/clef_server")]

    with temporary_service_configs(profile, "local", declared) as (process,):
        assert process.config.parent != profile
        config = clef.load_config(process.config)

    assert config.device == "cuda:1"
    assert config.model_cache == (tmp_path / "weights" if cache_override else clef.load_config().model_cache)


@pytest.mark.parametrize("sample", _SAMPLES)
@pytest.mark.parametrize("explicit", [True, False])
def test_sample_passes_only_nonempty_overrides(tmp_path, monkeypatch, explicit, sample):
    launcher = load_model_launcher(_REPO_ROOT / "agent-samples" / sample / "model-servers")
    commands = _SAMPLES[sample]
    overrides = {"model_cache": "../models", "custom": {"typed": [False, "001", 1.5]}}
    profile = {commands[-1]: overrides, commands[0]: {}}
    (tmp_path / "local.yaml").write_text(yaml.safe_dump(profile, sort_keys=False))
    monkeypatch.setattr(launcher, "_PROFILES", tmp_path)
    monkeypatch.setattr(launcher, "setup_logging", lambda *_a, **_k: None)
    monkeypatch.setattr(launcher, "require_credentials", lambda *_a: None)

    def detect():
        if explicit:
            pytest.fail("explicit profile must bypass detection")
        return "local"

    def launch(processes):
        assert [p.command.name for p in processes] == list(commands)
        assert all(p.config is None for p in processes[:-1])
        config = processes[-1].config
        assert config.is_absolute()
        assert config.name == f"{commands[-1]}.yaml"
        assert yaml.safe_load(config.read_text()) == {
            **overrides, "model_cache": str(tmp_path.parent / "models"),
        }
        files.append(config)

    files = []
    monkeypatch.setattr(launcher, "detect_gpu_config", detect)
    monkeypatch.setattr(launcher, "run_stack", foreground_stack_stub(launch))
    run_model_inspection(launcher, ["--gpu-profile", "local"] if explicit else [])
    assert len(files) == 1 and not files[0].parent.exists()


@pytest.mark.parametrize(("body", "message"), [
    ("- speaker_stt", "expected a mapping"),
    ("[", "could not read model profile"),
    ("speaker_stt: []", "overrides must be a mapping"),
    ("speaker_stt: null", "overrides must be a mapping"),
    ("speaker_stt: {model_cache: false}", "model_cache must be a non-empty path"),
    ("speaker_stt: {}\nspeaker_stt: {}", "duplicate service"),
    ("7: {}", "service names must be strings"),
    ("../outside: {}", "unknown model services"),
])
def test_invalid_profile_is_rejected_before_startup(body, message, tmp_path, monkeypatch, capsys):
    base = _REPO_ROOT / "agent-samples" / "simple-vlm-example" / "model-servers"
    launcher = load_model_launcher(base)
    (tmp_path / "local.yaml").write_text(body)
    monkeypatch.setattr(launcher, "_PROFILES", tmp_path)
    monkeypatch.setattr(launcher, "setup_logging", lambda *_a, **_kw: pytest.fail("must not start logging"))
    monkeypatch.setattr(launcher, "require_credentials", lambda *_a: pytest.fail("must not check credentials"))
    monkeypatch.setattr(launcher, "run_stack", lambda *_a: pytest.fail("must not touch services"))
    monkeypatch.setattr(sys, "argv", ["models", "--gpu-profile", "local"])

    with pytest.raises(SystemExit, match="2"):
        launcher.run_with_signal_shutdown(launcher.main())
    assert message in capsys.readouterr().err


def test_profile_override_files_are_removed_on_stack_exception(tmp_path):
    from xr_ai_launcher import Process

    (tmp_path / "local.yaml").write_text("depth: {port: 8123}")
    processes = (Process("depth", command="/opt/example/serve-depth"),)
    with (
        pytest.raises(RuntimeError, match="service failed"),
        temporary_service_configs(tmp_path, "local", processes) as launched,
    ):
        config = launched[0].config
        assert config.name == "depth.yaml" and config.is_file()
        raise RuntimeError("service failed")
    assert not config.parent.exists()


@pytest.mark.parametrize("signum", [signal.SIGINT, signal.SIGTERM])
def test_profile_override_files_are_removed_when_model_startup_is_interrupted(tmp_path, signum):
    (tmp_path / "local.yaml").write_text("depth: {port: 8123}")
    script = """
import asyncio
import signal
import sys
from pathlib import Path

from xr_ai_sample_helpers.service_config_overrides import temporary_service_configs
from xr_ai_sample_helpers.shutdown import run_with_signal_shutdown
from xr_ai_launcher import Process

signum = int(sys.argv[2])

async def start_models():
    services = (Process("depth", command="/opt/example/serve-depth"),)
    with temporary_service_configs(Path(sys.argv[1]), "local", services) as processes:
        config = processes[0].config
        assert config.is_file()
        print(config.parent, flush=True)
        try:
            signal.raise_signal(signum)
            await asyncio.Future()
        finally:
            signal.raise_signal(signum)
            await asyncio.sleep(0.01)
            print("finished cleanup", flush=True)

run_with_signal_shutdown(start_models())
"""
    result = subprocess.run(
        [sys.executable, "-I", "-c", script, str(tmp_path), str(int(signum))],
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert result.returncode == 0, result.stderr
    config_dir, cleanup = result.stdout.splitlines()
    assert cleanup == "finished cleanup"
    assert not Path(config_dir).exists()


@pytest.mark.parametrize("name", ["../outside", "/usr/bin/service"])
def test_profile_rejects_paths_as_service_names(tmp_path, name):
    from xr_ai_launcher import Process

    (tmp_path / "local.yaml").write_text("{}")
    with pytest.raises(ValueError, match="safe filenames"):
        with temporary_service_configs(tmp_path, "local", (Process(name, command="/opt/serve-depth"),)):
            pytest.fail("unsafe names cannot select a profile override file")


def test_profile_cannot_select_a_symbolic_link(tmp_path):
    path = tmp_path / "profiles"
    path.mkdir()
    outside = tmp_path / "outside.yaml"
    outside.write_text("{}")
    (path / "linked.yaml").symlink_to(outside)
    with pytest.raises(ValueError, match="unknown GPU profile"):
        with temporary_service_configs(path, "linked", ()):
            pytest.fail("symlink profile must not be opened")
