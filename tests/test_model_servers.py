# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Sample model-server composition, scoped lifecycle, and service runtime tests."""
from __future__ import annotations

import importlib
import importlib.util
import os.path
import re
import sys
from pathlib import Path
from urllib.parse import urlsplit

import pytest
import yaml
from _helpers_model_servers import profile_names
from xr_ai_model_server_stack import _stack, run_model_stack
from xr_ai_models import load_models_config

_REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def isolate_stack_logging(monkeypatch, tmp_path):
    log_file = tmp_path / "logs" / "orchestrator.log"
    log_file.parent.mkdir()
    monkeypatch.setattr(_stack, "setup_logging", lambda *_a, **_kw: log_file)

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
    monkeypatch.setattr(server, "setup_logging", lambda *_a, **_kw: None)
    monkeypatch.setattr(server, "serve", lambda **_kw: pytest.fail("must not start a server"))
    monkeypatch.setattr(server, "resolve_model_cache", lambda *_a, **_kw: pytest.fail("must not prepare inference"))
    with pytest.raises(SystemExit) as exit_info:
        server.run()
    assert exit_info.value.code == code


@pytest.mark.parametrize("project, package", _VLLM_PROJECTS)
def test_vllm_cli_uses_packaged_defaults_only_when_config_omitted(project, package, tmp_path, monkeypatch):
    project_dir = _REPO_ROOT / "services" / project
    monkeypatch.syspath_prepend(str(project_dir))
    monkeypatch.chdir(tmp_path)
    server = importlib.import_module(f"{package}.__main__")
    monkeypatch.setattr(sys, "argv", [package, "--ready-file", "ready"])
    config, directory, ready = server._load_config()
    assert config == yaml.safe_load((project_dir / package / "default.yaml").read_text())
    assert (directory / config["model_cache"]).resolve() == (_REPO_ROOT / "models").resolve()
    assert ready == Path("ready")

    explicit = tmp_path / "custom.yaml"
    explicit.write_text("port: 9876\nmodel_cache: cache\n")
    monkeypatch.setattr(sys, "argv", [package, f"--config={explicit}"])
    assert server._load_config() == ({"port": 9876, "model_cache": "cache"}, tmp_path, None)
    monkeypatch.setattr(sys, "argv", [package, "--config", str(explicit), "--ready-file=ready"])
    assert server._load_config() == ({"port": 9876, "model_cache": "cache"}, tmp_path, Path("ready"))
    monkeypatch.setattr(sys, "argv", [package, "--config", "missing.yaml"])
    with pytest.raises(SystemExit, match="2"):
        server._load_config()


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
    config_path = (
        _REPO_ROOT
        / "services/nemotron3-nano-llm/nemotron3_nano_llm_server/default.yaml"
    )
    config = yaml.safe_load(config_path.read_text())
    monkeypatch.setattr(_nano, "setup_logging", lambda *_a, **_k: None)
    monkeypatch.setattr(
        _nano, "_load_config", lambda: (config, config_path.parent, None)
    )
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
def test_omni_forwards_explicit_memory_settings(monkeypatch, spark_uma):
    captured = {}
    config_path = _OMNI_PATH.with_name("default.yaml")
    config = yaml.safe_load(config_path.read_text())
    config.update(kv_cache_memory_bytes=123456789, gpu_memory_utilization=0.31, spark_uma=spark_uma)
    monkeypatch.setattr(_omni, "setup_logging", lambda *_a, **_k: None)
    monkeypatch.setattr(
        _omni,
        "_load_config",
        lambda: (config, config_path.parent, None),
    )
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


@pytest.mark.parametrize("value", [True, 0, -1, "invalid"])
def test_omni_rejects_invalid_explicit_kv_cache(
    monkeypatch: pytest.MonkeyPatch,
    value: object,
) -> None:
    monkeypatch.setattr(_omni, "setup_logging", lambda *_a, **_k: None)
    monkeypatch.setattr(
        _omni,
        "_load_config",
        lambda: ({"kv_cache_memory_bytes": value}, Path("."), None),
    )
    monkeypatch.setattr(_omni, "resolve_model_cache", lambda *_a, **_k: Path("models"))
    monkeypatch.setattr(_omni, "setup_hf_env", lambda *_a, **_k: None)
    monkeypatch.setattr(_omni, "gpu_compute_major", lambda: 12)

    with pytest.raises(SystemExit, match="1"):
        _omni.run()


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
    config_path = _EMBEDDING_PATH.with_name("default.yaml")
    config = yaml.safe_load(config_path.read_text())
    monkeypatch.setattr(_embedding, "setup_logging", lambda *_a, **_k: None)
    monkeypatch.setattr(
        _embedding,
        "_load_config",
        lambda: (config, config_path.parent, None),
    )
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
def test_sample_profiles_match_deployment(tmp_path, sample, profile):
    services = _SAMPLES[sample]
    base = _REPO_ROOT / "agent-samples" / sample / "model-servers"
    spec = importlib.util.spec_from_file_location("sample_models", base / "main.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    configs = _stack._configs(base, module._SERVERS, profile)
    processes = _stack._processes(base, module._SERVERS, configs, tmp_path)
    assert tuple(process.name for process in processes) == services
    model_file = "models.local.json" if sample == "tea-making-sample" else "models.json"
    models = load_models_config(base.parent / "yaml" / model_file)
    ports = {config["port"] for config in configs.values()}
    for spec in models.entries.values():
        endpoint = urlsplit(spec.endpoint.base_url)
        assert endpoint.hostname in {"localhost", "127.0.0.1"}
        assert endpoint.port in ports
    for process in processes:
        assert (Path(process.project) / "pyproject.toml").is_file()
        assert process.launch_mode == "persist"
        config = yaml.safe_load(Path(process.config).read_text())
        assert config["model_cache"] == str((_REPO_ROOT / "models").resolve())
        assert process.port == config["port"]


@pytest.fixture
def profile_base(tmp_path):
    base = tmp_path / "agent-samples/example/model-servers"
    (base / "yaml").mkdir(parents=True)
    return base


@pytest.fixture
def custom_profile(profile_base):
    base = profile_base
    (base / "yaml/custom.yaml").write_text("speaker_stt: {}\npocket_tts_server: {}\nvlm_server: {}\n")
    return base


_CUSTOM_SERVERS = (
    (_REPO_ROOT / "services/speaker-stt", "speaker_stt"),
    (_REPO_ROOT / "services/pocket-tts", "pocket_tts_server"),
    (_REPO_ROOT / "services/vlm-server", "vlm_server"),
)
_BATCH = ((_REPO_ROOT / "services/stt-server", "stt_server"),)
_CLEF = ((_REPO_ROOT / "services/clef-server", "clef_server"),)


def test_start_materializes_configs_through_readiness_and_does_not_stop(monkeypatch, custom_profile):
    monkeypatch.setattr(_stack, "detect_gpu_config", lambda: "custom")
    credentials = []
    monkeypatch.setattr(_stack, "require_credentials", lambda name: credentials.append(name))
    monkeypatch.setattr(_stack, "stop_persistent_servers", lambda *_a: pytest.fail("start must not sweep servers"))
    launched = []
    def launch(processes, root, *, exit_after_ready):
        assert root == custom_profile
        assert exit_after_ready is True
        assert [p.name for p in processes] == ["speaker_stt", "pocket_tts_server", "vlm_server"]
        for process in processes:
            assert Path(process.config).is_file()
            launched.append(Path(process.config))
    monkeypatch.setattr(_stack, "run_stack", launch)
    run_model_stack(custom_profile, _CUSTOM_SERVERS)
    assert credentials == ["HF_TOKEN"]
    assert launched and not any(path.exists() for path in launched)


def test_stop_failure_is_reported(monkeypatch, custom_profile):
    monkeypatch.setattr(_stack, "stop_persistent_servers", lambda *_a: False)
    with pytest.raises(RuntimeError, match="could not be stopped"):
        run_model_stack(custom_profile, _CUSTOM_SERVERS, stop=True, gpu_profile="custom")


def test_default_stop_needs_no_gpu_or_credentials(monkeypatch, custom_profile):
    from xr_ai_launcher import GPUInventoryError

    monkeypatch.delenv("HF_TOKEN", raising=False)
    def failed_inventory():
        raise GPUInventoryError("nvidia-smi unavailable")
    monkeypatch.setattr(_stack, "detect_gpu_config", failed_inventory)
    monkeypatch.setattr(_stack, "require_credentials", lambda *_a: pytest.fail("stop required credentials"))
    monkeypatch.setattr(_stack, "run_stack", lambda *_a, **_kw: pytest.fail("stop launched servers"))
    stopped = []
    monkeypatch.setattr(_stack, "stop_persistent_servers", lambda targets: stopped.extend(targets) or True)
    run_model_stack(custom_profile, _CUSTOM_SERVERS, stop=True)
    assert stopped == [("speaker_stt", 8102), ("pocket_tts_server", 8105), ("vlm_server", 8100)]


def test_failed_readiness_retains_private_merged_configs_without_credentials(monkeypatch, capsys, custom_profile):
    from xr_ai_launcher._failure import FailureContext, emit_failure_summary

    (custom_profile / "yaml/custom.yaml").write_text(
        "speaker_stt: {}\npocket_tts_server: {}\nvlm_server: {hf_token: inline-credential}\n",
    )
    monkeypatch.setenv("HF_TOKEN", "environment-credential")
    monkeypatch.setattr(_stack, "require_credentials", lambda *_a: None)
    captured = []
    def fail(processes, *_a, **_kw):
        captured.extend(Path(process.config) for process in processes)
        vlm = processes[-1]
        path = Path(vlm.config)
        assert yaml.safe_load(path.read_text())["hf_token"] == "inline-credential"
        emit_failure_summary(FailureContext(vlm.name, ("server", "--config", str(path)),
                                           Path(vlm.project), path), "readiness", returncode=1)
        raise SystemExit(1)
    monkeypatch.setattr(_stack, "run_stack", fail)
    with pytest.raises(SystemExit, match="1"):
        run_model_stack(custom_profile, _CUSTOM_SERVERS, gpu_profile="custom")
    assert captured
    for path in captured:
        assert path.is_file()
        assert path.parent.parent.name == "logs"
        assert path.parent.stat().st_mode & 0o777 == 0o700
        assert path.stat().st_mode & 0o777 == 0o600
        text = path.read_text()
        assert "credential" not in text
        config = yaml.safe_load(text)
        assert config["port"] in {8100, 8102, 8105}
    assert str(captured[-1]) in capsys.readouterr().err


def test_override_paths_and_ports_are_used_for_stop(monkeypatch, profile_base):
    monkeypatch.setattr(_stack, "detect_gpu_config", lambda: pytest.fail("explicit stop detected GPU"))
    monkeypatch.setattr(_stack, "require_credentials", lambda *_a: pytest.fail("stop required credentials"))
    (profile_base / "yaml/custom.yaml").write_text('stt_server:\n  port: 9213\n  model_cache: ../cache\n')
    config = _stack._configs(profile_base, _BATCH, "custom")["stt_server"]
    assert config["model_cache"] == str(profile_base / "cache")
    stopped = []
    monkeypatch.setattr(_stack, "stop_persistent_servers", lambda targets: stopped.extend(targets) or True)
    run_model_stack(profile_base, _BATCH, stop=True, gpu_profile="custom")
    assert stopped == [("stt_server", 9213)]


def test_clef_is_selected_with_service_defaults(tmp_path, profile_base):
    base = profile_base
    (base / "yaml/custom.yaml").write_text("clef_server: {device: cuda:1, port: 9210}\n")
    processes = _stack._processes(base, _CLEF, _stack._configs(base, _CLEF, "custom"), tmp_path)
    assert [(p.name, p.command, p.port, p.launch_mode) for p in processes] == [
        ("clef_server", "clef_server", 9210, "persist"),
    ]
    assert Path(processes[0].project) == _REPO_ROOT / "services/clef-server"
    config = yaml.safe_load(Path(processes[0].config).read_text())
    assert config["model_cache"] == str((_REPO_ROOT / "models").resolve())
    assert config["device"] == "cuda:1"


@pytest.mark.parametrize("profile,port", [(None, 8120), ("custom", 9210)])
def test_clef_stop_uses_selected_port(monkeypatch, profile_base, profile, port):
    (profile_base / "yaml/custom.yaml").write_text("clef_server: {port: 9210}\n")
    monkeypatch.setattr(_stack, "detect_gpu_config", lambda: pytest.fail("stop detected GPU"))
    monkeypatch.setattr(_stack, "require_credentials", lambda *_a: pytest.fail("stop required credentials"))
    stopped = []
    monkeypatch.setattr(_stack, "stop_persistent_servers", lambda targets: stopped.extend(targets) or True)
    run_model_stack(profile_base, _CLEF, stop=True, gpu_profile=profile)
    assert stopped == [("clef_server", port)]


@pytest.mark.parametrize("body", [
    "{}", "stt_server: []", "stt_server: {port: 0}", "stt_server: {port: true}",
    "stt_server: {port: 65536}", "stt_server: [", "stt_server: {model_cache: null}",
])
def test_invalid_profile_fails_before_any_lifecycle_action(profile_base, body):
    (profile_base / "yaml/custom.yaml").write_text(body)
    with pytest.raises(ValueError):
        _stack._configs(profile_base, _BATCH, "custom")


def test_colliding_ports_fail_before_start_or_stop(custom_profile, monkeypatch):
    (custom_profile / "yaml/custom.yaml").write_text(
        "speaker_stt: {}\npocket_tts_server: {port: 8102}\nvlm_server: {}\n",
    )
    monkeypatch.setattr(_stack, "run_stack", lambda *a, **kw: pytest.fail("started servers"))
    monkeypatch.setattr(_stack, "stop_persistent_servers", lambda *a: pytest.fail("stopped servers"))
    for stop in (False, True):
        with pytest.raises(ValueError, match="distinct ports"):
            run_model_stack(custom_profile, _CUSTOM_SERVERS, gpu_profile="custom", stop=stop)


def test_defaults_come_from_selected_service_without_importing_it(tmp_path):
    package = tmp_path / "standalone/new_model"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("raise AssertionError('inference imported')")
    (package / "default.yaml").write_text("port: 9411\nmodel_cache: ../../cache\n")
    config = _stack._configs(tmp_path, ((Path("standalone"), "new_model"),), None)["new_model"]
    assert config == {"port": 9411, "model_cache": str(tmp_path / "cache")}


@pytest.mark.parametrize("command", ["../outside", "nested.module", ""])
def test_invalid_package_name_cannot_select_a_config_path(tmp_path, command):
    with pytest.raises(ValueError, match="package names"):
        _stack._configs(tmp_path, ((tmp_path, command),), None)


def test_duplicate_commands_are_rejected_before_port_selection(tmp_path):
    with pytest.raises(ValueError, match="distinct"):
        _stack._configs(tmp_path, _BATCH * 2, None)


def test_unknown_profile_reports_choices(custom_profile):
    with pytest.raises(ValueError, match="unknown GPU profile.*available: custom"):
        _stack._configs(custom_profile, _CUSTOM_SERVERS, "../custom")


@pytest.mark.parametrize("sample", _SAMPLES)
@pytest.mark.parametrize("argv,code", [(["--help"], 0), (["--models", "x"], 2), (["--allow-anonymous"], 2)])
def test_cli_help_and_removed_options_do_not_touch_servers(monkeypatch, sample, argv, code):
    spec = importlib.util.spec_from_file_location(
        "sample_models", _REPO_ROOT / "agent-samples" / sample / "model-servers/main.py",
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "run_model_stack", lambda *_a, **_k: pytest.fail("must not touch services"))
    monkeypatch.setattr(sys, "argv", ["models", *argv])
    with pytest.raises(SystemExit) as error:
        module.run()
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


@pytest.mark.skipif(not Path("/proc/self/environ").exists(), reason="Linux process ownership")
def test_custom_magpie_stack_stops_only_its_marked_listener(profile_base, monkeypatch):
    import threading
    import time

    from xr_ai_launcher import _stack as launcher
    from xr_ai_vllm import _docker

    from _helpers_subprocess import health_ok, pick_free_port

    # Exercise the real CLI, exec-time environment, HTTP server and stop path
    # with a tiny NeMo stand-in instead of downloading weights.
    project = _REPO_ROOT / "services/magpie-tts"
    servers = ((project, "magpie_tts_server"),)
    port = pick_free_port()
    (profile_base / "yaml/custom.yaml").write_text(yaml.safe_dump({
        "magpie_tts_server": {"host": "127.0.0.1", "port": port, "device": "cpu",
                              "model": "local", "model_cache": "cache"},
    }))
    (profile_base / "torch.py").touch()
    models = profile_base / "nemo/collections/tts/models"
    models.mkdir(parents=True)
    (models / "magpietts.py").write_text(
        "class MagpieTTSModel:\n"
        "    @classmethod\n"
        "    def from_pretrained(cls, name): return cls()\n"
        "    def eval(self): pass\n"
    )
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(map(str, [profile_base, project])))
    monkeypatch.setattr(_stack, "require_credentials", lambda *_: None)
    # Use the launcher's python -m fallback in the test interpreter.
    monkeypatch.setattr(launcher.shutil, "which", lambda *_a, **_kw: None)
    launched = []
    spawn = launcher._spawn

    def capture(*args, **kwargs):
        proc = spawn(*args, **kwargs)
        launched.append(proc)
        return proc

    monkeypatch.setattr(launcher, "_spawn", capture)
    try:
        run_model_stack(profile_base, servers, gpu_profile="custom")
        proc, = launched
        deadline = time.monotonic() + 10
        while not health_ok(port):
            assert proc.poll() is None and time.monotonic() < deadline
            time.sleep(0.05)
        assert _docker.is_xr_ai_server_process(proc.pid, "magpie_tts_server", port)
        assert not _docker.is_xr_ai_server_process(proc.pid, "magpie_tts_server", port + 1)
        # Restrict discovery to the child of this test. The stop helper still
        # verifies /proc and signals the process, which the parent must reap.
        monkeypatch.setattr(_docker, "container_on_port_checked", lambda _: (None, True))
        monkeypatch.setattr(_docker, "pid_on_port_checked", lambda _: (proc.pid, True, True))
        threading.Thread(target=proc.wait, daemon=True).start()
        run_model_stack(profile_base, servers, stop=True, gpu_profile="custom")
        assert proc.poll() is not None and not health_ok(port)
    finally:
        for proc in launched:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=5)
