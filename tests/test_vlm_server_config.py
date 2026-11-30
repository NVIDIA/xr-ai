# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""VLM server configuration coverage."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest
import yaml
from _helpers_model_servers import profile_config

_REPO_ROOT = Path(__file__).resolve().parent.parent
_SERVER_MAIN = _REPO_ROOT / "services" / "vlm-server" / "vlm_server" / "__main__.py"
_SERVER_YAML = _REPO_ROOT / "services" / "vlm-server" / "vlm_server.yaml"
_SAMPLES = _REPO_ROOT / "agent-samples"
_LOCAL_VLM_CONFIGS = (
    _SERVER_YAML,
    profile_config("vlm_server", "blackwell_96G"),
    profile_config("vlm_server", "dual_48G_ada"),
    profile_config("vlm_server", "spark_128G"),
)


@pytest.fixture(autouse=True)
def no_real_gpu_probe(monkeypatch):
    monkeypatch.setattr("xr_ai_vllm.gpu_compute_major", lambda: 0)


def _load_server_module():
    spec = importlib.util.spec_from_file_location("_test_vlm_server_main", _SERVER_MAIN)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    ("major", "overrides", "decoder", "encoder"),
    [
        (0, {}, None, None),
        (8, {}, None, None),
        (9, {}, None, None),
        (10, {}, None, None),
        (11, {}, None, None),
        (12, {}, "TRITON_ATTN", "TRITON_ATTN"),
        (12, {"attention_backend": "FLASHINFER"}, "FLASHINFER", "TRITON_ATTN"),
        (12, {"mm_encoder_attn_backend": "TORCH_SDPA"}, "TRITON_ATTN", "TORCH_SDPA"),
        (12, {"attention_backend": " auto "}, None, "TRITON_ATTN"),
        (12, {"attention_backend": "auto", "mm_encoder_attn_backend": "auto"}, None, None),
        (12, {"model": "other/model"}, None, None),
        (12, {"vllm_backend": "pip"}, None, None),
        (12, {"vllm_image": "custom/image:tag"}, None, None),
        (12, {"vllm_image": "nvcr.io/nvidia/vllm:26.10.pre1-py3"}, None, None),
        (12, {"vllm_image": "nvcr.io/nvidia/vllm:26.11-py3@sha256:" + "a" * 64}, None, None),
        (12, {
            "vllm_image": "nvcr.io/nvidia/vllm:26.10.pre1-py3",
            "attention_backend": "TRITON_ATTN", "mm_encoder_attn_backend": "TRITON_ATTN",
        }, "TRITON_ATTN", "TRITON_ATTN"),
        (12, {
            "vllm_image": "nvcr.io/nvidia/vllm:26.11-py3@sha256:" + "a" * 64,
            "attention_backend": "TRITON_ATTN", "mm_encoder_attn_backend": "TRITON_ATTN",
        }, "TRITON_ATTN", "TRITON_ATTN"),
        (12, {"vllm_backend": "pip", "attention_backend": "TRITON_ATTN"}, "TRITON_ATTN", None),
        (8, {"attention_backend": "triton_attn"}, "TRITON_ATTN", None),
    ],
)
def test_attention_defaults_and_explicit_overrides(monkeypatch, tmp_path, major, overrides, decoder, encoder):
    server = _load_server_module()
    cfg = yaml.safe_load(_SERVER_YAML.read_text()) | overrides
    captured = {}
    monkeypatch.setattr(server, "setup_logging", lambda _name: None)
    monkeypatch.setattr(server, "load_config", lambda: (cfg, _SERVER_YAML.parent, None))
    monkeypatch.setattr(server, "resolve_model_cache", lambda *_a, **_kw: tmp_path)
    monkeypatch.setattr(server, "setup_hf_env", lambda *_a: None)
    monkeypatch.setattr(server, "gpu_compute_major", lambda: major)
    monkeypatch.setattr(server, "serve", lambda **kwargs: captured.update(kwargs))
    server.run()
    args = captured["extra_serve_args"]
    for flag, expected in (("--attention-backend", decoder), ("--mm-encoder-attn-backend", encoder)):
        if expected is None:
            assert flag not in args
        else:
            assert args[args.index(flag) + 1] == expected


@pytest.mark.parametrize(
    ("inherited", "configured", "selected", "major"),
    [
        (None, None, None, 12),
        ("1", None, "1", 8),
        ("1,0", None, "1,0", 8),
        ("GPU-selected", None, "GPU-selected", 12),
        ("1", "0", "0", 12),
        ("0", "1", "1", 8),
    ],
)
def test_attention_probe_and_launch_share_gpu_selection(
    monkeypatch, tmp_path, inherited, configured, selected, major,
):
    from xr_ai_vllm._config import gpu_compute_major

    server = _load_server_module()
    cfg = yaml.safe_load(_SERVER_YAML.read_text())
    if inherited is None:
        monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    else:
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", inherited)
    if configured is not None:
        cfg["cuda_visible_devices"] = configured
    else:
        cfg.pop("cuda_visible_devices", None)
    captured = {}
    queries = []

    def query(argv, **_kwargs):
        queries.append(argv)
        return f"{major}.0\n"

    monkeypatch.setattr(server, "setup_logging", lambda _name: None)
    monkeypatch.setattr(server, "load_config", lambda: (cfg, _SERVER_YAML.parent, None))
    monkeypatch.setattr(server, "resolve_model_cache", lambda *_a, **_kw: tmp_path)
    monkeypatch.setattr(server, "gpu_compute_major", gpu_compute_major)
    monkeypatch.setattr("xr_ai_vllm._config.subprocess.check_output", query)
    monkeypatch.setattr(server, "serve", lambda **kwargs: captured.update(kwargs))
    for name in ("HF_HOME", "TRANSFORMERS_CACHE"):
        monkeypatch.setenv(name, str(tmp_path))
    monkeypatch.setenv("HF_XET_HIGH_PERFORMANCE", "1")
    server.run()

    expected_query = ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader,nounits"]
    if selected:
        expected_query += ["--id", selected.split(",")[0]]
    assert queries == [expected_query]
    assert captured["cuda_visible_devices"] == selected
    args = captured["extra_serve_args"]
    for flag in ("--attention-backend", "--mm-encoder-attn-backend"):
        if major == 12:
            assert args[args.index(flag) + 1] == "TRITON_ATTN"
        else:
            assert flag not in args


@pytest.mark.parametrize("key", ["attention_backend", "mm_encoder_attn_backend"])
@pytest.mark.parametrize("value", [None, "", " ", True, 1, []])
def test_invalid_attention_override_fails_before_launch(monkeypatch, tmp_path, key, value):
    server = _load_server_module()
    cfg = yaml.safe_load(_SERVER_YAML.read_text()) | {key: value}
    monkeypatch.setattr(server, "setup_logging", lambda _name: None)
    monkeypatch.setattr(server, "load_config", lambda: (cfg, _SERVER_YAML.parent, None))
    monkeypatch.setattr(server, "resolve_model_cache", lambda *_a, **_kw: tmp_path)
    monkeypatch.setattr(server, "setup_hf_env", lambda *_a: None)
    monkeypatch.setattr(server, "serve", lambda **_kw: pytest.fail("invalid config launched vLLM"))
    with pytest.raises(ValueError, match=key):
        server.run()


def test_default_cosmos3_service_uses_reasoner_only_path(monkeypatch, tmp_path) -> None:
    server = _load_server_module()
    cfg = yaml.safe_load(_SERVER_YAML.read_text())
    captured = {}

    monkeypatch.setattr(server, "setup_logging", lambda _name: None)
    monkeypatch.setattr(
        server,
        "load_config",
        lambda: (cfg, _SERVER_YAML.parent, None),
    )
    monkeypatch.setattr(
        server,
        "resolve_model_cache",
        lambda *_args, **_kwargs: tmp_path,
    )
    monkeypatch.setattr(server, "setup_hf_env", lambda *_args: None)
    monkeypatch.setattr(server, "serve", lambda **kwargs: captured.update(kwargs))

    server.run()

    args = captured["extra_serve_args"]
    assert captured["model"] == "nvidia/Cosmos3-Nano"
    assert captured["image"] == "nvcr.io/nvidia/vllm:26.11-py3"
    assert "--async-scheduling" in args
    overrides_index = args.index("--hf-overrides")
    assert json.loads(args[overrides_index + 1]) == {
        "architectures": ["Cosmos3ForConditionalGeneration"],
    }
    encoder_mode_index = args.index("--mm-encoder-tp-mode")
    assert args[encoder_mode_index + 1] == "data"
    assert "--omni" not in args
    assert "--model-class-name" not in args
    assert "Cosmos3OmniDiffusersPipeline" not in args
    assert "--gpu-memory-utilization" in args
    assert "--kv-cache-memory-bytes" not in args


@pytest.mark.parametrize(
    ("profile", "expected_utilization", "expected_spark_uma"),
    [
        ("blackwell_96G", "0.23", False),
        ("dual_48G_ada", "0.47", False),
        ("spark_128G", "0.2", True),
    ],
)
def test_hardware_profiles_forward_admission_and_explicit_kv_cache(
    monkeypatch,
    tmp_path,
    profile: str,
    expected_utilization: str,
    expected_spark_uma: bool,
) -> None:
    server = _load_server_module()
    config_path = profile_config("vlm_server", profile)
    cfg = yaml.safe_load(config_path.read_text())
    captured = {}

    monkeypatch.setattr(server, "setup_logging", lambda _name: None)
    monkeypatch.setattr(
        server,
        "load_config",
        lambda: (cfg, config_path.parent, None),
    )
    monkeypatch.setattr(
        server,
        "resolve_model_cache",
        lambda *_args, **_kwargs: tmp_path,
    )
    monkeypatch.setattr(server, "setup_hf_env", lambda *_args: None)
    monkeypatch.setattr(server, "serve", lambda **kwargs: captured.update(kwargs))

    server.run()

    args = captured["extra_serve_args"]
    cache_index = args.index("--kv-cache-memory-bytes")
    assert args[cache_index + 1] == "1610612736"
    memory_index = args.index("--gpu-memory-utilization")
    assert args[memory_index + 1] == expected_utilization
    assert captured["spark_uma"] is expected_spark_uma


def test_all_local_profiles_select_cosmos3_reasoner_runtime() -> None:
    for config_path in _LOCAL_VLM_CONFIGS:
        cfg = yaml.safe_load(config_path.read_text())
        assert cfg["model"] == "nvidia/Cosmos3-Nano", config_path
        assert cfg["vllm_image"] == "nvcr.io/nvidia/vllm:26.11-py3", config_path
        assert cfg["async_scheduling"] is True, config_path
        assert cfg["hf_overrides"] == {
            "architectures": ["Cosmos3ForConditionalGeneration"],
        }, config_path
        assert cfg["mm_encoder_tp_mode"] == "data", config_path


def test_hardware_profiles_pin_reasoner_cache_with_admission_limits() -> None:
    blackwell = yaml.safe_load(
        (profile_config("vlm_server", "blackwell_96G")).read_text()
    )
    dual_ada = yaml.safe_load(
        (profile_config("vlm_server", "dual_48G_ada")).read_text()
    )
    spark = yaml.safe_load(
        (profile_config("vlm_server", "spark_128G")).read_text()
    )

    for config, expected_utilization in (
        (blackwell, 0.23),
        (dual_ada, 0.47),
        (spark, 0.20),
    ):
        assert config["gpu_memory_utilization"] == expected_utilization
        assert config["kv_cache_memory_bytes"] == 1610612736
        assert config["max_model_len"] == 8192
    assert "spark_uma" not in blackwell
    assert "spark_uma" not in dual_ada
    assert blackwell["max_num_seqs"] == 4
    assert dual_ada["max_num_seqs"] == 4
    assert spark["max_num_seqs"] == 4
    assert spark["spark_uma"] is True


@pytest.mark.parametrize("value", [True, 0, -1, "invalid"])
def test_vlm_rejects_invalid_explicit_kv_cache(
    monkeypatch, value: object,
) -> None:
    server = _load_server_module()
    cfg = yaml.safe_load(_SERVER_YAML.read_text())
    cfg["kv_cache_memory_bytes"] = value

    monkeypatch.setattr(server, "setup_logging", lambda _name: None)
    monkeypatch.setattr(
        server,
        "load_config",
        lambda: (cfg, _SERVER_YAML.parent, None),
    )

    with pytest.raises(SystemExit, match="1"):
        server.run()


def test_cosmos3_rejects_missing_reasoner_override(monkeypatch, tmp_path) -> None:
    server = _load_server_module()
    cfg = yaml.safe_load(_SERVER_YAML.read_text())
    del cfg["hf_overrides"]

    monkeypatch.setattr(server, "setup_logging", lambda _name: None)
    monkeypatch.setattr(
        server,
        "load_config",
        lambda: (cfg, _SERVER_YAML.parent, None),
    )
    monkeypatch.setattr(
        server,
        "resolve_model_cache",
        lambda *_args, **_kwargs: tmp_path,
    )
    monkeypatch.setattr(server, "setup_hf_env", lambda *_args: None)

    with pytest.raises(SystemExit, match="1"):
        server.run()


def test_sample_model_configs_select_cosmos3_reasoner() -> None:
    simple = _SAMPLES / "simple-vlm-example" / "yaml"
    simple_models = json.loads((simple / "models.json").read_text())
    assert simple_models["models"]["vlm"]["adapter"]["preset"] == (
        "cosmos3_nano_reasoner"
    )

    render = _SAMPLES / "xr-render-demo" / "yaml"
    render_models = json.loads((render / "models.json").read_text())
    assert render_models["models"]["vlm"]["adapter"]["preset"] == (
        "cosmos3_nano_reasoner"
    )
