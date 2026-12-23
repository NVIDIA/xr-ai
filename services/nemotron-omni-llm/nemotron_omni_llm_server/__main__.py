# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
nemotron_omni_llm_server — vLLM launcher for Nemotron-3-Nano-Omni-30B-A3B-Reasoning.

Omni multimodal model (text + video). Selects the weight quantisation based
on GPU compute capability and dispatches through ``xr_ai_vllm.serve`` to either
the pip-installed ``vllm`` CLI or a configured vLLM Docker image (per
``vllm_backend`` in YAML).

See the packaged default.yaml for the supported keys and default values.
The packaged configuration selects Docker. An explicit configuration that
omits vllm_backend selects pip.

Config keys
-----------
    model_blackwell:          str    HF model ID for Blackwell (SM100+) — NVFP4.
    model_ada:                str    HF model ID for Ada / Hopper / Ampere — FP8.
    model_bf16:               str    HF model ID for BF16 (fallback / no quant).
    use_bf16:                 bool   Force BF16 regardless of GPU.
    host:                     str    Bind address.
    port:                     int    HTTP port.
    served_model_name:        str    Name in /v1/models.
    hf_token:                 str    HF token for gated models.
    model_cache:              str    Weight cache. Explicit relative paths use the supplied YAML.
    max_num_seqs:             int    vLLM --max-num-seqs.
    tensor_parallel_size:     int    vLLM --tensor-parallel-size.
    max_model_len:            int    vLLM --max-model-len.
    gpu_memory_utilization:   float  vLLM --gpu-memory-utilization.
    kv_cache_memory_bytes:    int    Explicit vLLM KV-cache size in bytes (optional).
                                     When set, gpu_memory_utilization remains the
                                     startup free-memory admission threshold.
    enforce_eager:            bool   Skip CUDA graph capture.
    video_pruning_rate:       float  --video-pruning-rate.
    video_fps:                int    FPS for video input sampling.
    video_num_frames:         int    Max frames per video.
    moe_backend:              str    Optional vLLM MoE backend.
    vllm_backend:             str    "pip" or "docker".
    vllm_image:               str    Docker image when vllm_backend=docker.
    extra_pip:                list   Additional pip packages installed into the
                                     Docker container before `vllm serve` runs
                                     (Docker backend only).
    spark_uma:                bool   Enable DGX Spark cold-start safeguards
                                     (Docker backend only; auto-detect if unset).
"""
import json
import os
import sys
from argparse import ArgumentParser
from pathlib import Path

from _xr_ai_service_config import cli_parser, load_overlay, parse_port, require_strings
from loguru import logger
from xr_ai_logging import setup_logging
from xr_ai_vllm import (
    DEFAULT_IMAGE,
    gpu_compute_major,
    gpu_is_dgx_spark,
    parse_config_bool,
    resolve_model_cache,
    serve,
    setup_hf_env,
)
from xr_ai_vllm._config import _bounded_float, _model_length, _overlay, _positive_int, _validate_backend

_MODEL_BLACKWELL = "nvidia/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-NVFP4"
_MODEL_ADA       = "nvidia/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-FP8"
_MODEL_BF16      = "nvidia/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-BF16"

_DEFAULT_PORT    = 8108
_DEFAULT_HOST    = "0.0.0.0"
_DEFAULT_SERVED  = "llm"
_DEFAULT_SEQS    = 384
_DEFAULT_TP      = 1
_DEFAULT_CTX     = 131072
_DEFAULT_GPU_MEM = 0.85
_DEFAULT_EAGER   = False
_DEFAULT_PRUNE   = 0.5
_DEFAULT_FPS     = 2
_DEFAULT_FRAMES  = 256

_CONTAINER_NAME = "xr-ai-vllm-nemotron-omni-llm-server"


def _merge_config(defaults: dict, overrides: dict) -> dict:
    return _overlay(defaults | {"max_model_len": _DEFAULT_CTX, "video_num_frames": _DEFAULT_FRAMES}, overrides)


def load_config(parser: ArgumentParser) -> tuple[dict, Path, Path | None]:
    args = parser.parse_args()
    cfg, directory = load_overlay(__package__, args.config, merge=_merge_config)
    _validate_backend(cfg["vllm_backend"])
    require_strings(cfg, "host", "model_cache")
    if cfg["vllm_backend"] == "docker":
        require_strings(cfg, "vllm_image")
        packages = cfg.get("extra_pip", [])
        if not isinstance(packages, list) or any(
            not isinstance(item, str) or not item.strip() for item in packages
        ):
            raise ValueError("extra_pip must be a list of package specifications")
    if "served_model_name" in cfg:
        require_strings(cfg, "served_model_name")
    require_strings(cfg, "model_blackwell", "model_ada")
    if "model_bf16" in cfg:
        require_strings(cfg, "model_bf16")
    return cfg, directory, args.ready_file


def run() -> None:
    parser = cli_parser(__doc__)
    try:
        cfg, yaml_dir, ready_file = load_config(parser)
        host = cfg.get("host", _DEFAULT_HOST)
        port = parse_port(cfg.get("port", _DEFAULT_PORT))
        served_name = cfg.get("served_model_name", _DEFAULT_SERVED)
        spark_uma = parse_config_bool(cfg["spark_uma"], "spark_uma") if "spark_uma" in cfg else None
        max_seqs = _positive_int(cfg["max_num_seqs"], "max_num_seqs") if "max_num_seqs" in cfg else None
        tp_size = _positive_int(cfg.get("tensor_parallel_size", _DEFAULT_TP), "tensor_parallel_size")
        max_ctx = _model_length(cfg.get("max_model_len", _DEFAULT_CTX))
        gpu_mem = _bounded_float(
            cfg.get("gpu_memory_utilization", _DEFAULT_GPU_MEM), "gpu_memory_utilization",
        )
        kv_cache_memory_bytes = cfg.get("kv_cache_memory_bytes")
        if kv_cache_memory_bytes is not None:
            kv_cache_memory_bytes = _positive_int(kv_cache_memory_bytes, "kv_cache_memory_bytes")
        enforce_eager = parse_config_bool(
            cfg.get("enforce_eager", _DEFAULT_EAGER), "enforce_eager"
        )
        prune_rate = _bounded_float(
            cfg.get("video_pruning_rate", _DEFAULT_PRUNE), "video_pruning_rate", allow_zero=True,
        )
        video_fps = _positive_int(cfg.get("video_fps", _DEFAULT_FPS), "video_fps")
        video_frames = _positive_int(cfg.get("video_num_frames", _DEFAULT_FRAMES), "video_num_frames")
        moe_backend = cfg.get("moe_backend")
        backend = cfg.get("vllm_backend", "pip")
        image = cfg.get("vllm_image", DEFAULT_IMAGE)
        # NGC 26.08 supports Nemotron Omni through vLLM's native Mamba and causal
        # convolution implementations, so no out-of-tree CUDA packages are needed.
        extra_pip = cfg.get("extra_pip", [])

        use_bf16 = parse_config_bool(cfg.get("use_bf16", False), "use_bf16")
    except ValueError as exc:
        parser.error(str(exc))

    sys.stdout.reconfigure(line_buffering=True)
    sys.stderr.reconfigure(line_buffering=True)
    setup_logging("llm-nemotron-omni")

    model_cache = resolve_model_cache(cfg, yaml_dir, default="../../models")
    # setup_hf_env sets CUDA_VISIBLE_DEVICES before gpu_compute_major() so
    # nvidia-smi queries the right device.
    cuda_devices = setup_hf_env(cfg, model_cache)

    major = gpu_compute_major()
    use_nvfp4 = not use_bf16 and major >= 10
    if use_bf16:
        model = cfg.get("model_bf16", _MODEL_BF16)
        use_kv_fp8 = False
        logger.info("use_bf16=true → {}", model)
    else:
        if major >= 10:
            model = cfg.get("model_blackwell", _MODEL_BLACKWELL)
            use_kv_fp8 = True
            logger.info("Blackwell (SM{}0) → {}", major, model)
        else:
            model = cfg.get("model_ada", _MODEL_ADA)
            use_kv_fp8 = True
            arch = f"SM{major}0" if major > 0 else "unknown GPU"
            logger.info("Pre-Blackwell ({}) → {}", arch, model)

    if spark_uma is None:
        spark_uma = gpu_is_dgx_spark()
    if max_seqs is None:
        max_seqs = 4 if use_nvfp4 and spark_uma else _DEFAULT_SEQS

    media_io_kwargs = json.dumps({"video": {"fps": video_fps, "num_frames": video_frames}})

    extra_serve_args = [
        "--served-model-name", served_name,
        "--trust-remote-code",
        "--max-num-seqs", str(max_seqs),
        "--tensor-parallel-size", str(tp_size),
        "--max-model-len", str(max_ctx),
        "--gpu-memory-utilization", str(gpu_mem),
        "--video-pruning-rate", str(prune_rate),
        "--allowed-local-media-path", "/",
        "--media-io-kwargs", media_io_kwargs,
        "--reasoning-parser", "nemotron_v3",
        "--enable-auto-tool-choice",
        "--tool-call-parser", "qwen3_coder",
    ]
    if kv_cache_memory_bytes is not None:
        extra_serve_args.extend(
            ["--kv-cache-memory-bytes", str(kv_cache_memory_bytes)]
        )
    if use_kv_fp8:
        extra_serve_args += ["--kv-cache-dtype", "fp8"]
    if moe_backend:
        extra_serve_args += ["--moe-backend", str(moe_backend)]
    if enforce_eager:
        extra_serve_args.append("--enforce-eager")

    serve(
        backend=backend,
        persistent=True,
        image=image,
        container_name=_CONTAINER_NAME,
        log_prefix="nemotron_omni",
        model=model,
        extra_serve_args=extra_serve_args,
        host=host,
        port=port,
        model_cache=model_cache,
        hf_token=os.environ.get("HF_TOKEN") or None,
        cuda_visible_devices=cuda_devices,
        extra_pip=extra_pip,
        ready_file=ready_file,
        spark_uma=spark_uma,
    )


if __name__ == "__main__":
    run()
