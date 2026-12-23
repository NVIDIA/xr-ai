# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
vlm_server — vLLM launcher for Cosmos3 Nano Reasoner (or another vLLM VLM).

Reads config, builds vLLM serve flags, and dispatches through ``xr_ai_vllm.serve``
to either the pip-installed ``vllm`` CLI or the NGC ``nvcr.io/nvidia/vllm``
docker container — picked per-YAML via ``vllm_backend: pip|docker``.

Serves vLLM's OpenAI-compatible /v1/chat/completions endpoint; images are
passed as base64 data URLs in the ``image_url`` content block.

Accepts ``--config <path>.yaml`` (auto-passed by xr-ai-launcher).

See the packaged default.yaml for the supported keys and default values.
The packaged configuration selects Docker. An explicit configuration that
omits vllm_backend selects pip.

Config keys
-----------
    model:                   str    HuggingFace model ID.
    host:                    str    Bind address.
    port:                    int    HTTP port.
    served_model_name:       str    Name exposed in /v1/models.
    hf_token:                str    HuggingFace token for gated models.
    model_cache:             str    Weight cache. Explicit relative paths use the supplied YAML.
    max_num_seqs:            int    vLLM --max-num-seqs.
    tensor_parallel_size:    int    vLLM --tensor-parallel-size.
    max_model_len:           int    vLLM --max-model-len.
    gpu_memory_utilization:  float  vLLM --gpu-memory-utilization.
    kv_cache_memory_bytes:   int    Explicit vLLM KV-cache size in bytes (optional).
                                    When set, gpu_memory_utilization remains the
                                    startup free-memory admission threshold.
    enforce_eager:           bool   Skip CUDA graph capture.
    async_scheduling:        bool   Enable vLLM async scheduling.
    hf_overrides:            dict   Hugging Face config overrides passed as JSON.
    mm_encoder_tp_mode:      str    Multimodal encoder TP mode (optional).
    attention_backend:      str    Decoder backend; explicit "auto" uses vLLM's default.
    mm_encoder_attn_backend: str    Vision backend; explicit "auto" uses vLLM's default.
                                    Both default to TRITON_ATTN for Cosmos3 on SM12
                                    with the default Docker image; otherwise auto.
    max_images_per_prompt:   int    Max images per request.
    max_videos_per_prompt:   int    Max video items per request.
                                    Set >0 only if your worker sends video;
                                    0 skips vLLM's video activation profiling
                                    at startup.
    vllm_backend:            str    "pip" or "docker".
    vllm_image:              str    NGC image when vllm_backend=docker.
    spark_uma:               bool   Enable DGX Spark cold-start safeguards
                                    (Docker backend only).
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
    parse_config_bool,
    resolve_model_cache,
    serve,
    setup_hf_env,
)
from xr_ai_vllm._config import _bounded_float, _model_length, _overlay, _positive_int, _validate_backend

_DEFAULT_PORT        = 8100
_DEFAULT_HOST        = "0.0.0.0"
_DEFAULT_SERVED_NAME = "vlm"
_DEFAULT_SEQS        = 4
_DEFAULT_TP          = 1
_DEFAULT_CTX         = 8192
_DEFAULT_GPU_MEM     = 0.85
_DEFAULT_EAGER       = False
_DEFAULT_ASYNC       = False
_DEFAULT_MAX_IMAGES  = 1
_DEFAULT_MAX_VIDEOS  = 0
_COSMOS3_NANO_MODEL = "nvidia/Cosmos3-Nano"
_COSMOS3_REASONER_ARCHITECTURE = "Cosmos3ForConditionalGeneration"

_ATTENTION_KEYS = ("attention_backend", "mm_encoder_attn_backend")

_CONTAINER_NAME = "xr-ai-vllm-vlm-server"


def _merge_config(defaults: dict, overrides: dict) -> dict:
    config = _overlay(defaults | {
        "enforce_eager": _DEFAULT_EAGER,
        "async_scheduling": _DEFAULT_ASYNC,
        "max_images_per_prompt": _DEFAULT_MAX_IMAGES,
        "mm_encoder_tp_mode": None,
    }, overrides)
    if config["model"] != defaults["model"] and "hf_overrides" not in overrides:
        config.pop("hf_overrides", None)
    return config


def load_config(parser: ArgumentParser) -> tuple[dict, Path, Path | None]:
    args = parser.parse_args()
    cfg, directory = load_overlay(__package__, args.config, merge=_merge_config)
    _validate_backend(cfg["vllm_backend"])
    require_strings(cfg, "host", "model_cache")
    if cfg["vllm_backend"] == "docker":
        require_strings(cfg, "vllm_image")
    if "served_model_name" in cfg:
        require_strings(cfg, "served_model_name")
    require_strings(cfg, "model", *(key for key in _ATTENTION_KEYS if key in cfg))
    if cfg.get("hf_overrides") is not None and not isinstance(cfg["hf_overrides"], dict):
        raise ValueError("hf_overrides must be a YAML mapping")
    return cfg, directory, args.ready_file


def run() -> None:
    parser = cli_parser(__doc__)
    try:
        cfg, yaml_dir, ready_file = load_config(parser)
        model = cfg["model"]
        host = cfg.get("host", _DEFAULT_HOST)
        port = parse_port(cfg.get("port", _DEFAULT_PORT))
        served_name = cfg.get("served_model_name", _DEFAULT_SERVED_NAME)
        max_seqs = _positive_int(cfg.get("max_num_seqs", _DEFAULT_SEQS), "max_num_seqs")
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
        async_sched = parse_config_bool(
            cfg.get("async_scheduling", _DEFAULT_ASYNC), "async_scheduling"
        )
        hf_overrides = cfg.get("hf_overrides")
        mm_encoder_tp_mode = cfg.get("mm_encoder_tp_mode")
        max_images = _positive_int(
            cfg.get("max_images_per_prompt", _DEFAULT_MAX_IMAGES), "max_images_per_prompt", minimum=0,
        )
        max_videos = _positive_int(
            cfg.get("max_videos_per_prompt", _DEFAULT_MAX_VIDEOS), "max_videos_per_prompt", minimum=0,
        )
        backend = cfg.get("vllm_backend", "pip")
        image = cfg.get("vllm_image", DEFAULT_IMAGE)
        spark_uma = parse_config_bool(cfg.get("spark_uma", False), "spark_uma")
    except ValueError as exc:
        parser.error(str(exc))

    sys.stdout.reconfigure(line_buffering=True)
    sys.stderr.reconfigure(line_buffering=True)
    setup_logging("vlm")

    if model == _COSMOS3_NANO_MODEL:
        architectures = (
            hf_overrides.get("architectures")
            if isinstance(hf_overrides, dict)
            else None
        )
        if architectures != [_COSMOS3_REASONER_ARCHITECTURE]:
            logger.error(
                "Cosmos3 Nano requires hf_overrides.architectures=[{}] to "
                "guarantee vLLM's Reasoner-only weight-mapping path",
                _COSMOS3_REASONER_ARCHITECTURE,
            )
            sys.exit(1)

    model_cache = resolve_model_cache(cfg, yaml_dir, default="../../models")
    cuda_devices = setup_hf_env(cfg, model_cache)

    extra_serve_args = [
        "--served-model-name", served_name,
        "--trust-remote-code",
        "--max-num-seqs", str(max_seqs),
        "--tensor-parallel-size", str(tp_size),
        "--max-model-len", str(max_ctx),
        "--gpu-memory-utilization", str(gpu_mem),
        "--limit-mm-per-prompt", json.dumps({"image": max_images, "video": max_videos}),
    ]
    if kv_cache_memory_bytes is not None:
        extra_serve_args.extend(
            ["--kv-cache-memory-bytes", str(kv_cache_memory_bytes)]
        )
    if enforce_eager:
        extra_serve_args.append("--enforce-eager")
    if async_sched:
        extra_serve_args.append("--async-scheduling")
    if hf_overrides:
        extra_serve_args.extend(["--hf-overrides", json.dumps(hf_overrides)])
    if mm_encoder_tp_mode:
        extra_serve_args.extend(["--mm-encoder-tp-mode", str(mm_encoder_tp_mode)])

    # NGC 26.09 measurements showed lengthy FA2 PTX compilation on x86 SM12
    # and lower cold image latency with Triton on ARM GB10. Retain this
    # conservative default pending qualification of NGC 26.11.
    use_sm12_triton = (
        model == _COSMOS3_NANO_MODEL and backend == "docker"
        and image == DEFAULT_IMAGE and gpu_compute_major() == 12
    )
    default_attention = "TRITON_ATTN" if use_sm12_triton else "auto"
    for key in _ATTENTION_KEYS:
        value = cfg.get(key, default_attention)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{key} must be a non-empty backend name or 'auto'")
        value = value.strip().upper()
        if value != "AUTO":
            extra_serve_args.extend(["--" + key.replace("_", "-"), value])
            logger.info("{}={}", key, value)

    serve(
        backend=backend,
        persistent=True,
        image=image,
        container_name=_CONTAINER_NAME,
        log_prefix="vlm_server",
        model=model,
        extra_serve_args=extra_serve_args,
        host=host,
        port=port,
        model_cache=model_cache,
        hf_token=os.environ.get("HF_TOKEN") or None,
        cuda_visible_devices=cuda_devices,
        ready_file=ready_file,
        spark_uma=spark_uma,
    )


if __name__ == "__main__":
    run()
