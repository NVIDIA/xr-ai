# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
embedding_server — vLLM launcher for nvidia/Nemotron-3-Embed-1B-BF16.

Reads config and dispatches through ``xr_ai_vllm.serve`` to either the
pip-installed ``vllm`` CLI or the NGC ``nvcr.io/nvidia/vllm`` docker container
(per ``vllm_backend`` in YAML). The model config selects vLLM's pooling runner
and exposes ``/v1/embeddings``; chat/completions is not available.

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
    enforce_eager:           bool   Skip CUDA graph capture.
    attention_backend:       str    Optional vLLM --attention-backend; omitted
                                    by default so vLLM selects the backend.
    vllm_backend:            str    "pip" or "docker".
    vllm_image:              str    NGC image when vllm_backend=docker.
    spark_uma:               bool   Enable DGX Spark cold-start safeguards
                                    (Docker backend only).
"""
import os
import sys
from argparse import ArgumentParser
from pathlib import Path

from _xr_ai_service_config import cli_parser, load_overlay, parse_port, require_strings
from xr_ai_logging import setup_logging
from xr_ai_vllm import (
    DEFAULT_IMAGE,
    parse_config_bool,
    resolve_model_cache,
    serve,
    setup_hf_env,
)
from xr_ai_vllm._config import _bounded_float, _model_length, _overlay, _positive_int, _validate_backend

_DEFAULT_MODEL       = "nvidia/Nemotron-3-Embed-1B-BF16"
_DEFAULT_PORT        = 8109
_DEFAULT_HOST        = "0.0.0.0"
_DEFAULT_SERVED_NAME = "embed"
_DEFAULT_SEQS        = 32
_DEFAULT_TP          = 1
_DEFAULT_CTX         = 8192
_DEFAULT_GPU_MEM     = 0.20
_DEFAULT_EAGER       = False

_CONTAINER_NAME = "xr-ai-vllm-embedding-server"


def _merge_config(defaults: dict, overrides: dict) -> dict:
    return _overlay(defaults | {"enforce_eager": _DEFAULT_EAGER}, overrides)


def load_config(parser: ArgumentParser) -> tuple[dict, Path, Path | None]:
    args = parser.parse_args()
    cfg, directory = load_overlay(__package__, args.config, merge=_merge_config)
    _validate_backend(cfg["vllm_backend"])
    require_strings(cfg, "host", "model_cache")
    if cfg["vllm_backend"] == "docker":
        require_strings(cfg, "vllm_image")
    if "served_model_name" in cfg:
        require_strings(cfg, "served_model_name")
    require_strings(cfg, "model")
    return cfg, directory, args.ready_file


def run() -> None:
    parser = cli_parser(__doc__)
    try:
        cfg, yaml_dir, ready_file = load_config(parser)
        model = cfg.get("model", _DEFAULT_MODEL)
        host = cfg.get("host", _DEFAULT_HOST)
        port = parse_port(cfg.get("port", _DEFAULT_PORT))
        served_name = cfg.get("served_model_name", _DEFAULT_SERVED_NAME)
        max_seqs = _positive_int(cfg.get("max_num_seqs", _DEFAULT_SEQS), "max_num_seqs")
        tp_size = _positive_int(cfg.get("tensor_parallel_size", _DEFAULT_TP), "tensor_parallel_size")
        max_ctx = _model_length(cfg.get("max_model_len", _DEFAULT_CTX))
        gpu_mem = _bounded_float(
            cfg.get("gpu_memory_utilization", _DEFAULT_GPU_MEM), "gpu_memory_utilization",
        )
        enforce_eager = parse_config_bool(
            cfg.get("enforce_eager", _DEFAULT_EAGER), "enforce_eager"
        )
        attention_backend = cfg.get("attention_backend")
        backend = cfg.get("vllm_backend", "pip")
        image = cfg.get("vllm_image", DEFAULT_IMAGE)
        spark_uma = parse_config_bool(cfg.get("spark_uma", False), "spark_uma")
    except ValueError as exc:
        parser.error(str(exc))

    sys.stdout.reconfigure(line_buffering=True)
    sys.stderr.reconfigure(line_buffering=True)
    setup_logging("embedding-server")

    model_cache = resolve_model_cache(cfg, yaml_dir, default="../../models")
    cuda_devices = setup_hf_env(cfg, model_cache)

    extra_serve_args = [
        "--served-model-name", served_name,
        "--trust-remote-code",
        "--max-num-seqs", str(max_seqs),
        "--tensor-parallel-size", str(tp_size),
        "--max-model-len", str(max_ctx),
        "--gpu-memory-utilization", str(gpu_mem),
    ]
    if enforce_eager:
        extra_serve_args.append("--enforce-eager")
    if attention_backend is not None:
        extra_serve_args += ["--attention-backend", attention_backend]

    serve(
        backend=backend,
        persistent=True,
        image=image,
        container_name=_CONTAINER_NAME,
        log_prefix="embedding_server",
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
