# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
nemotron3_nano_llm_server — vLLM launcher for Nemotron-3-Nano-30B.

Selects the FP8 or NVFP4 model variant based on GPU compute capability,
downloads the nano_v3 reasoning-parser plugin once, and dispatches through
``xr_ai_vllm.serve`` to either the pip-installed ``vllm`` CLI or the NGC
``nvcr.io/nvidia/vllm`` docker container (per ``vllm_backend`` in YAML).

Accepts ``--config <path>.yaml`` (auto-passed by xr-ai-launcher).

See the packaged default.yaml for the supported keys and default values.
The packaged configuration selects Docker. An explicit configuration that
omits vllm_backend selects pip.

Config keys
-----------
    model_blackwell:         str    HF model ID for Blackwell (SM100+).
    model_ada:               str    HF model ID for Ada / Hopper / Ampere.
    host:                    str    Bind address.
    port:                    int    HTTP port.
    served_model_name:       str    Name exposed in /v1/models.
    hf_token:                str    HuggingFace token for gated models.
    model_cache:             str    Weight and plugin cache. Explicit relative paths use the supplied YAML.
    max_num_seqs:            int    vLLM --max-num-seqs.
    tensor_parallel_size:    int    vLLM --tensor-parallel-size.
    max_model_len:           int    vLLM --max-model-len.
    gpu_memory_utilization:  float  vLLM --gpu-memory-utilization.
    enforce_eager:           bool   Skip CUDA graph capture.
    parser_url:              str    URL to fetch nano_v3_reasoning_parser.py.
    vllm_backend:            str    "pip" or "docker".
    vllm_image:              str    NGC image when vllm_backend=docker.
    spark_uma:               bool   Enable DGX Spark compatibility settings
                                    (Docker backend only; auto-detect if unset).
"""
import os
import sys
import urllib.request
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

_MODEL_BLACKWELL  = "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-NVFP4"
_MODEL_ADA        = "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-FP8"
_DEFAULT_PORT     = 8107
_DEFAULT_HOST     = "0.0.0.0"
_DEFAULT_SERVED   = "llm"
_DEFAULT_SEQS     = 8
_DEFAULT_TP       = 1
_DEFAULT_CTX      = 32768
_DEFAULT_GPU_MEM  = 0.85
_DEFAULT_EAGER    = True

_PARSER_FILENAME = "nano_v3_reasoning_parser.py"
_PARSER_URL_DEFAULT = (
    "https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-NVFP4"
    f"/resolve/main/{_PARSER_FILENAME}"
)

_CONTAINER_NAME = "xr-ai-vllm-nemotron3-nano-llm-server"


def _ensure_reasoning_parser(model_cache: Path, url: str) -> Path:
    path = model_cache / _PARSER_FILENAME
    if not path.exists():
        logger.info("Downloading {}…", _PARSER_FILENAME)
        with urllib.request.urlopen(url) as resp:
            path.write_bytes(resp.read())
    return path


def load_config(parser: ArgumentParser) -> tuple[dict, Path, Path | None]:
    args = parser.parse_args()
    cfg, directory = load_overlay(__package__, args.config, merge=_overlay)
    _validate_backend(cfg["vllm_backend"])
    require_strings(cfg, "host", "model_cache")
    if cfg["vllm_backend"] == "docker":
        require_strings(cfg, "vllm_image")
    if "served_model_name" in cfg:
        require_strings(cfg, "served_model_name")
    require_strings(cfg, "model_blackwell", "model_ada")
    if "parser_url" in cfg:
        require_strings(cfg, "parser_url")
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
        enforce_eager = parse_config_bool(
            cfg.get("enforce_eager", _DEFAULT_EAGER), "enforce_eager"
        )
        parser_url = cfg.get("parser_url", _PARSER_URL_DEFAULT)
        backend = cfg.get("vllm_backend", "pip")
        image = cfg.get("vllm_image", DEFAULT_IMAGE)
    except ValueError as exc:
        parser.error(str(exc))

    sys.stdout.reconfigure(line_buffering=True)
    sys.stderr.reconfigure(line_buffering=True)
    setup_logging("llm-nemotron3-nano")

    model_cache = resolve_model_cache(cfg, yaml_dir, default="../../models")
    # setup_hf_env sets CUDA_VISIBLE_DEVICES before gpu_compute_major() so
    # nvidia-smi queries the right device.
    cuda_devices = setup_hf_env(cfg, model_cache)

    major = gpu_compute_major()
    if major >= 10:
        model = cfg.get("model_blackwell", _MODEL_BLACKWELL)
        logger.info("Blackwell (SM{}0) → {}", major, model)
    else:
        model = cfg.get("model_ada", _MODEL_ADA)
        arch  = f"SM{major}0" if major > 0 else "unknown GPU"
        logger.info("Pre-Blackwell ({}) → {}", arch, model)

    if spark_uma is None:
        spark_uma = gpu_is_dgx_spark()
    if max_seqs is None:
        max_seqs = 4 if spark_uma else _DEFAULT_SEQS

    if backend == "pip":
        # FlashInfer JIT-compiles CUTLASS MoE kernels on first run via nvcc.
        # Ensure nvcc is on PATH and cap ninja parallelism so concurrent nvcc
        # processes don't exhaust RAM on unified-memory machines like DGX Spark.
        # The docker container ships its own toolchain, so this is pip-only.
        _cuda_bin = Path(os.environ.get("CUDA_HOME", "/usr/local/cuda")) / "bin"
        if _cuda_bin.exists():
            os.environ["PATH"] = str(_cuda_bin) + ":" + os.environ.get("PATH", "")
        os.environ.setdefault("MAX_JOBS", "4")

    parser_path = _ensure_reasoning_parser(model_cache, parser_url)

    extra_serve_args = [
        "--served-model-name", served_name,
        "--trust-remote-code",
        "--enable-auto-tool-choice",
        "--tool-call-parser", "qwen3_coder",
        "--reasoning-parser-plugin", str(parser_path),
        "--reasoning-parser", "nano_v3",
        "--max-num-seqs", str(max_seqs),
        "--tensor-parallel-size", str(tp_size),
        "--max-model-len", str(max_ctx),
        "--gpu-memory-utilization", str(gpu_mem),
    ]
    if major >= 10:
        extra_serve_args += ["--kv-cache-dtype", "fp8"]
    if enforce_eager:
        extra_serve_args.append("--enforce-eager")

    serve(
        backend=backend,
        persistent=True,
        image=image,
        container_name=_CONTAINER_NAME,
        log_prefix="nemotron3_nano",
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
