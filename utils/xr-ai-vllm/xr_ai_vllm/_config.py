# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared config/env/GPU helpers for the vLLM-backed service wrappers.

Stdlib-only by contract (see package docstring). ``yaml`` is imported
function-locally in :func:`load_config` so ``import xr_ai_vllm`` stays
dependency-free for the orchestrator ``--stop`` path, which declares no
pyyaml.
"""
from __future__ import annotations

import argparse
import logging
import math
import os
import subprocess
import sys
from pathlib import Path

log = logging.getLogger(__name__)

_TRUE_BOOL_STRINGS = {"1", "true", "yes", "on"}
_FALSE_BOOL_STRINGS = {"0", "false", "no", "off"}


def parse_config_bool(value: object, key: str) -> bool:
    """Parse a YAML boolean without treating every non-empty string as true."""
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in _TRUE_BOOL_STRINGS:
            return True
        if normalized in _FALSE_BOOL_STRINGS:
            return False
    accepted = sorted(_TRUE_BOOL_STRINGS | _FALSE_BOOL_STRINGS)
    raise ValueError(
        f"{key} must be a boolean or one of {accepted} (got {value!r})"
    )


def _overlay(defaults: dict, overrides: dict) -> dict:
    # An explicit vLLM config has historically selected pip if it omitted this key.
    return defaults | {"vllm_backend": "pip"} | overrides


def _validate_backend(backend: str) -> None:
    if backend not in ("pip", "docker"):
        raise ValueError(
            f"unknown vllm_backend: {backend!r} (expected 'pip' or 'docker')"
        )


def _positive_int(value: object, key: str, *, minimum: int = 1) -> int:
    if isinstance(value, str) and value.isascii() and value.isdecimal():
        value = int(value)
    if type(value) is not int or value < minimum:
        raise ValueError(f"{key} must be an integer of at least {minimum}")
    return value


def _model_length(value: object) -> int:
    # vLLM accepts -1 to choose the maximum length automatically.
    if isinstance(value, str):
        value = value.strip()
    if value == "-1" or (type(value) is int and value == -1):
        return -1
    return _positive_int(value, "max_model_len")


def _bounded_float(value: object, key: str, *, allow_zero: bool = False) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        raise ValueError(f"{key} must be a number between 0 and 1") from None
    if isinstance(value, bool) or not math.isfinite(number) or not 0 <= number <= 1 or (
        number == 0 and not allow_zero
    ):
        interval = "[0, 1]" if allow_zero else "(0, 1]"
        raise ValueError(f"{key} must be in {interval}")
    return number


def resolve_model_cache(cfg: dict, yaml_dir: Path, *, default: str) -> Path:
    """Resolve ``model_cache`` (relative to the YAML dir) and ensure it exists."""
    raw = cfg.get("model_cache", default)
    p = Path(raw)
    if not p.is_absolute():
        p = (yaml_dir / p).resolve()
    p.mkdir(parents=True, exist_ok=True)
    return p


def load_config(argv: list[str] | None = None) -> tuple[dict, Path, Path | None]:
    """Parse ``--config``/``--ready-file`` and load the YAML config.

    Reconfigures stdout/stderr to line-buffered so logs flush under the
    launcher's piped stdout. Returns ``(cfg, yaml_dir, ready_file)``;
    ``yaml_dir`` is the config's directory (cwd when no config is given),
    used as the base for relative paths like ``model_cache``.
    """
    sys.stdout.reconfigure(line_buffering=True)
    sys.stderr.reconfigure(line_buffering=True)

    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("--config", type=Path, default=None)
    p.add_argument("--ready-file", type=Path, default=None)
    ns, _ = p.parse_known_args(argv)

    cfg: dict = {}
    yaml_dir = Path.cwd()
    if ns.config and ns.config.exists():
        import yaml

        yaml_dir = ns.config.parent.resolve()
        with open(ns.config) as f:
            cfg = yaml.safe_load(f) or {}

    return cfg, yaml_dir, ns.ready_file


def setup_hf_env(cfg: dict, model_cache: Path) -> str | None:
    """Apply the shared HuggingFace / CUDA env block.

    Sets ``CUDA_VISIBLE_DEVICES`` (when configured), ``HF_TOKEN`` (when
    provided), ``HF_XET_HIGH_PERFORMANCE``, ``HF_HOME``, and
    ``TRANSFORMERS_CACHE``.

    A non-empty env value for ``HF_TOKEN``, ``HF_HOME``, or
    ``TRANSFORMERS_CACHE`` wins over the YAML value, per
    docs/source/getting_started/credentials.md. ``TRANSFORMERS_CACHE`` mirrors
    ``HF_HOME`` for Transformers <4.36 and libraries that have not adopted
    ``HF_HOME``.

    Returns the YAML device selection when configured, otherwise inherited
    ``CUDA_VISIBLE_DEVICES`` (or ``None``), for GPU probes and Docker placement.
    """
    cuda_devices = cfg.get("cuda_visible_devices")
    if cuda_devices is not None:
        cuda_devices = str(cuda_devices)
        # Pip mode reads it from the env; docker mode forwards it through the
        # NVIDIA runtime.
        os.environ["CUDA_VISIBLE_DEVICES"] = cuda_devices
    else:
        cuda_devices = os.environ.get("CUDA_VISIBLE_DEVICES")

    hf_token = os.environ.get("HF_TOKEN") or cfg.get("hf_token")
    if hf_token:
        os.environ["HF_TOKEN"] = hf_token
    os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")
    os.environ.setdefault("HF_HOME", str(model_cache))
    os.environ.setdefault("TRANSFORMERS_CACHE", str(model_cache))

    return cuda_devices


def gpu_compute_major() -> int:
    """Return the first selected GPU's compute-capability major, or 0 if unknown.

    Reads ``CUDA_VISIBLE_DEVICES`` from the env, so set the device filter
    before calling. Logs a warning on failure and falls back to 0.
    """
    try:
        argv = ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader,nounits"]
        selected = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",", 1)[0].strip()
        if selected:
            argv += ["--id", selected]
        out = subprocess.check_output(
            argv,
            text=True, stderr=subprocess.DEVNULL,
        ).strip().splitlines()
        if out:
            return int(out[0].split(".")[0])
    except Exception as exc:
        log.warning(
            "nvidia-smi compute-cap query failed (%s) — "
            "defaulting to pre-Blackwell model variant", exc,
        )
    return 0


def gpu_is_dgx_spark() -> bool:
    """Return whether the selected GPU is the GB10 in a DGX Spark."""
    try:
        rows = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=index,uuid,name",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip().splitlines()
    except Exception:
        return False

    selected = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",", 1)[0].strip()
    for row in rows:
        index, uuid, name = (part.strip() for part in row.split(",", 2))
        if selected and selected not in {index, uuid}:
            continue
        return "GB10" in name.upper() or "DGX SPARK" in name.upper()
    return False
