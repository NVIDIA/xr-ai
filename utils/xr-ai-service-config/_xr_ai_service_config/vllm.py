# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Configuration checks shared by the vLLM service entry points."""

import math
from collections.abc import Callable
from pathlib import Path

from . import parse_cli, require_strings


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


def parse_vllm_cli(
    module_file: str,
    *,
    package_name: str | None,
    parse_bool: Callable[[object, str], bool],
    merge: Callable[[dict, dict], dict] = dict.__or__,
    string_keys: tuple[str, ...],
) -> tuple[dict, Path, Path | None]:
    def validate(config: dict) -> None:
        require_strings(config, *string_keys, "served_model_name")
        if config.get("vllm_backend") == "docker":
            require_strings(config, "vllm_image")
        for key in ("tensor_parallel_size", "max_num_seqs", "kv_cache_memory_bytes", "video_fps", "video_num_frames"):
            if key in config:
                config[key] = _positive_int(config[key], key)
        for key in ("max_images_per_prompt", "max_videos_per_prompt"):
            if key in config:
                config[key] = _positive_int(config[key], key, minimum=0)
        config["max_model_len"] = _model_length(config["max_model_len"])
        config["gpu_memory_utilization"] = _bounded_float(config["gpu_memory_utilization"], "gpu_memory_utilization")
        if "video_pruning_rate" in config:
            config["video_pruning_rate"] = _bounded_float(
                config["video_pruning_rate"], "video_pruning_rate", allow_zero=True,
            )
        for key in ("enforce_eager", "spark_uma", "async_scheduling", "use_bf16"):
            if key in config:
                config[key] = parse_bool(config[key], key)
        hf_overrides = config.get("hf_overrides")
        if hf_overrides is not None and not isinstance(hf_overrides, dict):
            raise ValueError("hf_overrides must be a YAML mapping")
        packages = config.get("extra_pip")
        if config.get("vllm_backend") == "docker" and packages is not None:
            if not isinstance(packages, list) or any(
                not isinstance(item, str) or not item.strip() for item in packages
            ):
                raise ValueError("extra_pip must be a list of package specifications")
        if config.get("vllm_backend") not in ("docker", "pip"):
            raise ValueError("vllm_backend must be 'docker' or 'pip'")

    return parse_cli(
        module_file,
        package_name=package_name,
        # Preserve the explicit-file pip fallback; packaged defaults use Docker.
        merge=lambda defaults, overrides: merge(defaults | {"vllm_backend": "pip"}, overrides),
        validate=validate,
        config_help=(
            "YAML settings to override the packaged defaults. "
            "Packaged defaults use Docker; explicit files without vllm_backend use pip."
        ),
    )
