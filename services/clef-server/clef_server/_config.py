# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Configuration loading and validation for the Clef server."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from _xr_ai_service_config import load_overlay

DEFAULT_MODEL = "Cloudflare/clef-flash"
DEFAULT_REVISION = "17f0b0ad64efb65d273590632833508766b2aae6"


@dataclass(frozen=True)
class ServerConfig:
    model_name: str
    model_revision: str
    model_cache: Path
    host: str
    port: int
    device: str
    dtype: str
    max_length: int
    max_body_bytes: int


def identity(config: ServerConfig) -> dict[str, str]:
    """Return the exact, non-secret runtime identity used for safe reuse."""
    configuration = {
        "model_name": config.model_name,
        "model_revision": config.model_revision,
        "model_cache": str(config.model_cache),
        "host": config.host,
        "port": config.port,
        "device": config.device,
        "dtype": config.dtype,
        "max_length": config.max_length,
        "max_body_bytes": config.max_body_bytes,
    }
    encoded = json.dumps(
        configuration,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return {
        "status": "ready",
        "service": "clef-server",
        "model": config.model_name,
        "model_revision": config.model_revision,
        "configuration_fingerprint": hashlib.sha256(encoded).hexdigest(),
    }


def load_config(path: Path | None = None) -> ServerConfig:
    """Apply user settings to the packaged Clef configuration."""
    raw, base = load_overlay(__file__, path, package_name=__package__)
    if path is not None:
        base = path.resolve().parent

    def resolve_path(value: str) -> Path:
        result = Path(value).expanduser()
        return (base / result).resolve() if not result.is_absolute() else result.resolve()

    model_name = _string(raw, "model_name")
    revision = _string(raw, "model_revision")

    return ServerConfig(
        model_name=model_name,
        model_revision=revision,
        model_cache=resolve_path(_string(raw, "model_cache")),
        host=_string(raw, "host"),
        port=_integer(raw, "port", minimum=1, maximum=65535),
        device=_string(raw, "device"),
        dtype=_enum(raw, "dtype", {"bfloat16", "float16", "float32"}),
        max_length=_integer(raw, "max_length", minimum=256, maximum=32768),
        max_body_bytes=_integer(raw, "max_body_bytes", minimum=1024, maximum=16_777_216),
    )


def _string(values: dict[str, Any], key: str) -> str:
    value = values[key]
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{key} must be a non-empty string")
    return value.strip()


def _enum(values: dict[str, Any], key: str, allowed: set[str]) -> str:
    value = _string(values, key)
    if value not in allowed:
        raise ValueError(f"{key} must be one of {', '.join(sorted(allowed))}")
    return value


def _integer(values: dict[str, Any], key: str, *, minimum: int, maximum: int) -> int:
    value = values[key]
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{key} must be an integer")
    if not minimum <= value <= maximum:
        raise ValueError(f"{key} must be between {minimum} and {maximum}")
    return value
