# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Load and validate configuration for the static frontend."""

from dataclasses import dataclass
from pathlib import Path

from _xr_ai_service_config import load_yaml_overlay, require_strings


@dataclass(frozen=True)
class _Config:
    host: str
    port: int
    development_tls: bool
    signaling_url: str
    token_url: str
    assets: Path | None = None
    cert_file: Path | None = None
    key_file: Path | None = None


def _load_config(path: Path | None) -> _Config:
    values, directory = load_yaml_overlay(__file__, path)
    require_strings(values, "host", "signaling_url", "token_url", "assets", "cert_file", "key_file")
    for key in ("assets", "cert_file", "key_file"):
        if key in values:
            values[key] = (directory / values[key]).resolve()
    config = _Config(**values)
    if type(config.port) is not int or not 1 <= config.port <= 65535:
        raise ValueError("port must be an integer from 1 to 65535")
    if type(config.development_tls) is not bool:
        raise ValueError("development_tls must be a boolean")
    if bool(config.cert_file) != bool(config.key_file) or (config.development_tls and config.cert_file):
        raise ValueError("Choose development TLS or supply both cert_file and key_file")
    return config
