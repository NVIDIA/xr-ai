# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Configuration for a locally launched LiveKit server."""
from __future__ import annotations

import os
from dataclasses import dataclass, fields
from pathlib import Path

import yaml

LIVEKIT_CREDENTIAL_ENV = ("LIVEKIT_API_KEY", "LIVEKIT_API_SECRET")


@dataclass(frozen=True)
class LiveKitServerConfig:
    api_key: str
    api_secret: str
    lk_port_ws: int = 7880
    lk_port_tcp: int = 7881
    lk_port_udp: int = 7882
    lk_use_external_ip: bool = False
    lk_skip_external_ip_validation: bool = False

    def __post_init__(self) -> None:
        for name in ("lk_port_ws", "lk_port_tcp", "lk_port_udp"):
            port = getattr(self, name)
            if type(port) is not int or not 1 <= port <= 65535:
                raise ValueError(f"{name} must be a port from 1 to 65535")
        for name in ("lk_use_external_ip", "lk_skip_external_ip_validation"):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f"{name} must be a boolean")


def load_server_config(path: Path | None) -> LiveKitServerConfig:
    data: dict = {}
    if path is not None:
        try:
            data = yaml.safe_load(path.read_text(encoding="utf-8"))
        except UnicodeDecodeError as exc:
            raise ValueError(f"{path}: configuration must be UTF-8 encoded") from exc
        if data is None:
            data = {}
        if not isinstance(data, dict):
            raise ValueError(f"{path}: top-level configuration must be a YAML mapping")
    settings = {field.name for field in fields(LiveKitServerConfig)} - {"api_key", "api_secret"}
    unknown = data.keys() - settings - {"api_key", "api_secret"}
    if unknown:
        names = ", ".join(sorted(map(str, unknown)))
        raise ValueError(f"{path}: unknown LiveKit server settings: {names}")
    api_key, api_secret = _credentials(data)
    return LiveKitServerConfig(api_key, api_secret, **{name: data[name] for name in settings & data.keys()})


def _credentials(data: dict) -> tuple[str, str]:
    key_var, secret_var = LIVEKIT_CREDENTIAL_ENV
    if key_var in os.environ or secret_var in os.environ:
        key, secret = os.environ.get(key_var, ""), os.environ.get(secret_var, "")
    else:
        key, secret = data.get("api_key"), data.get("api_secret")
    if not isinstance(key, str) or not key.strip() or not isinstance(secret, str) or not secret.strip():
        raise ValueError(
            "LiveKit credentials are required. Set LIVEKIT_API_KEY and LIVEKIT_API_SECRET "
            "or non-empty api_key and api_secret in the server YAML."
        )
    key, secret = key.strip(), secret.strip()
    if (key, secret) == ("devkey", "secret"):
        raise ValueError(
            "The public LiveKit development credentials require loopback mode. "
            "Run `uv run --project services/livekit-server livekit_server --dev` from the repository "
            "root without credential overrides, or configure a private pair."
        )
    return key, secret
