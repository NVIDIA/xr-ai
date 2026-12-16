# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Configuration for a locally launched LiveKit server."""
from __future__ import annotations

from dataclasses import dataclass, fields
from pathlib import Path

from device_io_hub._livekit_settings import livekit_credentials, read_yaml_mapping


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
    data = read_yaml_mapping(path) if path is not None else {}
    key, secret = livekit_credentials(data)
    settings = {field.name for field in fields(LiveKitServerConfig)} - {"api_key", "api_secret"}
    unknown = data.keys() - settings - {"api_key", "api_secret"}
    if unknown:
        names = ", ".join(sorted(map(str, unknown)))
        raise ValueError(f"{path}: unknown LiveKit server settings: {names}")
    return LiveKitServerConfig(key, secret, **{name: data[name] for name in settings & data.keys()})
