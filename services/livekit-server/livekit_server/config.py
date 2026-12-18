# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Configuration for a locally launched LiveKit server."""
from __future__ import annotations

import os
from dataclasses import dataclass, fields, replace
from pathlib import Path

import yaml
from xr_ai_dev_tls import prepared_development_certificates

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
    https_host: str = "0.0.0.0"
    https_port: int = 7883
    cert_file: str = ""
    key_file: str = ""
    room_name: str = "xr-room"
    hub_identity: str = "xr-hub-connector"

    def __post_init__(self) -> None:
        for name in ("lk_port_ws", "lk_port_tcp", "lk_port_udp", "https_port"):
            port = getattr(self, name)
            if type(port) is not int or not 1 <= port <= 65535:
                raise ValueError(f"{name} must be a port from 1 to 65535")
        for name in ("lk_use_external_ip", "lk_skip_external_ip_validation"):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f"{name} must be a boolean")
        for name in ("https_host", "room_name", "hub_identity"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-empty string")
        for name in ("cert_file", "key_file"):
            if not isinstance(getattr(self, name), str):
                raise ValueError(f"{name} must be a path")
        if bool(self.cert_file) != bool(self.key_file):
            raise ValueError("Set both cert_file and key_file to enable LiveKit HTTPS")
        if self.cert_file and self.https_port in (self.lk_port_ws, self.lk_port_tcp):
            raise ValueError("https_port must differ from lk_port_ws and lk_port_tcp")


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
    cfg = LiveKitServerConfig(api_key, api_secret, **{name: data[name] for name in settings & data.keys()})
    if path is not None and cfg.cert_file:
        return replace(
            cfg,
            cert_file=str((path.parent / cfg.cert_file).resolve()),
            key_file=str((path.parent / cfg.key_file).resolve()),
        )
    return cfg


def with_sample_https(cfg: LiveKitServerConfig) -> LiveKitServerConfig:
    """Use the sample launcher's certificate and room settings."""
    if cfg.cert_file:
        return cfg
    prepared = prepared_development_certificates()
    if prepared is None:
        return cfg
    cert, key, _ = prepared
    room, hub_identity = cfg.room_name, cfg.hub_identity
    hub_yaml = os.environ.get("_XR_AI_LIVEKIT_SAMPLE_CONFIG")
    if hub_yaml:
        try:
            data = yaml.safe_load(Path(hub_yaml).read_text(encoding="utf-8"))
        except (UnicodeDecodeError, yaml.YAMLError) as exc:
            raise ValueError(f"{hub_yaml}: invalid DeviceIOHub YAML") from exc
        if data is None:
            data = {}
        if not isinstance(data, dict):
            raise ValueError(f"{hub_yaml}: expected a DeviceIOHub YAML mapping")
        room = data.get("room_name", room)
        hub_identity = data.get("identity", hub_identity)
    return replace(cfg, cert_file=cert, key_file=key, room_name=room, hub_identity=hub_identity)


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
