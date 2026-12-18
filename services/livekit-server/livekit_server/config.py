# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Configuration for a locally launched LiveKit server."""
from __future__ import annotations

import os
import secrets
import stat
from dataclasses import dataclass, field, fields, replace
from pathlib import Path

import yaml
from xr_ai_dev_tls import prepared_development_certificates


@dataclass(frozen=True)
class LiveKitServerConfig:
    api_key: str = field(repr=False)
    api_secret: str = field(repr=False)
    lk_port_ws: int = 7880
    lk_port_tcp: int = 7881
    lk_port_udp: int = 7882
    lk_use_external_ip: bool = False
    lk_skip_external_ip_validation: bool = False
    https_host: str = "0.0.0.0"
    https_port: int = 7883
    token_issuer_port: int = 7884
    cert_file: str = ""
    key_file: str = ""
    room_name: str = "xr-room"
    hub_identity: str = "xr-hub-connector"

    def __post_init__(self) -> None:
        for name in ("lk_port_ws", "lk_port_tcp", "lk_port_udp", "https_port", "token_issuer_port"):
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
        reserved_ports = {self.lk_port_ws, self.lk_port_tcp}
        if self.cert_file:
            reserved_ports.add(self.https_port)
        if self.token_issuer_port in reserved_ports:
            raise ValueError("token_issuer_port must differ from the LiveKit TCP ports")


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
    settings = {item.name for item in fields(LiveKitServerConfig)} - {"api_key", "api_secret"}
    unknown = data.keys() - settings - {"credentials_file"}
    if unknown:
        names = ", ".join(sorted(map(str, unknown)))
        if unknown & {"api_key", "api_secret"}:
            raise ValueError(f"{path}: move api_key and api_secret into a private credentials_file")
        raise ValueError(f"{path}: unknown LiveKit server settings: {names}")
    if "credentials_file" in data:
        api_key, api_secret = _read_credentials_file(data["credentials_file"], path)
    else:
        api_key, api_secret = "xr-ai-" + secrets.token_hex(16), secrets.token_hex(32)
    cfg = LiveKitServerConfig(api_key, api_secret, **{name: data[name] for name in settings & data.keys()})
    if path is not None and cfg.cert_file:
        return replace(
            cfg,
            cert_file=str((path.parent / cfg.cert_file).resolve()),
            key_file=str((path.parent / cfg.key_file).resolve()),
        )
    return cfg


def with_sample_config(cfg: LiveKitServerConfig) -> LiveKitServerConfig:
    """Use the sample launcher's certificate and room settings."""
    prepared = prepared_development_certificates() if not cfg.cert_file else None
    hub_yaml = os.environ.get("_XR_AI_LIVEKIT_SAMPLE_CONFIG")
    if prepared is None and not hub_yaml:
        return cfg
    cert, key = prepared[:2] if prepared is not None else (cfg.cert_file, cfg.key_file)
    room, hub_identity = cfg.room_name, cfg.hub_identity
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
    try:
        return replace(
            cfg, cert_file=cert, key_file=key, room_name=room, hub_identity=hub_identity,
            https_host="127.0.0.1" if hub_yaml else cfg.https_host,
        )
    except ValueError as exc:
        if hub_yaml:
            raise ValueError(f"{hub_yaml}: {exc}") from exc
        raise


def _read_credentials_file(file: object, config_path: Path | None) -> tuple[str, str]:
    if not isinstance(file, str) or not file.strip() or config_path is None:
        raise ValueError(f"{config_path}: credentials_file must be a path to a private YAML file")
    path = config_path.parent / file
    try:
        descriptor = os.open(path.resolve(), os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW)
        with os.fdopen(descriptor, encoding="utf-8") as stream:
            metadata = os.fstat(stream.fileno())
            if not stat.S_ISREG(metadata.st_mode):
                raise ValueError(f"credentials_file {path} must be a regular file")
            if metadata.st_mode & 0o077 or metadata.st_uid != os.geteuid():
                raise ValueError(
                    f"credentials_file {path} must be owned by the service user with owner-only permissions",
                )
            data = yaml.safe_load(stream)
    except OSError as exc:
        raise ValueError(f"credentials_file {path}: {exc.strerror}") from None
    except (UnicodeError, yaml.YAMLError, RecursionError):
        raise ValueError(f"credentials_file {path}: invalid LiveKit credentials YAML") from None
    if not isinstance(data, dict) or data.keys() != {"api_key", "api_secret"}:
        raise ValueError(f"credentials_file {path} must contain api_key and api_secret")
    key, secret = data["api_key"], data["api_secret"]
    if not isinstance(key, str) or not key.strip() or not isinstance(secret, str) or not secret.strip():
        raise ValueError(f"credentials_file {path}: api_key and api_secret must be non-empty strings")
    key, secret = key.strip(), secret.strip()
    if (key, secret) == ("devkey", "secret"):
        raise ValueError(
            f"credentials_file {path}: the public LiveKit development credentials are only available with --dev",
        )
    if len(secret) < 32:
        raise ValueError(f"credentials_file {path}: api_secret must be at least 32 characters")
    return key, secret
