# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Configuration for a locally launched LiveKit server."""
from __future__ import annotations

import os
import secrets
import stat
from dataclasses import dataclass, field, replace
from pathlib import Path

import yaml
from _xr_ai_dev_tls import ensure_development_certificates
from _xr_ai_service_config import load_yaml_overlay


@dataclass(frozen=True)
class LiveKitServerConfig:
    api_key: str = field(repr=False)
    api_secret: str = field(repr=False)
    lk_port_ws: int = 7880
    lk_port_tcp: int = 7881
    lk_port_udp: int = 7882
    lk_use_external_ip: bool = False
    lk_skip_external_ip_validation: bool = False
    https_host: str = "127.0.0.1"
    https_port: int = 7883
    cert_file: str = ""
    key_file: str = ""
    development_tls: bool = False
    extra_sans: tuple[str, ...] = ()
    _development_ca: str = field(default="", init=False, repr=False)
    room_name: str = "xr-room"

    def __post_init__(self) -> None:
        for name in ("lk_port_ws", "lk_port_tcp", "lk_port_udp", "https_port"):
            port = getattr(self, name)
            if type(port) is not int or not 1 <= port <= 65535:
                raise ValueError(f"{name} must be a port from 1 to 65535")
        for name in ("lk_use_external_ip", "lk_skip_external_ip_validation", "development_tls"):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f"{name} must be a boolean")
        for name in ("https_host", "room_name"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-empty string")
        for name in ("cert_file", "key_file"):
            if not isinstance(getattr(self, name), str):
                raise ValueError(f"{name} must be a path")
        if not isinstance(self.extra_sans, (tuple, list)) or any(
            not isinstance(value, str) for value in self.extra_sans
        ):
            raise ValueError("extra_sans must be a list of strings")
        if self.development_tls and self.cert_file:
            raise ValueError("Choose development TLS or explicit certificate paths")
        if bool(self.cert_file) != bool(self.key_file):
            raise ValueError("Set both cert_file and key_file to enable LiveKit HTTPS")
        if self.https_port in (self.lk_port_ws, self.lk_port_tcp):
            raise ValueError("https_port must differ from lk_port_ws and lk_port_tcp")


def load_server_config(path: Path | None) -> LiveKitServerConfig:
    data, directory = load_yaml_overlay(__file__, path)
    credentials = data.pop("credentials_file", None)
    if credentials is not None:
        api_key, api_secret = _read_credentials_file(credentials, directory)
    else:
        api_key, api_secret = "xr-ai-" + secrets.token_hex(16), secrets.token_hex(32)
    try:
        cfg = LiveKitServerConfig(api_key, api_secret, **data)
    except ValueError as exc:
        raise ValueError(f"{path or directory / 'default.yaml'}: {exc}") from None
    if cfg.cert_file:
        return replace(
            cfg,
            cert_file=str((directory / cfg.cert_file).resolve()),
            key_file=str((directory / cfg.key_file).resolve()),
        )
    return cfg


def with_prepared_tls(cfg: LiveKitServerConfig) -> LiveKitServerConfig:
    """Prepare the shared leaf before admitting token or signaling requests."""
    if not cfg.development_tls:
        return cfg
    cert, key, ca = ensure_development_certificates(cfg.extra_sans)
    prepared = replace(cfg, development_tls=False, cert_file=cert, key_file=key)
    object.__setattr__(prepared, "_development_ca", ca)
    return prepared


def _read_credentials_file(file: object, directory: Path) -> tuple[str, str]:
    if not isinstance(file, str) or not file.strip():
        raise ValueError("credentials_file must be a path to a private YAML file")
    path = directory / file
    try:
        descriptor = os.open(path, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW)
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
            f"credentials_file {path}: the public LiveKit development credentials are unsupported",
        )
    if len(secret) < 32:
        raise ValueError(f"credentials_file {path}: api_secret must be at least 32 characters")
    return key, secret
