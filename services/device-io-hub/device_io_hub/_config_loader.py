# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Loads LiveKitConnectorConfig from a YAML file.

Looks for device_io_hub.yaml in the current working directory by default.
Pass --config <path> on the command line to use a different file.

Relative paths in the YAML (e.g. web_client_dir: ../../client-samples/web) are
resolved relative to the YAML file's own directory, so the file is portable
regardless of where the process is started from.
"""
from __future__ import annotations

import argparse
import dataclasses
import os
from pathlib import Path

from loguru import logger

from device_io_hub._livekit_settings import livekit_credentials, read_yaml_mapping
from device_io_hub.transport.livekit.config import LiveKitConnectorConfig
from device_io_hub.video import VideoRecorderConfig

DEFAULT_CONFIG_NAME = "device_io_hub.yaml"

_MOVED_LIVEKIT_SERVER_KEYS = {
    "lk_port_ws", "lk_port_tcp", "lk_port_udp", "lk_use_external_ip", "lk_skip_external_ip_validation",
}

# Clears web_client_dir when set; /token, /cert, /rtc stay up.
NO_WEB_CLIENT_ENV = "DEVICE_IO_HUB_NO_WEB_CLIENT"


def _web_client_disabled() -> bool:
    return os.environ.get(NO_WEB_CLIENT_ENV, "").strip().lower() in {"1", "true", "yes", "on"}


def _resolve_path(value: str, base: Path) -> str:
    p = Path(value)
    return str((base / p).resolve()) if not p.is_absolute() else value


def _warn_unknown_keys(data: dict, valid: set[str], path: Path, section: str) -> None:
    unknown = [repr(key) for key in data if key not in valid]
    if unknown:
        logger.warning(
            "{}: section {}: ignoring unknown keys: {}; accepted keys: {}",
            path, section, ", ".join(unknown), ", ".join(sorted(valid)),
        )


def load_config() -> LiveKitConnectorConfig:
    """
    Parse --config from argv, load the YAML file if it exists, and return
    a fully populated LiveKitConnectorConfig.

    A missing default file or empty YAML uses defaults. An explicitly selected
    missing file raises an error. Unknown keys warn. The LiveKit credential
    environment pair replaces both YAML credentials together.
    """
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--config", default=None)
    args, _ = parser.parse_known_args()

    config_path = Path(args.config) if args.config else Path.cwd() / DEFAULT_CONFIG_NAME

    if not config_path.exists():
        if args.config:
            raise FileNotFoundError(f"Config file not found: {config_path}")
        logger.info("No {} found; using defaults. Supply --config <path> to load a configuration", config_path)
        data: dict = {"enable_web_server": False, "web_client_dir": ""}
    else:
        logger.info("Loading config from {}", config_path)
        data = read_yaml_mapping(config_path)
        if not data:
            logger.info("{} is empty; using defaults", config_path)

    moved_keys = _MOVED_LIVEKIT_SERVER_KEYS & data.keys()
    if moved_keys:
        names = ", ".join(sorted(moved_keys))
        raise ValueError(
            f"{config_path}: move LiveKit server settings ({names}) to livekit_server.yaml. "
            "Set lk_internal_url to the server's signaling URL, including any custom port."
        )

    base = config_path.parent
    valid = {f.name for f in dataclasses.fields(LiveKitConnectorConfig)}
    _warn_unknown_keys(data, valid, config_path, "top-level")
    for name in ("web_server_host", "token_server_host"):
        if name in data and (not isinstance(data[name], str) or not data[name].strip()):
            raise ValueError(f"{config_path}: {name} must be a non-empty host name or address")
    recording = data.get("video_recording")
    if recording is not None:
        if not isinstance(recording, dict):
            raise ValueError(f"{config_path}: video_recording must be a YAML mapping")
        recording_keys = {f.name for f in dataclasses.fields(VideoRecorderConfig)} | {"enabled"}
        _warn_unknown_keys(recording, recording_keys, config_path, "video_recording")
    try:
        data["api_key"], data["api_secret"] = livekit_credentials(data)
    except ValueError as exc:
        raise ValueError(f"{config_path}: {exc}") from exc

    if _web_client_disabled():
        data["web_client_dir"] = ""

    # Resolve any relative path fields relative to the YAML file's directory.
    for key in ("web_client_dir", "browser_dir", "cert_file", "key_file"):
        if data.get(key):
            data[key] = _resolve_path(data[key], base)

    if "web_server_extra_sans" in data:
        sans = data["web_server_extra_sans"]
        if sans is None:
            data["web_server_extra_sans"] = []
        elif isinstance(sans, str):
            data["web_server_extra_sans"] = [sans]
        elif not isinstance(sans, list):
            logger.warning("web_server_extra_sans must be a list of strings; ignoring {!r}", sans)
            data["web_server_extra_sans"] = []

    filtered = {k: v for k, v in data.items() if k in valid}

    return LiveKitConnectorConfig(**filtered)
