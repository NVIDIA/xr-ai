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

import yaml
from loguru import logger
from xr_ai_dev_tls import normalize_extra_sans

from device_io_hub.transport.livekit.config import LiveKitConnectorConfig
from device_io_hub.video import VideoRecorderConfig

DEFAULT_CONFIG_NAME = "device_io_hub.yaml"

_MOVED_LIVEKIT_SERVER_KEYS = {
    "lk_port_ws", "lk_port_tcp", "lk_port_udp", "lk_use_external_ip", "lk_skip_external_ip_validation",
}

# Disables static web assets. The web server can still serve the public CA and settings.
NO_WEB_CLIENT_ENV = "DEVICE_IO_HUB_NO_WEB_CLIENT"


def _web_client_disabled() -> bool:
    return os.environ.get(NO_WEB_CLIENT_ENV, "").strip().lower() in {"1", "true", "yes", "on"}


def read_yaml_mapping(path: Path) -> dict:
    try:
        with path.open(encoding="utf-8") as file:
            data = yaml.safe_load(file)
    except UnicodeDecodeError as exc:
        raise ValueError(f"{path}: configuration must be UTF-8 encoded") from exc
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ValueError(f"{path}: top-level configuration must be a YAML mapping")
    return data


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
    missing file raises an error. Unknown keys warn.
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

    if {"api_key", "api_secret"} & data.keys():
        raise ValueError(
            f"{config_path}: remove api_key and api_secret from the hub YAML. "
            "Set lk_token_url to the configured room token issuer."
        )

    retired_web_settings = {
        "enable_token_server", "token_server_host", "token_server_port", "token_server_url", "browser_dir",
    } & data.keys()
    if retired_web_settings:
        names = ", ".join(sorted(retired_web_settings))
        raise ValueError(
            f"{config_path}: remove retired hub token server settings ({names}). "
            "Use web_client_dir for static files and configure web_client_livekit_url and web_client_token_url."
        )

    base = config_path.parent
    valid = {f.name for f in dataclasses.fields(LiveKitConnectorConfig)}
    _warn_unknown_keys(data, valid, config_path, "top-level")
    if "web_server_host" in data and (
        not isinstance(data["web_server_host"], str) or not data["web_server_host"].strip()
    ):
        raise ValueError(f"{config_path}: web_server_host must be a non-empty host name or address")
    recording = data.get("video_recording")
    if recording is not None:
        if not isinstance(recording, dict):
            raise ValueError(f"{config_path}: video_recording must be a YAML mapping")
        recording_keys = {f.name for f in dataclasses.fields(VideoRecorderConfig)} | {"enabled"}
        _warn_unknown_keys(recording, recording_keys, config_path, "video_recording")
    if _web_client_disabled():
        data["web_client_dir"] = ""
    # The sample HTTPS listener uses the YAML's public address, so the hub
    # binds its private listener to the loopback port supplied by the launcher.
    if sample_web_port := os.environ.get("_XR_AI_SAMPLE_HUB_WEB_PORT"):
        data["web_server_host"] = "127.0.0.1"
        data["web_server_port"] = int(sample_web_port)

    # Resolve any relative path fields relative to the YAML file's directory.
    for key in ("web_client_dir", "cert_file", "key_file"):
        if data.get(key):
            data[key] = _resolve_path(data[key], base)

    if "web_server_extra_sans" in data:
        data["web_server_extra_sans"] = normalize_extra_sans(data["web_server_extra_sans"])

    filtered = {k: v for k, v in data.items() if k in valid}

    return LiveKitConnectorConfig(**filtered)
