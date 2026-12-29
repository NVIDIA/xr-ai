# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Loads LiveKitConnectorConfig from a YAML file.

Looks for device_io_hub.yaml in the current working directory by default.
Pass --config <path> on the command line to use a different file.

"""
from __future__ import annotations

import argparse
import dataclasses
from pathlib import Path

import yaml
from loguru import logger

from device_io_hub.transport.livekit.config import LiveKitConnectorConfig
from device_io_hub.video import VideoRecorderConfig

DEFAULT_CONFIG_NAME = "device_io_hub.yaml"


def _warn_unknown_keys(data: dict, valid: set[str], path: Path, section: str) -> None:
    unknown = [repr(key) for key in data if key not in valid]
    if unknown:
        logger.warning(
            "{}: section {}: ignoring unknown keys: {}; accepted keys: {}",
            path, section, ", ".join(unknown), ", ".join(sorted(valid)),
        )


def load_config() -> LiveKitConnectorConfig:
    """Load the Hub configuration from the selected YAML or service defaults."""
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--config", default=None)
    args, _ = parser.parse_known_args()

    config_path = Path(args.config) if args.config else Path.cwd() / DEFAULT_CONFIG_NAME

    if not config_path.exists():
        if args.config:
            raise FileNotFoundError(f"Config file not found: {config_path}")
        logger.info("No {} found; using defaults. Supply --config <path> to load a configuration", config_path)
        return LiveKitConnectorConfig()

    logger.info("Loading config from {}", config_path)
    try:
        with config_path.open(encoding="utf-8") as f:
            data = yaml.safe_load(f)
    except UnicodeDecodeError as exc:
        raise ValueError(f"{config_path}: configuration must be UTF-8 encoded") from exc
    if data is None:
        logger.info("{} is empty; using defaults", config_path)
        data = {}
    if not isinstance(data, dict):
        raise ValueError(f"{config_path}: top-level configuration must be a YAML mapping")

    valid = {f.name for f in dataclasses.fields(LiveKitConnectorConfig)}
    _warn_unknown_keys(data, valid, config_path, "top-level")
    recording = data.get("video_recording")
    if recording is not None:
        if not isinstance(recording, dict):
            raise ValueError(f"{config_path}: video_recording must be a YAML mapping")
        recording_keys = {f.name for f in dataclasses.fields(VideoRecorderConfig)} | {"enabled"}
        _warn_unknown_keys(recording, recording_keys, config_path, "video_recording")
    filtered = {k: v for k, v in data.items() if k in valid}

    return LiveKitConnectorConfig(**filtered)
