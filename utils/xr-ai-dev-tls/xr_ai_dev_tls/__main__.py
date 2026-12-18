# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check DeviceIOHub web settings before starting the frontend."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml


def _read_hub_config(config_path: Path) -> dict:
    try:
        with config_path.open(encoding="utf-8") as file:
            config = yaml.safe_load(file)
    except UnicodeDecodeError as exc:
        raise ValueError(f"{config_path}: configuration must be UTF-8 encoded") from exc
    except yaml.YAMLError as exc:
        raise ValueError(f"{config_path}: invalid YAML") from exc
    if config is None:
        return {}
    if not isinstance(config, dict):
        raise ValueError(f"{config_path}: top-level configuration must be a YAML mapping")
    return config


def hub_web_port(config_path: Path, frontend_path: Path) -> int | None:
    """Validate DeviceIOHub web settings and return its port if enabled."""
    config = _read_hub_config(config_path)
    if not config.get("enable_web_server", False):
        equivalents = {
            "cert_file": "cert_file (with development_tls: false)",
            "key_file": "key_file (with development_tls: false)",
            "web_server_host": "host",
            "web_server_port": "port",
            "web_server_tls": "development_tls",
            "web_server_extra_sans": "extra_sans",
            "web_client_livekit_url": "client_defaults.liveKitURL",
            "web_client_token_url": "client_defaults.tokenURL",
            "web_client_cloudxr_port": "client_defaults.cloudXRPort",
        }
        misplaced = [f"{key} as {equivalents[key]}" for key in equivalents if key in config]
        messages = []
        if misplaced:
            messages.append(
                f"Move these settings to {frontend_path}: {', '.join(misplaced)}. "
                "Paths resolve relative to the frontend YAML."
            )
        if "web_client_dir" in config:
            messages.append(f"Remove web_client_dir from the hub YAML. {frontend_path} owns it.")
        if messages:
            raise ValueError(f"{config_path}: the hub web server is disabled. {' '.join(messages)}")
        return None
    port = config.get("web_server_port", 8080)
    if type(port) is not int or not 1 <= port <= 65535:
        raise ValueError(f"{config_path}: web_server_port must be an integer from 1 to 65535")
    return port


def run() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="DeviceIOHub YAML")
    parser.add_argument(
        "--frontend-config", type=Path, required=True, help="Frontend YAML",
    )
    args = parser.parse_args()
    try:
        result = hub_web_port(args.config, args.frontend_config)
    except KeyboardInterrupt:
        parser.exit(130)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")
    if result is not None:
        print(json.dumps(result))


if __name__ == "__main__":
    run()
