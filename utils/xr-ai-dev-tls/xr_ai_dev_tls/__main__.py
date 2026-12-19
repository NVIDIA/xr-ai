# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check related sample service settings before starting processes."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from urllib.parse import urlsplit

import yaml


def _read_config(config_path: Path) -> dict:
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
    config = _read_config(config_path)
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


def _check_livekit_url(
    config: dict, config_path: Path, key: str, scheme: str, default_port: int, port: int, path: str,
) -> None:
    value = config.get(key, f"{scheme}://127.0.0.1:{default_port}{path}")
    try:
        url = urlsplit(value) if isinstance(value, str) else urlsplit("")
        valid = (
            url.scheme == scheme
            and url.hostname in {"127.0.0.1", "localhost"}
            and url.port == port
            and (url.path == path or not path and url.path == "/")
        )
    except ValueError:
        valid = False
    if not valid:
        raise ValueError(
            f"{config_path}: {key} must be {scheme}://127.0.0.1:{port}{path} "
            f"or {scheme}://localhost:{port}{path} for the declared LiveKit. "
            "For another server, skip the sample LiveKit process (--no-local-livekit in stock samples)."
        )


def livekit_ports(hub_path: Path | None, livekit_path: Path | None) -> dict[str, int]:
    """Return the declared LiveKit ports after checking the hub connection."""
    livekit = _read_config(livekit_path) if livekit_path is not None else {}
    defaults = {"lk_port_ws": 7880, "lk_port_tcp": 7881, "https_port": 7883, "token_issuer_port": 7884}
    ports = {key: livekit.get(key, value) for key, value in defaults.items()}
    for key, port in ports.items():
        if type(port) is not int or not 1 <= port <= 65535:
            raise ValueError(f"{livekit_path}: {key} must be an integer from 1 to 65535")
    if hub_path is None:
        return ports

    hub = _read_config(hub_path)
    _check_livekit_url(hub, hub_path, "lk_internal_url", "ws", defaults["lk_port_ws"], ports["lk_port_ws"], "")
    _check_livekit_url(
        hub, hub_path, "lk_token_url", "http", defaults["token_issuer_port"], ports["token_issuer_port"], "/token",
    )
    for hub_key, livekit_key, default in (
        ("room_name", "room_name", "xr-room"),
        ("identity", "hub_identity", "xr-hub-connector"),
    ):
        hub_value = hub.get(hub_key, default)
        livekit_value = livekit.get(livekit_key, default)
        if hub_value != livekit_value:
            name = str(livekit_path) if livekit_path is not None else "the LiveKit defaults"
            raise ValueError(
                f"{hub_path}: {hub_key} {hub_value!r} must match {livekit_key} {livekit_value!r} in {name}. "
                "Use matching settings in the LiveKit YAML (--livekit-config in stock samples)."
            )
    return ports


def run() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, help="DeviceIOHub YAML")
    parser.add_argument("--frontend-config", type=Path, help="Frontend YAML")
    parser.add_argument("--check-livekit", action="store_true", help="Check the declared LiveKit settings")
    parser.add_argument("--livekit-config", type=Path, help="LiveKit YAML")
    args = parser.parse_args()
    if not args.check_livekit and (args.config is None or args.frontend_config is None):
        parser.error("--config and --frontend-config are required for the hub web settings check")
    try:
        result = (
            livekit_ports(args.config, args.livekit_config) if args.check_livekit
            else hub_web_port(args.config, args.frontend_config)
        )
    except KeyboardInterrupt:
        parser.exit(130)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")
    if result is not None:
        print(json.dumps(result))


if __name__ == "__main__":
    run()
