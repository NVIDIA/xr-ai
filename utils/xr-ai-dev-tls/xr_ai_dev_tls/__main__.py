# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check sample service settings and prepare development TLS before starting processes."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from urllib.parse import urlsplit

import yaml

from ._certificates import ensure_development_certificates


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
    config: dict, config_path: Path, key: str, scheme: str, default_scheme: str,
    default_port: int, port: int, path: str, *, tls_context: str = "",
) -> None:
    value = config.get(key, f"{default_scheme}://127.0.0.1:{default_port}{path}")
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
            f"or {scheme}://localhost:{port}{path} for the declared LiveKit{tls_context}. "
            "For another server, skip the sample LiveKit process (--no-local-livekit in stock samples)."
        )


def livekit_ports(
    hub_path: Path | None, livekit_path: Path | None, *, development_tls: bool = False,
) -> dict[str, int]:
    """Return the declared LiveKit ports after checking the hub connection."""
    livekit = _read_config(livekit_path) if livekit_path is not None else {}
    defaults = {"lk_port_ws": 7880, "lk_port_tcp": 7881, "https_port": 7883}
    ports = {key: livekit.get(key, value) for key, value in defaults.items()}
    for key, port in ports.items():
        if type(port) is not int or not 1 <= port <= 65535:
            raise ValueError(f"{livekit_path}: {key} must be an integer from 1 to 65535")
    if hub_path is None:
        return ports

    hub = _read_config(hub_path)
    _check_livekit_url(hub, hub_path, "lk_internal_url", "ws", "ws", defaults["lk_port_ws"], ports["lk_port_ws"], "")
    token_scheme = "https" if development_tls or livekit.get("cert_file") else "http"
    https_host = livekit.get("https_host", "0.0.0.0")
    if token_scheme == "https" and https_host not in ("0.0.0.0", "::", "localhost", "127.0.0.1"):
        raise ValueError(
            f"{livekit_path}: https_host must include loopback for the sample hub. Use 0.0.0.0, "
            "or skip the sample LiveKit process (--no-local-livekit in stock samples)."
        )
    tls_context = " with development TLS or cert_file" if token_scheme == "https" else " without a certificate"
    _check_livekit_url(
        hub, hub_path, "lk_token_url", token_scheme, "http", defaults["https_port"], ports["https_port"], "/token",
        tls_context=tls_context,
    )
    hub_room = hub.get("room_name", "xr-room")
    livekit_room = livekit.get("room_name", "xr-room")
    if hub_room != livekit_room:
        name = str(livekit_path) if livekit_path is not None else "the LiveKit defaults"
        raise ValueError(
            f"{hub_path}: room_name {hub_room!r} must match room_name {livekit_room!r} in {name}. "
            "Use matching settings in the LiveKit YAML (--livekit-config in stock samples).",
        )
    return ports


def run() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, help="DeviceIOHub YAML")
    parser.add_argument("--frontend-config", type=Path, help="Frontend YAML")
    operation = parser.add_mutually_exclusive_group()
    operation.add_argument("--check-livekit", action="store_true", help="Check the declared LiveKit settings")
    operation.add_argument("--prepare-tls", action="store_true", help="Print prepared development TLS file paths")
    parser.add_argument("--development-tls", action="store_true", help="Check LiveKit with prepared development TLS")
    parser.add_argument("--livekit-config", type=Path, help="LiveKit YAML")
    args = parser.parse_args()
    try:
        if args.prepare_tls:
            result = ensure_development_certificates()
        elif args.check_livekit:
            result = livekit_ports(args.config, args.livekit_config, development_tls=args.development_tls)
        else:
            if args.config is None or args.frontend_config is None:
                parser.error("--config and --frontend-config are required for the hub web settings check")
            result = hub_web_port(args.config, args.frontend_config)
    except KeyboardInterrupt:
        parser.exit(130)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")
    if result is not None:
        print(json.dumps(result))


if __name__ == "__main__":
    run()
