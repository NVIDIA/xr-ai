# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Validate a declared LiveKit service against its sample hub settings."""

from pathlib import Path
from urllib.parse import urlsplit

import yaml

from .config import load_server_config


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
            "For another server, set livekit.launch_mode to reuse in the sample's services.toml."
        )


def livekit_ports(
    hub_path: Path | None, livekit_path: Path | None, *, development_tls: bool = False,
) -> dict[str, int]:
    """Return the declared LiveKit ports after checking the hub connection."""
    livekit_name = str(livekit_path) if livekit_path is not None else "the bundled LiveKit configuration"
    try:
        livekit = load_server_config(livekit_path)
    except yaml.YAMLError as exc:
        raise ValueError(f"{livekit_name}: invalid YAML") from exc
    ports = {"lk_port_ws": livekit.lk_port_ws, "lk_port_tcp": livekit.lk_port_tcp, "https_port": livekit.https_port}
    if hub_path is None:
        return ports

    hub = _read_config(hub_path)
    _check_livekit_url(hub, hub_path, "lk_internal_url", "ws", "ws", 7880, livekit.lk_port_ws, "")
    token_scheme = "https" if development_tls or livekit.cert_file else "http"
    if token_scheme == "https" and livekit.https_host not in ("0.0.0.0", "::", "localhost", "127.0.0.1"):
        raise ValueError(
            f"{livekit_name}: https_host must include loopback for the sample hub. Use 0.0.0.0, "
            "or set livekit.launch_mode to reuse in the sample's services.toml."
        )
    tls_context = " with development TLS or cert_file" if token_scheme == "https" else " without a certificate"
    _check_livekit_url(
        hub, hub_path, "lk_token_url", token_scheme, "http", 7883, livekit.https_port, "/token",
        tls_context=tls_context,
    )
    hub_room = hub.get("room_name", "xr-room")
    livekit_room = livekit.room_name
    if hub_room != livekit_room:
        raise ValueError(
            f"{hub_path}: room_name {hub_room!r} must match room_name {livekit_room!r} in {livekit_name}. "
            "Set livekit.config in the sample's services.toml to use a custom LiveKit YAML.",
        )
    return ports
