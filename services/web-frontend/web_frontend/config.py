# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Public listener, client settings, and explicit upstream routes."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field, fields
from pathlib import Path
from urllib.parse import urlsplit

import yaml
from xr_ai_dev_tls import normalize_extra_sans

_HTTP_METHODS = {"GET", "HEAD", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"}
_FRONTEND_PATHS = {"/", "/cert", "/connection-config.json"}


@dataclass(frozen=True)
class Route:
    path: str
    upstream: str
    methods: tuple[str, ...] = ()
    same_origin: bool = False
    keepalive: bool = True

    def __post_init__(self):
        if not isinstance(self.path, str) or not re.fullmatch(r"/[A-Za-z0-9._~/-]+", self.path):
            raise ValueError(f"route path {self.path!r} must be a literal absolute URL path")
        if self.path in _FRONTEND_PATHS or any(part in {".", ".."} for part in self.path.split("/")):
            raise ValueError(f"route path {self.path!r} is reserved or invalid")
        if not isinstance(self.upstream, str) or any(ord(c) <= 32 for c in self.upstream):
            raise ValueError(f"{self.path}: upstream must be a URL")
        upstream = urlsplit(self.upstream)
        if (upstream.scheme not in {"http", "https", "ws", "wss"} or not upstream.hostname
                or upstream.username is not None or upstream.query or upstream.fragment
                or upstream.port == 0):
            raise ValueError(f"{self.path}: upstream must be an HTTP or WebSocket URL without credentials or a query")
        if self.methods and (self.websocket or any(method not in _HTTP_METHODS for method in self.methods)):
            raise ValueError(f"{self.path}: methods must list supported HTTP methods on an HTTP route")
        if type(self.same_origin) is not bool or type(self.keepalive) is not bool:
            raise ValueError(f"{self.path}: same_origin and keepalive must be booleans")
        if not self.websocket and (self.same_origin or not self.keepalive):
            raise ValueError(f"{self.path}: same_origin and keepalive apply to WebSocket routes")

    @property
    def websocket(self) -> bool:
        return urlsplit(self.upstream).scheme in {"ws", "wss"}

    @property
    def http_methods(self) -> tuple[str, ...]:
        return self.methods or ("GET", "HEAD")


@dataclass(frozen=True)
class FrontendConfig:
    host: str = "0.0.0.0"
    port: int = 8080
    web_client_dir: Path | None = None
    client_defaults: dict = field(default_factory=dict)
    routes: tuple[Route, ...] = ()
    development_tls: bool = False
    extra_sans: tuple[str, ...] = ()
    cert_file: Path | None = None
    key_file: Path | None = None
    ca_file: Path | None = None
    upstream_ca_file: Path | None = None

    def __post_init__(self):
        if not isinstance(self.host, str) or not self.host.strip():
            raise ValueError("host must be a non-empty host name or address")
        if type(self.port) is not int or not 1 <= self.port <= 65535:
            raise ValueError("port must be an integer from 1 to 65535")
        if type(self.development_tls) is not bool:
            raise ValueError("development_tls must be a boolean")
        if bool(self.cert_file) != bool(self.key_file):
            raise ValueError("set both cert_file and key_file to use your own TLS certificate")
        if self.development_tls and (self.cert_file or self.ca_file):
            raise ValueError("remove cert_file and ca_file or turn off development_tls")
        if self.web_client_dir is not None and not self.web_client_dir.is_dir():
            raise ValueError(f"web_client_dir does not exist: {self.web_client_dir}")
        if not isinstance(self.client_defaults, dict) or not all(isinstance(key, str) for key in self.client_defaults):
            raise ValueError("client_defaults must be a mapping of public browser settings")
        self._validate_client_defaults()
        try:
            json.dumps(self.client_defaults, allow_nan=False)
        except (ValueError, TypeError) as exc:
            raise ValueError("client_defaults must contain JSON values") from exc
        seen: set[tuple[str, str]] = set()
        for route in self.routes:
            for method in ("WS",) if route.websocket else route.http_methods:
                key = (route.path, method)
                if key in seen:
                    raise ValueError(f"duplicate frontend route {method} {route.path}")
                seen.add(key)


    def _validate_client_defaults(self) -> None:
        for key, schemes in (("liveKitURL", {"ws", "wss"}), ("tokenURL", {"http", "https"})):
            if key not in self.client_defaults:
                continue
            value = self.client_defaults[key]
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"client_defaults.{key} must be a non-empty URL")
            url = urlsplit(value)
            if url.scheme not in schemes or not url.hostname or url.port == 0:
                raise ValueError(f"client_defaults.{key} must use {', '.join(sorted(schemes))} and a valid host")
            if "{host}" in value:
                secure = self.development_tls or self.cert_file is not None
                scheme = ("wss" if secure else "ws") if key == "liveKitURL" else ("https" if secure else "http")
                default_port = 443 if secure else 80
                if url.hostname != "{host}" or url.scheme != scheme or (url.port or default_port) != self.port:
                    raise ValueError(f"client_defaults.{key} must use {scheme} and the frontend port {self.port}")
        cloudxr_port = self.client_defaults.get("cloudXRPort")
        if "cloudXRPort" in self.client_defaults and (type(cloudxr_port) is not int or not 1 <= cloudxr_port <= 65535):
            raise ValueError("client_defaults.cloudXRPort must be an integer port from 1 to 65535")
        same_origin = self.client_defaults.get("cloudXRSameOrigin", False)
        if type(same_origin) is not bool:
            raise ValueError("client_defaults.cloudXRSameOrigin must be a boolean")
        if same_origin and cloudxr_port != self.port:
            raise ValueError(f"client_defaults.cloudXRPort must match the frontend port {self.port}")


def load_config(path: Path) -> FrontendConfig:
    """Read routes and resolve file paths relative to the frontend YAML."""
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError("configuration must be a YAML mapping")
    unknown = config.keys() - {item.name for item in fields(FrontendConfig)}
    if unknown:
        raise ValueError("unknown frontend settings: " + ", ".join(sorted(map(str, unknown))))
    for key in ("web_client_dir", "cert_file", "key_file", "ca_file", "upstream_ca_file"):
        value = config.get(key)
        if value is not None:
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{key} must be a file or directory path")
            config[key] = (path.parent / value).resolve()
    routes = config.get("routes", [])
    if not isinstance(routes, list):
        raise ValueError("routes must be a list")
    parsed = []
    for entry in routes:
        if not isinstance(entry, dict) or not {"path", "upstream"} <= entry.keys():
            raise ValueError("each route needs path and upstream")
        unknown = entry.keys() - {item.name for item in fields(Route)}
        if unknown:
            names = ", ".join(sorted(map(str, unknown)))
            raise ValueError(f"route {entry['path']!r} has unknown settings: {names}")
        methods = entry.get("methods", [])
        if not isinstance(methods, list) or not all(isinstance(method, str) for method in methods):
            raise ValueError("methods must be a list of HTTP methods")
        parsed.append(Route(**{**entry, "methods": tuple(methods)}))
    config["routes"] = tuple(parsed)
    sans = config.get("extra_sans", [])
    if not isinstance(sans, list) or not all(isinstance(entry, str) for entry in sans):
        raise ValueError("extra_sans must be a list of DNS names or IP addresses")
    config["extra_sans"] = tuple(normalize_extra_sans(sans))
    return FrontendConfig(**config)
