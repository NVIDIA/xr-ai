# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Serve the public web frontend and forward configured routes."""

from __future__ import annotations

import argparse
import errno
import ipaddress
import json
import signal
import socket
import ssl
from pathlib import Path
from urllib.parse import urlsplit

import uvicorn
import yaml
from loguru import logger
from xr_ai_dev_tls import ensure_development_certificates, prepared_development_certificates, read_public_root_ca
from xr_ai_logging import setup_logging

from ._app import build_app
from .config import FrontendConfig, load_config


def _address(host: str, port: int) -> str:
    return f"[{host}]:{port}" if ":" in host else f"{host}:{port}"


def _check_bind(config: FrontendConfig, reserved_ports: dict[int, str]) -> None:
    if config.port in reserved_ports:
        raise ValueError(f"frontend port {config.port} is reserved for {reserved_ports[config.port]}")
    family = socket.AF_INET6 if ":" in config.host else socket.AF_INET
    try:
        with socket.socket(family, socket.SOCK_STREAM) as listener:
            listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            listener.bind((config.host, config.port))
    except socket.gaierror as exc:
        raise ValueError(f"frontend host {config.host} does not resolve ({exc})") from None
    except OSError as exc:
        if exc.errno == errno.EADDRNOTAVAIL:
            raise ValueError(f"frontend host {config.host} is not an address on this host") from None
        address = _address(config.host, config.port)
        message = f"could not bind frontend on {address}: {exc}"
        if exc.errno == errno.EADDRINUSE:
            message += f". Check for a listener with 'sudo fuser -v {config.port}/tcp'."
        raise ValueError(message) from None


def _upstream_addresses(host: str, port: int) -> set[str]:
    try:
        answers = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except socket.gaierror as exc:
        raise ValueError(f"could not resolve upstream host {host!r}: {exc}") from None

    addresses = set()
    for *_, sockaddr in answers:
        address = ipaddress.ip_address(sockaddr[0])
        if isinstance(address, ipaddress.IPv6Address) and address.ipv4_mapped:
            address = address.ipv4_mapped
        addresses.add("loopback" if address.is_loopback or address.is_unspecified else str(address))
    return addresses


def _check_reserved_upstreams(config: FrontendConfig, reserved: list[str]) -> None:
    endpoints: dict[int, set[str]] = {}
    for value in reserved:
        endpoint = urlsplit("//" + value)
        if endpoint.hostname is None or endpoint.port is None:
            raise ValueError(f"reserved upstream must be a host:port, got {value!r}")
        endpoints.setdefault(endpoint.port, set()).update(_upstream_addresses(endpoint.hostname, endpoint.port))
    for route in config.routes:
        url = urlsplit(route.upstream)
        port = url.port or (443 if url.scheme in {"https", "wss"} else 80)
        if port in endpoints and endpoints[port] & _upstream_addresses(url.hostname, port):
            raise ValueError(f"frontend route {route.path!r} targets reserved upstream {url.netloc}")


def _port_owners(values: list[str]) -> dict[int, str]:
    ports = {}
    for value in values:
        port, delimiter, owner = value.partition("=")
        if not port.isascii() or not port.isdecimal() or not delimiter or not owner or not 1 <= int(port) <= 65535:
            raise ValueError(f"reserved port must be a port=owner, got {value!r}")
        ports[int(port)] = owner
    return ports


class _FrontendServer(uvicorn.Server):
    def __init__(self, config: uvicorn.Config, ready_file: Path | None) -> None:
        super().__init__(config)
        self._ready_file = ready_file

    async def startup(self, sockets=None) -> None:
        await super().startup(sockets=sockets)
        if self.started:
            host = "localhost" if self.config.host in {"0.0.0.0", "::"} else self.config.host
            scheme = "https" if self.config.is_ssl else "http"
            logger.info("Web client: {}://{}", scheme, _address(host, self.config.port))
            if self._ready_file is not None:
                self._ready_file.touch()


def _load_tls(config: FrontendConfig) -> tuple[Path | None, Path | None, ssl.SSLContext, bytes | None]:
    cert, key, ca = config.cert_file, config.key_file, config.ca_file
    if config.development_tls:
        prepared = prepared_development_certificates() or ensure_development_certificates(config.extra_sans)
        cert, key, ca = map(Path, prepared)
    if cert is not None:
        ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER).load_cert_chain(cert, key)
    tls = ssl.create_default_context()
    if config.development_tls and ca is not None:
        tls.load_verify_locations(cafile=str(ca))
    if config.upstream_ca_file is not None:
        tls.load_verify_locations(cafile=str(config.upstream_ca_file))
    public_ca = read_public_root_ca(str(ca)) if ca is not None else None
    return cert, key, tls, public_ca


def _serve(config: FrontendConfig, ready_file: Path | None) -> None:
    cert, key, tls, public_ca = _load_tls(config)
    app = build_app(config, tls=tls, public_ca=public_ca)
    server = _FrontendServer(
        uvicorn.Config(
            app, host=config.host, port=config.port,
            ssl_certfile=cert, ssl_keyfile=key, ws_per_message_deflate=False,
            proxy_headers=False, access_log=False, log_level="warning", timeout_graceful_shutdown=3,
        ),
        ready_file,
    )

    def stop_on_hangup(_signum, _frame):
        server.should_exit = True

    previous = signal.signal(signal.SIGHUP, stop_on_hangup)
    try:
        # Use the same wildcard socket behavior as the configuration check.
        with server.config.bind_socket() as listener:
            server.run(sockets=[listener])
    finally:
        signal.signal(signal.SIGHUP, previous)


def run() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="Frontend YAML")
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--ready-file", type=Path, help="Touch this file when the listener is ready")
    options.add_argument("--check-config", action="store_true", help="Validate routes, TLS files and the listener bind")
    options.add_argument("--prepare-tls", action="store_true", help="Print prepared development TLS file paths as JSON")
    parser.add_argument("--reserved-port", action="append", default=[], metavar="PORT=OWNER",
                        help="Port reserved for another service during the bind check")
    parser.add_argument("--reserved-upstream", action="append", default=[], metavar="HOST:PORT",
                        help="Reject configured routes to this private endpoint during preflight")
    args = parser.parse_args()
    try:
        config = load_config(args.config)
        if args.prepare_tls:
            if config.development_tls:
                print(json.dumps(ensure_development_certificates(config.extra_sans)))
        elif args.check_config:
            _check_reserved_upstreams(config, args.reserved_upstream)
            _load_tls(config)
            _check_bind(config, _port_owners(args.reserved_port))
        else:
            setup_logging("web-frontend")
            _serve(config, args.ready_file)
    except (OSError, ValueError, yaml.YAMLError) as exc:
        parser.exit(1, f"{args.config}: {exc}\n")


if __name__ == "__main__":
    run()
