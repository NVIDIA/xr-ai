# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Route the stock sample's public HTTPS and WebSockets to local services."""
from __future__ import annotations

import argparse
import asyncio
import errno
import os
import signal
import socket
import ssl
from pathlib import Path
from urllib.parse import urlsplit

import httpx
import uvicorn
import yaml
from fastapi import FastAPI, Request, Response, WebSocket
from loguru import logger
from xr_ai_dev_tls import prepared_development_certificates
from xr_ai_livekit_http import mount_rtc_proxy, proxy_signaling_websocket
from xr_ai_logging import setup_logging

from ._docker import StartupError
from ._https import _Endpoint

_REQUEST_HEADERS = {
    "host", "range", "if-range", "if-none-match", "if-modified-since",
}
_RESPONSE_HEADERS = {
    "accept-ranges", "cache-control", "content-disposition", "content-range",
    "content-type", "etag", "last-modified", "location",
}


def _build_gateway(http: httpx.AsyncClient, hub_port: int, *, cloudxr: bool) -> FastAPI:
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    hub_url = httpx.URL(f"https://127.0.0.1:{hub_port}")
    livekit_url = httpx.URL("https://127.0.0.1:7883")
    mount_rtc_proxy(
        app, client=http, lk_internal_http="http://127.0.0.1:7880", lk_internal_ws="ws://127.0.0.1:7880",
    )

    async def forward(request: Request, address: httpx.URL, path: bytes) -> Response:
        query = request.scope["query_string"]
        try:
            url = address.copy_with(raw_path=path + (b"?" + query if query else b""))
        except (httpx.InvalidURL, ValueError):
            return Response("Invalid request target.", status_code=400)
        headers = {name: value for name, value in request.headers.items() if name in _REQUEST_HEADERS}
        try:
            # A shared client must not reuse its upstream cookie jar for browser requests.
            upstream = await http.send(httpx.Request(request.method, url, headers=headers))
        except httpx.RequestError as exc:
            logger.warning("Sample HTTPS could not reach {}: {}", address, type(exc).__name__)
            return Response("The sample service is unavailable.", status_code=502)
        response_headers = {name: value for name, value in upstream.headers.items() if name in _RESPONSE_HEADERS}
        if request.method == "HEAD" and "content-length" in upstream.headers:
            response_headers["content-length"] = upstream.headers["content-length"]
        return Response(upstream.content, status_code=upstream.status_code, headers=response_headers)

    @app.get("/token")
    @app.get("/token/", include_in_schema=False)
    async def token(request: Request) -> Response:
        return await forward(request, livekit_url, b"/token")

    if cloudxr:
        @app.websocket("/sign_in")
        async def cloudxr_signaling(client: WebSocket) -> None:
            if client.headers.get("origin") != f"https://{client.headers.get('host')}":
                await client.close(code=1008)
                return
            query = client.scope["query_string"].decode("ascii")
            # CloudXR Runtime owns its signaling keepalive.
            await proxy_signaling_websocket(
                client, f"ws://127.0.0.1:49100/sign_in?{query}", ping_interval=None, ping_timeout=None,
            )

    @app.api_route("/{path:path}", methods=["GET", "HEAD"])
    async def page(request: Request) -> Response:
        return await forward(request, hub_url, request.scope["raw_path"])

    return app


def _public_address(config_path: Path, *, cloudxr: bool) -> tuple[str, int]:
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if cfg is None:
        cfg = {}
    if not isinstance(cfg, dict):
        raise ValueError(f"{config_path}: expected a DeviceIOHub YAML mapping")
    host = cfg.get("web_server_host", "0.0.0.0")
    port = cfg.get("web_server_port", 8080)
    if not isinstance(host, str) or not host.strip():
        raise ValueError(f"{config_path}: web_server_host must be a non-empty host name or address")
    if type(port) is not int or not 1 <= port <= 65535:
        raise ValueError(f"{config_path}: web_server_port must be an integer port from 1 to 65535")
    for key in ("web_client_livekit_url", "web_client_token_url"):
        url = cfg.get(key)
        if isinstance(url, str):
            endpoint = urlsplit(url)
            if endpoint.hostname == "{host}":
                if endpoint.scheme not in {"https", "wss"}:
                    raise ValueError(f"{config_path}: {key} must use HTTPS or WSS with {{host}}")
                if (endpoint.port or 443) != port:
                    raise ValueError(f"{config_path}: {key} must use web_server_port {port} with {{host}}")
    if cloudxr and cfg.get("web_client_cloudxr_port", port) != port:
        raise ValueError(f"{config_path}: web_client_cloudxr_port must match web_server_port {port}")
    return host, port


def _check_bind(config_path: Path, host: str, port: int, hub_port: int, *, owns_cloudxr: bool = False) -> None:
    occupied_by = {
        hub_port: "the hub backend",
        7880: "LiveKit signaling",
        7881: "LiveKit WebRTC TCP fallback",
        7883: "LiveKit HTTPS",
        7884: "the hub token issuer",
    }
    if owns_cloudxr:
        occupied_by[49100] = "CloudXR Runtime signaling"
    if port in occupied_by:
        raise ValueError(f"{config_path}: web_server_port {port} is reserved for {occupied_by[port]}.")
    ipv6 = ":" in host
    family = socket.AF_INET6 if ipv6 else socket.AF_INET
    try:
        # Match uvicorn's wildcard behavior, including the system IPv6-only setting.
        with socket.socket(family, socket.SOCK_STREAM) as listener:
            listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            listener.bind((host, port))
    except socket.gaierror as exc:
        raise ValueError(f"{config_path}: web_server_host {host} does not resolve ({exc}).") from None
    except OSError as exc:
        address = f"[{host}]:{port}" if ipv6 else f"{host}:{port}"
        if exc.errno == errno.EADDRNOTAVAIL:
            raise ValueError(f"{config_path}: web_server_host {host} is not an address on this host.") from None
        message = f"{config_path}: could not bind sample HTTPS at {address}: {exc}."
        if exc.errno == errno.EADDRINUSE:
            message += f" Check for a listener with 'sudo fuser -v {port}/tcp'."
        raise ValueError(message) from None


def _hub_backend_port() -> int:
    port = os.environ.get("_XR_AI_SAMPLE_HUB_WEB_PORT")
    if not port:
        raise ValueError("Start the sample HTTPS listener through the sample launcher to configure the loopback hub.")
    return int(port)


async def _serve(config_path: Path, ready_file: Path) -> None:
    prepared = prepared_development_certificates()
    if prepared is None:
        raise ValueError("The sample HTTPS listener requires prepared development certificates.")
    cert, key, root = prepared
    hub_port = _hub_backend_port()
    cloudxr = os.environ.get("_XR_AI_SAMPLE_CLOUDXR_GATEWAY") == "1"
    host, port = _public_address(config_path, cloudxr=cloudxr)
    tls = ssl.create_default_context(cafile=root)
    async with httpx.AsyncClient(verify=tls, trust_env=False, timeout=10) as client:
        app = _build_gateway(client, hub_port, cloudxr=cloudxr)
        endpoint = _Endpoint(
            "Sample HTTPS", "Sample HTTPS listening on", uvicorn.Config(
                app, host=host, port=port, ssl_certfile=cert, ssl_keyfile=key,
                ws_per_message_deflate=False, proxy_headers=False,
                access_log=False, log_level="warning", lifespan="off", timeout_graceful_shutdown=3,
            ),
        )
        stop = asyncio.Event()
        loop = asyncio.get_running_loop()
        for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
            loop.add_signal_handler(sig, stop.set)
        tasks = {asyncio.create_task(stop.wait()), asyncio.create_task(endpoint.start())}
        try:
            done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            if stop.is_set():
                return
            for task in done:
                await task
            public_host = "localhost" if host in {"0.0.0.0", "::"} else host
            address = httpx.URL(scheme="https", host=public_host, port=port)
            logger.info("Sample client: {}", address)
            ready_file.touch()
            tasks.add(asyncio.create_task(endpoint.wait()))
            await asyncio.wait(tasks - done, return_when=asyncio.FIRST_COMPLETED)
            for task in tasks:
                if task.done():
                    await task
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            await endpoint.stop()


def run() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="DeviceIOHub YAML for the sample")
    options = parser.add_mutually_exclusive_group(required=True)
    options.add_argument("--ready-file", type=Path)
    options.add_argument("--check-config", action="store_true")
    args = parser.parse_args()
    try:
        if args.check_config:
            cloudxr = os.environ.get("_XR_AI_SAMPLE_CLOUDXR_GATEWAY") == "1"
            host, port = _public_address(args.config, cloudxr=cloudxr)
            owns_cloudxr = os.environ.get("_XR_AI_SAMPLE_OWNS_CLOUDXR_RUNTIME") == "1"
            _check_bind(args.config, host, port, _hub_backend_port(), owns_cloudxr=owns_cloudxr)
            return
        setup_logging("sample-https")
        asyncio.run(_serve(args.config, args.ready_file))
    except (OSError, StartupError, ValueError, yaml.YAMLError) as exc:
        parser.exit(1, f"{exc}\n")
