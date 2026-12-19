# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""HTTP and WebSocket routes for the public frontend."""

from __future__ import annotations

import ssl
from contextlib import asynccontextmanager
from urllib.parse import urlsplit

import httpx
from fastapi import FastAPI, HTTPException, Request, WebSocket
from fastapi.responses import JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from loguru import logger
from starlette.requests import ClientDisconnect
from xr_ai_web_proxy import relay_websocket

from .config import FrontendConfig, Route

_MAX_REQUEST_BODY = 64 * 1024
_REQUEST_HEADERS = {
    "accept", "authorization", "content-type", "range", "if-range", "if-none-match", "if-modified-since",
}
_RESPONSE_HEADERS = {
    "accept-ranges", "cache-control", "content-disposition", "content-range",
    "content-type", "etag", "last-modified", "location", "www-authenticate",
}


async def _request_body(request: Request) -> bytes:
    if request.method in {"GET", "HEAD"}:
        return b""
    try:
        length = int(request.headers.get("content-length", "0"))
    except ValueError:
        raise HTTPException(400, "Invalid Content-Length.") from None
    if length < 0:
        raise HTTPException(400, "Invalid Content-Length.")
    if length > _MAX_REQUEST_BODY:
        raise HTTPException(413, "Request body is too large.")
    body = bytearray()
    try:
        async for chunk in request.stream():
            if len(body) + len(chunk) > _MAX_REQUEST_BODY:
                raise HTTPException(413, "Request body is too large.")
            body.extend(chunk)
    except ClientDisconnect:
        raise HTTPException(400, "Client disconnected during the request body.") from None
    return bytes(body)


def _http_handler(route: Route):
    address = httpx.URL(route.upstream)

    async def forward(request: Request) -> Response:
        query = request.scope["query_string"]
        if not query.isascii():
            return Response("Invalid request target.", status_code=400)
        try:
            url = address.copy_with(query=query or None)
        except (httpx.InvalidURL, ValueError):
            return Response("Invalid request target.", status_code=400)
        headers = {name: value for name, value in request.headers.items() if name in _REQUEST_HEADERS}
        body = await _request_body(request)
        try:
            # Explicit requests keep the shared client's cookie jar out of the relay.
            upstream_request = httpx.Request(request.method, url, headers=headers, content=body)
        except UnicodeEncodeError:
            return Response("Invalid upstream request headers.", status_code=400)
        try:
            upstream = await request.app.state.upstream.send(upstream_request)
        except httpx.RequestError as exc:
            logger.warning("Frontend upstream {} failed: {}", address, type(exc).__name__)
            return Response("The upstream service is unavailable.", status_code=502)
        response_headers = {name: value for name, value in upstream.headers.items() if name in _RESPONSE_HEADERS}
        if request.method == "HEAD" and "content-length" in upstream.headers:
            response_headers["content-length"] = upstream.headers["content-length"]
        return Response(upstream.content, status_code=upstream.status_code, headers=response_headers)

    return forward


def _websocket_handler(route: Route, tls: ssl.SSLContext):
    upstream_tls = tls if urlsplit(route.upstream).scheme == "wss" else None

    async def forward(client: WebSocket) -> None:
        if route.same_origin:
            origin = ("https://" if client.url.scheme == "wss" else "http://") + client.headers.get("host", "")
            if client.headers.get("origin") != origin:
                await client.close(code=1008)
                return
        try:
            query = client.scope["query_string"].decode("ascii")
        except UnicodeDecodeError:
            await client.close(code=1008)
            return
        target = f"{route.upstream}?{query}" if query else route.upstream
        keepalive = 20 if route.keepalive else None
        await relay_websocket(
            client, target, tls=upstream_tls, ping_interval=keepalive, ping_timeout=keepalive,
        )

    return forward


def build_app(config: FrontendConfig, *, tls: ssl.SSLContext, public_ca: bytes | None) -> FastAPI:
    """Build the frontend with one upstream session for its HTTP routes."""
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        async with httpx.AsyncClient(verify=tls, trust_env=False, timeout=10) as upstream:
            app.state.upstream = upstream
            yield

    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None, lifespan=lifespan)

    @app.get("/cert")
    async def certificate() -> Response:
        if public_ca is None:
            raise HTTPException(status_code=404, detail="No root CA available")
        return Response(
            public_ca,
            media_type="application/x-x509-ca-cert",
            headers={"Content-Disposition": 'attachment; filename="xr-ai-hub.crt"'},
        )

    @app.get("/connection-config.json")
    async def browser_defaults() -> JSONResponse:
        defaults = dict(config.client_defaults)
        if config.development_tls:
            defaults["developmentCA"] = True
        return JSONResponse(defaults, headers={"Cache-Control": "no-store"})

    for route in config.routes:
        if route.websocket:
            app.add_api_websocket_route(route.path, _websocket_handler(route, tls))
        else:
            app.add_api_route(route.path, _http_handler(route), methods=route.http_methods)

    @app.websocket("/{path:path}")
    async def unknown_websocket(websocket: WebSocket) -> None:
        await websocket.close(code=1008)

    if config.web_client_dir is not None:
        app.mount("/", StaticFiles(directory=config.web_client_dir, html=True, follow_symlink=True), name="static")
    return app
