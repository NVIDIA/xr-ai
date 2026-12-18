# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Serve LiveKit signaling and room tokens."""

from __future__ import annotations

import asyncio
import socket
from contextlib import nullcontext
from pathlib import Path

import httpx
import uvicorn
from fastapi import FastAPI, HTTPException, Query, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from loguru import logger
from xr_ai_livekit_http import issue_room_token, make_room_token, mount_rtc_proxy

from ._docker import StartupError
from .config import LiveKitServerConfig

_STARTUP_TIMEOUT_S = 10.0
_SHUTDOWN_TIMEOUT_S = 3
_CERTIFICATE_ACCEPTED_PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Certificate Accepted</title>
<style>
  body {
    display: grid;
    place-items: center;
    min-height: 100vh;
    margin: 0;
    background: #f5f5f5;
    color: #222;
    font-family: system-ui, sans-serif;
    text-align: center;
  }
  main { padding: 1rem; }
  h1 { font-size: 1.5rem; font-weight: 600; }
  p { color: #555; }
</style>
</head>
<body>
<main>
<h1>Certificate Accepted</h1>
<p>You can close this tab and return to the web client.</p>
</main>
</body>
</html>
"""


def _build_local_issuer(cfg: LiveKitServerConfig) -> FastAPI:
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)

    @app.post("/token", status_code=201)
    async def get_hub_token(request: Request, response: Response, join: dict[str, str]) -> dict:
        rejection = None
        if request.client is None or request.client.host != "127.0.0.1" or "origin" in request.headers:
            rejection = "The hub token issuer accepts local services only"
        elif request.headers.get("x-xr-ai-hub-request") != "1":
            rejection = "The hub token issuer requires X-XR-AI-Hub-Request: 1"
        elif join.get("participant_identity") != cfg.hub_identity or join.get("room_name") != cfg.room_name:
            rejection = "The requested hub identity or room does not match this issuer"
        if rejection is not None:
            logger.warning("Rejected a hub token request: {}", rejection)
            raise HTTPException(status_code=403, detail=rejection)
        response.headers["Cache-Control"] = "no-store"
        token = make_room_token(cfg.api_key, cfg.api_secret, cfg.room_name, cfg.hub_identity)
        return {
            "participant_token": token, "room_name": cfg.room_name,
            "server_url": f"ws://127.0.0.1:{cfg.lk_port_ws}",
        }

    return app


def _build_app(cfg: LiveKitServerConfig, upstream: httpx.AsyncClient) -> FastAPI:
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)

    @app.get("/", response_class=HTMLResponse)
    async def certificate_accepted() -> str:
        return _CERTIFICATE_ACCEPTED_PAGE

    @app.get("/token")
    async def get_token(response: Response, identity: str = Query(default="browser-user", min_length=1)) -> dict:
        token = issue_room_token(
            cfg.api_key, cfg.api_secret, cfg.room_name, identity, reserved_identity=cfg.hub_identity,
        )
        response.headers["Cache-Control"] = "no-store"
        return {"token": token, "room": cfg.room_name}

    app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["GET"], allow_headers=["*"])
    address = f"127.0.0.1:{cfg.lk_port_ws}"
    mount_rtc_proxy(
        app, client=upstream, lk_internal_http=f"http://{address}", lk_internal_ws=f"ws://{address}",
    )
    return app


class _ManagedServer(uvicorn.Server):
    def capture_signals(self):
        # The LiveKit service owns process signals and the container lifetime.
        return nullcontext()


class _Endpoint:
    def __init__(
        self,
        name: str,
        ready_message: str,
        config: uvicorn.Config,
        upstream: httpx.AsyncClient | None = None,
    ) -> None:
        self._name = name
        self._ready_message = ready_message
        host = f"[{config.host}]" if ":" in config.host else config.host
        self._address = f"{host}:{config.port}"
        self._upstream = upstream
        self._server = _ManagedServer(config)
        self._task: asyncio.Task | None = None
        self._socket: socket.socket | None = None

    def prepare(self) -> None:
        """Validate configuration and reserve the port before Docker starts."""
        if self._socket is not None:
            return
        config = self._server.config
        for setting, path in (("cert_file", config.ssl_certfile), ("key_file", config.ssl_keyfile)):
            if not path:
                continue
            try:
                with Path(path).open("rb"):
                    pass
            except OSError as exc:
                raise StartupError(f"Cannot read LiveKit HTTPS {setting} {path}: {exc.strerror}") from exc
        try:
            config.load()
        except (OSError, ValueError) as exc:
            if not config.ssl_certfile:
                raise StartupError(f"Could not load {self._name} at {self._address}: {exc}") from exc
            raise StartupError(
                f"Could not load LiveKit HTTPS cert_file {config.ssl_certfile} "
                f"and key_file {config.ssl_keyfile}: {exc}"
            ) from exc
        try:
            sock = config.bind_socket()
        except SystemExit as exc:
            raise StartupError(
                f"Could not bind the {self._name} endpoint at {self._address}. "
                f"Check for a listener with 'sudo fuser -v {config.port}/tcp'."
            ) from exc
        try:
            sock.listen(config.backlog)
        except OSError as exc:
            sock.close()
            raise StartupError(f"Could not listen for {self._name} at {self._address}: {exc}") from exc
        self._socket = sock

    async def _serve(self) -> None:
        assert self._socket is not None
        try:
            await self._server.serve(sockets=[self._socket])
        except (OSError, ValueError) as exc:
            raise StartupError(f"Could not serve {self._name} at {self._address}: {exc}") from exc

    async def start(self) -> None:
        self.prepare()
        self._task = asyncio.create_task(self._serve(), name=self._name)
        try:
            async with asyncio.timeout(_STARTUP_TIMEOUT_S):
                while not self._server.started:
                    if self._task.done():
                        await self.wait()
                    await asyncio.sleep(0.05)
        except TimeoutError as exc:
            raise StartupError(f"Timed out starting {self._name} at {self._address}") from exc
        logger.info("{} {}", self._ready_message, self._address)

    async def wait(self) -> None:
        assert self._task is not None
        await asyncio.shield(self._task)
        raise StartupError(f"{self._name} endpoint at {self._address} exited unexpectedly")

    async def stop(self) -> None:
        try:
            if self._task is not None:
                if self._server.started:
                    self._server.should_exit = True
                else:
                    self._task.cancel()
                await asyncio.gather(self._task, return_exceptions=True)
                self._task = None
        finally:
            if self._socket is not None:
                self._socket.close()
                self._socket = None
            if self._upstream is not None:
                await self._upstream.aclose()


class LiveKitHTTPS(_Endpoint):
    """Expose signaling and client tokens over HTTPS."""

    def __init__(self, cfg: LiveKitServerConfig) -> None:
        upstream = httpx.AsyncClient(timeout=5.0, trust_env=False)
        config = uvicorn.Config(
            _build_app(cfg, upstream),
            host=cfg.https_host,
            port=cfg.https_port,
            ssl_certfile=cfg.cert_file,
            ssl_keyfile=cfg.key_file,
            access_log=False,
            log_level="warning",
            lifespan="off",
            timeout_graceful_shutdown=_SHUTDOWN_TIMEOUT_S,
        )
        super().__init__("LiveKit HTTPS", "LiveKit signaling and token issuer ready on", config, upstream)


class LocalTokenIssuer(_Endpoint):
    """Issue the hub token over a loopback-only POST endpoint."""

    def __init__(self, cfg: LiveKitServerConfig) -> None:
        config = uvicorn.Config(
            _build_local_issuer(cfg),
            host="127.0.0.1",
            port=cfg.token_issuer_port,
            proxy_headers=False,
            access_log=False,
            log_level="warning",
            lifespan="off",
            timeout_graceful_shutdown=_SHUTDOWN_TIMEOUT_S,
        )
        super().__init__("LiveKit local token issuer", "LiveKit local token issuer ready on", config)
