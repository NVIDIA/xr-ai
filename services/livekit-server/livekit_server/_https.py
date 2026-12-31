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
from _xr_ai_dev_tls import monitor_development_leaf, read_public_root_ca
from fastapi import FastAPI, HTTPException, Query, Response
from fastapi.middleware.cors import CORSMiddleware
from loguru import logger

from ._docker import StartupError
from ._signaling import mount_rtc_proxy
from ._token import make_room_token
from .config import LiveKitServerConfig

_STARTUP_TIMEOUT_S = 10.0
_SHUTDOWN_TIMEOUT_S = 3
def _build_app(cfg: LiveKitServerConfig, upstream: httpx.AsyncClient) -> FastAPI:
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)

    @app.get("/cert")
    async def certificate() -> Response:
        if not cfg._development_ca:
            raise HTTPException(status_code=404, detail="No development root CA available")
        return Response(
            read_public_root_ca(cfg._development_ca),
            media_type="application/x-x509-ca-cert",
            headers={"Content-Disposition": 'attachment; filename="xr-ai-hub.crt"'},
        )

    @app.get("/token")
    async def get_token(response: Response, identity: str = Query(default="browser-user", min_length=1)) -> dict:
        token = make_room_token(cfg.api_key, cfg.api_secret, cfg.room_name, identity)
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


class LiveKitEndpoint:
    """Expose LiveKit signaling and participant tokens on one listener."""

    def __init__(self, cfg: LiveKitServerConfig) -> None:
        upstream = httpx.AsyncClient(timeout=5.0, trust_env=False)
        config = uvicorn.Config(
            _build_app(cfg, upstream),
            host=cfg.https_host if cfg.cert_file else "127.0.0.1",
            port=cfg.https_port,
            ssl_certfile=cfg.cert_file or None,
            ssl_keyfile=cfg.key_file or None,
            access_log=False,
            log_level="warning",
            lifespan="off",
            timeout_graceful_shutdown=_SHUTDOWN_TIMEOUT_S,
        )
        self._name = "LiveKit HTTPS" if cfg.cert_file else "LiveKit HTTP"
        host = f"[{config.host}]" if ":" in config.host else config.host
        self._address = f"{host}:{config.port}"
        self._upstream = upstream
        self._development_tls = bool(cfg._development_ca)
        self._extra_sans = cfg.extra_sans
        self._renewal: asyncio.Task | None = None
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
        if self._development_tls and self._server.config.ssl is not None:
            self._renewal = asyncio.create_task(monitor_development_leaf(self._server.config.ssl, self._extra_sans))
        logger.info("LiveKit signaling and token issuer ready on {}", self._address)

    async def wait(self) -> None:
        assert self._task is not None
        await asyncio.shield(self._task)
        raise StartupError(f"{self._name} endpoint at {self._address} exited unexpectedly")

    async def stop(self) -> None:
        if self._renewal is not None:
            self._renewal.cancel()
            await asyncio.gather(self._renewal, return_exceptions=True)
            self._renewal = None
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
            await self._upstream.aclose()
