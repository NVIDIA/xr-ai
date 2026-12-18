# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Serve LiveKit signaling and room tokens over the local HTTPS endpoint."""

from __future__ import annotations

import asyncio
import socket
from contextlib import nullcontext
from pathlib import Path

import httpx
import uvicorn
from fastapi import FastAPI, Query, Response
from fastapi.middleware.cors import CORSMiddleware
from loguru import logger
from xr_ai_livekit_http import issue_room_token, mount_rtc_proxy

from ._docker import StartupError
from .config import LiveKitServerConfig

_STARTUP_TIMEOUT_S = 10.0
_SHUTDOWN_TIMEOUT_S = 3


def _build_app(cfg: LiveKitServerConfig, upstream: httpx.AsyncClient) -> FastAPI:
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["GET"], allow_headers=["*"])

    @app.get("/token")
    async def get_token(response: Response, identity: str = Query(default="browser-user", min_length=1)) -> dict:
        token = issue_room_token(
            cfg.api_key, cfg.api_secret, cfg.room_name, identity, reserved_identity=cfg.hub_identity,
        )
        response.headers["Cache-Control"] = "no-store"
        return {"token": token, "room": cfg.room_name}

    address = f"127.0.0.1:{cfg.lk_port_ws}"
    mount_rtc_proxy(
        app, client=upstream, lk_internal_http=f"http://{address}", lk_internal_ws=f"ws://{address}",
        direct=True,
    )
    return app


class _ManagedServer(uvicorn.Server):
    def capture_signals(self):
        # The LiveKit service owns process signals and the container lifetime.
        return nullcontext()


class LiveKitHTTPS:
    """Own the TLS listener for the signaling and token paths."""

    def __init__(self, cfg: LiveKitServerConfig) -> None:
        self._address = f"{cfg.https_host}:{cfg.https_port}"
        self._upstream = httpx.AsyncClient(timeout=5.0, trust_env=False)
        self._server = _ManagedServer(uvicorn.Config(
            _build_app(cfg, self._upstream),
            host=cfg.https_host,
            port=cfg.https_port,
            ssl_certfile=cfg.cert_file,
            ssl_keyfile=cfg.key_file,
            access_log=False,
            log_level="warning",
            lifespan="off",
            timeout_graceful_shutdown=_SHUTDOWN_TIMEOUT_S,
        ))
        self._task: asyncio.Task | None = None
        self._socket: socket.socket | None = None

    def prepare(self) -> None:
        """Validate the TLS files and reserve the HTTPS port before Docker starts."""
        if self._socket is not None:
            return
        config = self._server.config
        for setting, path in (("cert_file", config.ssl_certfile), ("key_file", config.ssl_keyfile)):
            try:
                with Path(path).open("rb"):
                    pass
            except OSError as exc:
                raise StartupError(f"Cannot read LiveKit HTTPS {setting} {path}: {exc.strerror}") from exc
        try:
            config.load()
        except (OSError, ValueError) as exc:
            raise StartupError(
                f"Could not load LiveKit HTTPS cert_file {config.ssl_certfile} "
                f"and key_file {config.ssl_keyfile}: {exc}"
            ) from exc
        try:
            sock = config.bind_socket()
        except SystemExit as exc:
            raise StartupError(f"Could not bind the LiveKit HTTPS endpoint at {self._address}") from exc
        try:
            sock.listen(config.backlog)
        except OSError as exc:
            sock.close()
            raise StartupError(f"Could not listen for LiveKit HTTPS at {self._address}: {exc}") from exc
        self._socket = sock

    async def _serve(self) -> None:
        assert self._socket is not None
        try:
            await self._server.serve(sockets=[self._socket])
        except (OSError, ValueError) as exc:
            raise StartupError(f"Could not serve LiveKit HTTPS at {self._address}: {exc}") from exc

    async def start(self) -> None:
        self.prepare()
        self._task = asyncio.create_task(self._serve(), name="livekit-https")
        try:
            async with asyncio.timeout(_STARTUP_TIMEOUT_S):
                while not self._server.started:
                    if self._task.done():
                        await self.wait()
                    await asyncio.sleep(0.05)
        except TimeoutError as exc:
            raise StartupError(f"Timed out starting LiveKit HTTPS at {self._address}") from exc
        logger.info("LiveKit signaling and token issuer ready on {}", self._address)

    async def wait(self) -> None:
        assert self._task is not None
        await asyncio.shield(self._task)
        raise StartupError(f"LiveKit HTTPS endpoint at {self._address} exited unexpectedly")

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
            await self._upstream.aclose()
