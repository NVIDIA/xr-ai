# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Serve the web sample, its connection defaults, and the public development CA."""
from __future__ import annotations

import asyncio
import os
import pathlib

import uvicorn
from fastapi import FastAPI, HTTPException, WebSocket
from fastapi.responses import JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from loguru import logger
from xr_ai_dev_tls import (
    ensure_development_certificates,
    prepared_development_certificates,
    read_public_root_ca,
)

from .config import LiveKitConnectorConfig

# The generated leaf is renewed 30 days before expiry. A daily check leaves
# ample margin without putting certificate and interface probes on a hot path.
_DEVELOPMENT_CERTIFICATE_CHECK_INTERVAL_S = 24 * 60 * 60


_STARTUP_TIMEOUT_S = 10.0


async def _serve_safe(
    server: uvicorn.Server, port: int, label: str,
) -> BaseException | None:
    """Run ``server.serve()``, swallowing uvicorn's bind-failure SystemExit.

    uvicorn calls sys.exit(1) on bind failure; SystemExit is a BaseException
    that ``await task`` in stop() would re-raise into the caller, aborting
    graceful shutdown. Swallow it here and return the captured error so the
    caller can surface the real cause (and the task's exception is retrieved).

    CancelledError is intentionally NOT caught: start()'s timeout path cancels
    this task and awaits it.
    """
    try:
        await server.serve()
    except SystemExit as exc:
        logger.error(
            "{} failed to start on port {} — is it already in use? (exit code {})",
            label, port, exc.code,
        )
        return exc
    except Exception as exc:
        logger.error("{} crashed on port {}: {!r}", label, port, exc)
        return exc
    return None


async def _wait_until_bound(server: uvicorn.Server, task: asyncio.Task) -> None:
    """Poll until *server* binds or *task* dies trying.

    uvicorn sets ``started`` True only after a successful bind; on bind failure
    startup() sys.exit(1)s first, so the task finishes with ``started`` False.
    On timeout the task is cancelled and awaited so we don't orphan it.
    """
    loop = asyncio.get_running_loop()
    deadline = loop.time() + _STARTUP_TIMEOUT_S
    while not server.started and not task.done():
        if loop.time() >= deadline:
            break
        await asyncio.sleep(0.05)
    if not server.started and not task.done():
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            # Expected: we just cancelled `task` ourselves and await it only to
            # let the cancellation propagate and the server unwind cleanly.
            pass


def _build_app(cfg: LiveKitConnectorConfig, cert_bytes: bytes | None) -> FastAPI:
    app = FastAPI(title="DeviceIOHub Web Server", docs_url=None, redoc_url=None)
    app.state.development_root_ca = cert_bytes

    @app.get("/cert")
    async def get_cert() -> Response:
        """Serve only the public root CA as an installable profile."""
        root_ca = app.state.development_root_ca
        if root_ca is None:
            raise HTTPException(status_code=404, detail="No root CA available")
        return Response(
            content=root_ca,
            media_type="application/x-x509-ca-cert",
            headers={"Content-Disposition": 'attachment; filename="xr-ai-hub.crt"'},
        )

    @app.get("/connection-config.json")
    async def connection_config() -> JSONResponse:
        defaults: dict[str, str | int | bool | None] = {
            "liveKitURL": cfg.web_client_livekit_url,
            "tokenURL": cfg.web_client_token_url,
            "cloudXRPort": cfg.web_client_cloudxr_port,
        }
        defaults = {name: value for name, value in defaults.items() if value is not None}
        if app.state.development_root_ca is not None:
            defaults["developmentCA"] = True
        if os.environ.get("_XR_AI_SAMPLE_CLOUDXR_GATEWAY") == "1":
            defaults["cloudXRSameOrigin"] = True
        return JSONResponse(
            defaults,
            headers={"Cache-Control": "no-store"},
        )

    # StaticFiles asserts scope["type"] == "http" and crashes on WebSocket upgrades.
    # Accept the handshake so the browser receives the close code and reason.
    @app.websocket("/{path:path}")
    async def _close_ws(ws: WebSocket, path: str = "") -> None:
        await ws.accept()
        await ws.close(
            code=1008, reason="Connect to the configured LiveKit URL.",
        )

    if cfg.web_client_dir:
        app.mount("/", StaticFiles(directory=cfg.web_client_dir, html=True, follow_symlink=True), name="static")

    return app


class WebServer:
    def __init__(self, cfg: LiveKitConnectorConfig) -> None:
        self._cfg = cfg
        self._server: uvicorn.Server | None = None
        self._task: asyncio.Task | None = None
        self._certificate_task: asyncio.Task | None = None
        self._app: FastAPI | None = None
        self._served_development_leaf: bytes | None = None
        # Startup failure captured by _serve_safe so start() can surface the
        # real cause (and so the serve task's exception is always retrieved).
        self._serve_error: BaseException | None = None

    async def start(self) -> None:
        ssl_kwargs: dict = {}
        cert_bytes: bytes | None = None
        root_ca: str | None = None
        scheme = "http"
        if self._cfg.web_server_tls:
            cert = self._cfg.cert_file or None
            key  = self._cfg.key_file  or None
            if not cert or not key:
                prepared = prepared_development_certificates()
                if prepared is None:
                    # Off-loop: cert generation does RSA keygen and network probes.
                    prepared = await asyncio.to_thread(
                        ensure_development_certificates, self._cfg.web_server_extra_sans
                    )
                cert, key, root_ca = prepared
                self._served_development_leaf = pathlib.Path(cert).read_bytes()
                logger.info("TLS: using development server leaf {}", cert)
            else:
                logger.info(
                    "TLS: using externally supplied server certificate {}; /cert is disabled "
                    "because DeviceIOHub does not own its root CA",
                    cert,
                )
            ssl_kwargs = {"ssl_certfile": cert, "ssl_keyfile": key}
            scheme = "https"
            # Serve from memory; the renewal task refreshes this state if the
            # development root ever has to be replaced.
            if root_ca is not None:
                try:
                    cert_bytes = read_public_root_ca(root_ca)
                except ValueError as exc:
                    logger.warning(
                        "TLS: cannot expose root CA at {} through /cert: {}", root_ca, exc
                    )

        if self._cfg.web_client_dir:
            missing_urls = [
                name for name in ("web_client_livekit_url", "web_client_token_url")
                if getattr(self._cfg, name) is None
            ]
            if missing_urls:
                logger.warning(
                    "Browser connection fields require manual entry unless configured: {}",
                    ", ".join(missing_urls),
                )
        app = _build_app(self._cfg, cert_bytes)
        self._app = app

        uv_cfg = uvicorn.Config(
            app=app,
            host=self._cfg.web_server_host,
            port=self._cfg.web_server_port,
            log_level="warning",
            **ssl_kwargs,
        )
        port = self._cfg.web_server_port
        self._serve_error = None
        self._server = uvicorn.Server(uv_cfg)
        self._task = asyncio.create_task(self._serve_safe(port))

        # A port conflict must fail fast: a "started" log on a dead web server
        # leaves every browser client unable to reach the page. Wait for bind
        # and report failure before signaling readiness.
        await _wait_until_bound(self._server, self._task)
        if not self._server.started:
            self._task = None
            self._server = None
            raise RuntimeError(
                f"Web server failed to start on {self._cfg.web_server_host}:{port} "
                "— port already in use, or startup timed out."
            ) from self._serve_error
        listener = "Hub loopback backend" if os.environ.get("_XR_AI_SAMPLE_HUB_WEB_PORT") else "Web server"
        logger.info(
            "{} → {}://{}:{}  client={!r}",
            listener, scheme, self._cfg.web_server_host, port,
            self._cfg.web_client_dir or "<no static dir>",
        )
        if root_ca is not None:
            self._certificate_task = asyncio.create_task(
                self._monitor_development_certificates(),
                name="web-server-certificate-renewal",
            )

    async def _serve_safe(self, port: int) -> None:
        self._serve_error = await _serve_safe(self._server, port, "Web server")

    async def _monitor_development_certificates(self) -> None:
        while True:
            await asyncio.sleep(_DEVELOPMENT_CERTIFICATE_CHECK_INTERVAL_S)
            try:
                await self._refresh_development_certificates()
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning(
                    "TLS: failed to check or reload development certificates: {!r}", exc
                )

    async def _refresh_development_certificates(self) -> None:
        cert, key, root_ca = await asyncio.to_thread(
            ensure_development_certificates, self._cfg.web_server_extra_sans
        )
        leaf_bytes = pathlib.Path(cert).read_bytes()
        root_bytes = read_public_root_ca(root_ca)
        if leaf_bytes != self._served_development_leaf:
            ssl_context = self._server.config.ssl if self._server is not None else None
            if ssl_context is None:
                raise RuntimeError("web server TLS context is unavailable")
            ssl_context.load_cert_chain(cert, key)
            self._served_development_leaf = leaf_bytes
            logger.info("TLS: reloaded renewed development server leaf {}", cert)
        if self._app is not None:
            self._app.state.development_root_ca = root_bytes

    async def stop(self) -> None:
        if self._certificate_task:
            self._certificate_task.cancel()
            try:
                await self._certificate_task
            except asyncio.CancelledError:
                pass
            self._certificate_task = None
        if self._server:
            self._server.should_exit = True
        if self._task:
            await self._task
            self._task = None
        self._server = None
        self._app = None
        self._served_development_leaf = None
