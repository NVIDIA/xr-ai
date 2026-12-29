# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Serve browser assets and connection settings in a foreground process."""

from __future__ import annotations

import argparse
import asyncio
from html import escape
from pathlib import Path

import uvicorn
from _xr_ai_dev_tls import ensure_development_certificates, monitor_development_leaf, read_public_root_ca
from fastapi import FastAPI, HTTPException, WebSocket
from fastapi.responses import HTMLResponse, Response
from fastapi.staticfiles import StaticFiles
from xr_ai_logging import setup_logging

from .config import _Config, _load_config


def _app(config: _Config, root_ca: str | None) -> FastAPI:
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)

    @app.get("/cert")
    async def certificate() -> Response:
        if root_ca is None:
            raise HTTPException(status_code=404, detail="No development root CA available")
        return Response(
            read_public_root_ca(root_ca), media_type="application/x-x509-ca-cert",
            headers={"Content-Disposition": 'attachment; filename="xr-ai-hub.crt"'},
        )

    if config.assets is not None:
        index = (config.assets / "index.html").read_text(encoding="utf-8")
        marker = "</head>"
        if marker not in index:
            raise ValueError("Browser index must contain a closing head tag")
        defaults = (
            f'<meta name="xr-ai-livekit-url" content="{escape(config.signaling_url, quote=True)}">\n'
            f'<meta name="xr-ai-token-url" content="{escape(config.token_url, quote=True)}">\n'
        )
        index = index.replace(marker, defaults + marker, 1)

        @app.get("/", response_class=HTMLResponse)
        @app.get("/index.html", response_class=HTMLResponse)
        async def browser() -> HTMLResponse:
            return HTMLResponse(index, headers={"Cache-Control": "no-store"})

        @app.websocket("/{path:path}")
        async def close_websocket(websocket: WebSocket):
            await websocket.close(code=1008)

        app.mount("/", StaticFiles(directory=config.assets, follow_symlink=True))
    return app


class _Server(uvicorn.Server):
    def __init__(self, config: uvicorn.Config, ready_file: Path | None, *, development_tls: bool):
        super().__init__(config)
        self._ready_file = ready_file
        self._development_tls = development_tls
        self._renewal: asyncio.Task | None = None

    async def startup(self, sockets=None):
        await super().startup(sockets)
        if self.started:
            if self._development_tls and self.config.ssl is not None:
                self._renewal = asyncio.create_task(monitor_development_leaf(self.config.ssl))
            if self._ready_file is not None:
                self._ready_file.touch()

    async def shutdown(self, sockets=None):
        if self._renewal is not None:
            self._renewal.cancel()
            await asyncio.gather(self._renewal, return_exceptions=True)
        await super().shutdown(sockets)


def run() -> None:
    parser = argparse.ArgumentParser(
        description="Serve static XR AI browser assets and connection defaults.", allow_abbrev=False,
    )
    parser.add_argument("--config", type=Path, help="YAML file with frontend settings")
    parser.add_argument("--ready-file", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    try:
        config = _load_config(args.config)
        cert, key, root_ca = config.cert_file, config.key_file, None
        if config.development_tls:
            cert, key, root_ca = ensure_development_certificates()
        setup_logging("web-frontend")
        _Server(
            uvicorn.Config(_app(config, root_ca), host=config.host, port=config.port,
                           ssl_certfile=cert, ssl_keyfile=key, timeout_graceful_shutdown=3),
            args.ready_file,
            development_tls=config.development_tls,
        ).run()
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    run()
