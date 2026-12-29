# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Start the local Clef SystemOne inference service."""

from __future__ import annotations

import argparse
import asyncio
import logging
import os
import signal
import socket
from contextlib import suppress
from pathlib import Path

import uvicorn
from xr_ai_logging import setup_logging

from ._config import ServerConfig, load_config
from ._service import create_app


def run() -> None:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--config", type=Path, help="YAML settings to override the packaged defaults.")
    parser.add_argument("--ready-file", type=Path)
    args = parser.parse_args()
    try:
        config = load_config(args.config)
    except ValueError as exc:
        parser.error(str(exc))
    setup_logging("clef-server")
    logging.getLogger("uvicorn.access").setLevel(logging.WARNING)
    # Uvicorn replays captured signals after shutdown. Keep TERM in Python so
    # cancellation unwinds the listener and readiness-file cleanup.
    previous = signal.signal(signal.SIGTERM, signal.default_int_handler)
    try:
        asyncio.run(_serve(config, args.ready_file))
    except KeyboardInterrupt:
        pass
    except OSError as exc:
        raise SystemExit(f"[clef_server] {exc}") from None
    finally:
        signal.signal(signal.SIGTERM, previous)


async def _serve(config: ServerConfig, ready_file: Path | None) -> None:
    family = socket.AF_INET6 if ":" in config.host else socket.AF_INET
    with socket.create_server((config.host, config.port), family=family) as listener:
        listener.setblocking(False)
        server = uvicorn.Server(uvicorn.Config(create_app(config), log_config=None))

        marker = None
        task = asyncio.create_task(server.serve(sockets=[listener]))
        try:
            while not server.started:
                if task.done():
                    await task
                    if server.should_exit and not server.lifespan.should_exit:
                        return
                    raise RuntimeError("HTTP server stopped before becoming ready")
                await asyncio.sleep(0.05)
            if ready_file is not None and not server.should_exit:
                ready_file.parent.mkdir(parents=True, exist_ok=True)
                marker = ready_file.open("x")
            await asyncio.shield(task)
        finally:
            try:
                if marker is not None:
                    with marker, suppress(FileNotFoundError):
                        if os.path.samestat(os.fstat(marker.fileno()), ready_file.lstat()):
                            ready_file.unlink()
            finally:
                if not task.done():
                    server.should_exit = True
                    await task


if __name__ == "__main__":
    run()
