# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Launch the XR render demo's typed scene process."""

import argparse
import asyncio
import contextlib
import os
import signal
import sys
from pathlib import Path

from loguru import logger
from xr_ai_logging import setup_logging
from xr_ai_tools.rpc import RPCServer

from .engine import (
    SceneDispatcher,
    _build_config,
    _find_bundled_libzmq,
    _load_raw,
)
from .service import SceneService

_DEFAULT_CONFIG = Path(__file__).resolve().parent.parent / "scene_service.yaml"


async def _serve(config_path: Path, ready_file: Path | None) -> None:
    config = _build_config(config_path, _load_raw(config_path))
    os.environ["RENDER_SCENE_SOCKET"] = config.scene_socket
    bundled = _find_bundled_libzmq()
    if bundled is not None:
        os.environ["RENDER_ZMQ_LIB"] = str(bundled)
        logger.info("xr-render-scene: LOVR will load libzmq from {}", bundled)
    else:
        logger.warning("xr-render-scene: no bundled libzmq found; LOVR will use the system copy")

    async with contextlib.AsyncExitStack() as stack:
        dispatcher = SceneDispatcher(config, stack)
        service = SceneService(dispatcher)
        server = RPCServer(config.endpoint, service.dispatch)
        logger.info(
            "xr-render-scene rpc={} scene_socket={}",
            config.endpoint,
            config.scene_socket,
        )
        try:
            await server.serve(ready=ready_file.touch if ready_file else None)
        finally:
            await service.close()
            dispatcher.close()
            logger.info(
                "xr-render-scene stopped render_drops={}",
                dispatcher.health_snapshot()["render_drops"],
            )


async def _run(config_path: Path, ready_file: Path | None) -> None:
    loop = asyncio.get_running_loop()
    main_task = asyncio.current_task()
    stopping = False
    installed_signals = []

    def stop() -> None:
        nonlocal stopping
        if not stopping:
            stopping = True
            main_task.cancel()

    try:
        for sig in (signal.SIGINT, signal.SIGTERM):
            loop.add_signal_handler(sig, stop)
            installed_signals.append(sig)
        await _serve(config_path, ready_file)
    except asyncio.CancelledError:
        if not stopping:
            raise
    finally:
        for sig in installed_signals:
            loop.remove_signal_handler(sig)


def run() -> None:
    parser = argparse.ArgumentParser(description="Run the XR Render scene RPC service", allow_abbrev=False)
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--ready-file", type=Path, default=None)
    args = parser.parse_args()

    setup_logging("xr-render-scene")
    config_path = args.config or _DEFAULT_CONFIG
    if not config_path.exists():
        sys.exit(f"xr-render-scene: config file not found: {config_path}")
    asyncio.run(_run(config_path, args.ready_file))


if __name__ == "__main__":
    run()
