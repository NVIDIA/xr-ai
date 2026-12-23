# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Command-line entry point for transport-independent media capture."""
from __future__ import annotations

import argparse
import asyncio
import signal
from pathlib import Path

from loguru import logger
from xr_ai_logging import setup_logging

from ._service import CaptureService
from .config import DEFAULT_CONFIG_NAME, load_capture_config


async def main(*, config_path: Path, ready_file: Path | None = None) -> None:
    setup_logging("capture")
    service = None
    loop = asyncio.get_running_loop()
    main_task = asyncio.current_task()
    installed_signals = []
    stopping = False

    def stop() -> None:
        nonlocal stopping
        if not stopping:
            stopping = True
            main_task.cancel()

    try:
        for sig in (signal.SIGINT, signal.SIGTERM):
            loop.add_signal_handler(sig, stop)
            installed_signals.append(sig)
        config = load_capture_config(config_path)
        service = CaptureService(config)
        await service.start()
        if ready_file is not None:
            ready_file.touch()

        await service.run()
    except asyncio.CancelledError:
        if not stopping:
            raise
    except Exception:
        # The launcher forwards raw stderr to the terminal, not capture.log.
        # Preserve the fatal traceback before the shutdown messages obscure it.
        logger.exception("media capture failed")
        raise
    finally:
        stopping = True
        try:
            if service is not None:
                logger.info("media capture shutting down")
                await service.stop()
        finally:
            for sig in installed_signals:
                loop.remove_signal_handler(sig)


def run() -> None:
    parser = argparse.ArgumentParser(description="Capture normalized XR-AI hub media", allow_abbrev=False)
    default = Path(__file__).resolve().parents[1] / DEFAULT_CONFIG_NAME
    if not default.is_file():  # Editable install.
        default = default.parent.parent / DEFAULT_CONFIG_NAME
    parser.add_argument("--config", type=Path, default=default)
    parser.add_argument("--ready-file", type=Path, default=None)
    args = parser.parse_args()
    asyncio.run(main(config_path=args.config, ready_file=args.ready_file))


if __name__ == "__main__":
    run()
