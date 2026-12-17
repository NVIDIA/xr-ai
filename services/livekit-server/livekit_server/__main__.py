# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run the local LiveKit server independently of DeviceIOHub."""
from __future__ import annotations

import argparse
import asyncio
import os
import signal
from pathlib import Path

from xr_ai_logging import setup_logging

from ._docker import LiveKitDocker, StartupError
from .config import LIVEKIT_CREDENTIAL_ENV, load_server_config

_STOP_SIGNALS = (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)


async def main(config: Path | None, *, dev: bool = False, ready_file: Path | None = None) -> None:
    if dev and any(name in os.environ for name in LIVEKIT_CREDENTIAL_ENV):
        raise StartupError("For --dev, unset LIVEKIT_API_KEY and LIVEKIT_API_SECRET to use the built-in pair.")
    docker = LiveKitDocker(None if dev else load_server_config(config))
    loop = asyncio.get_running_loop()
    stopping = asyncio.Event()
    for sig in _STOP_SIGNALS:
        loop.add_signal_handler(sig, stopping.set)
    stop_task = asyncio.create_task(stopping.wait())
    start_task = asyncio.create_task(docker.start())
    wait_task = None
    try:
        done, _ = await asyncio.wait((start_task, stop_task), return_when=asyncio.FIRST_COMPLETED)
        if stop_task in done:
            return
        await start_task
        if ready_file is not None:
            ready_file.touch()
        wait_task = asyncio.create_task(docker.wait())
        done, _ = await asyncio.wait((wait_task, stop_task), return_when=asyncio.FIRST_COMPLETED)
        if wait_task in done and not stopping.is_set():
            status = await wait_task
            raise StartupError(f"LiveKit container exited unexpectedly (status {status})")
    finally:
        tasks = [task for task in (start_task, wait_task, stop_task) if task is not None]
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        try:
            await docker.stop()
        finally:
            for sig in _STOP_SIGNALS:
                loop.remove_signal_handler(sig)


def run() -> None:
    parser = argparse.ArgumentParser(description="Start a local LiveKit server in Docker.")
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--config", type=Path, help="YAML file with server ports and LiveKit credentials")
    options.add_argument("--dev", action="store_true", help="start LiveKit in loopback development mode")
    parser.add_argument("--ready-file", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    setup_logging("livekit")
    try:
        asyncio.run(main(args.config, dev=args.dev, ready_file=args.ready_file))
    except (OSError, StartupError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    run()
