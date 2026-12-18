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
from ._https import LiveKitHTTPS
from .config import LIVEKIT_CREDENTIAL_ENV, load_server_config, with_sample_https

_STOP_SIGNALS = (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)


async def _watch_container(docker: LiveKitDocker) -> None:
    status = await docker.wait()
    raise StartupError(f"LiveKit container exited unexpectedly (status {status})")


async def main(config: Path | None, *, dev: bool = False, ready_file: Path | None = None) -> None:
    if dev and any(name in os.environ for name in LIVEKIT_CREDENTIAL_ENV):
        raise StartupError("For --dev, unset LIVEKIT_API_KEY and LIVEKIT_API_SECRET to use the built-in pair.")
    cfg = None if dev else with_sample_https(load_server_config(config))
    docker = LiveKitDocker(cfg)
    https = LiveKitHTTPS(cfg) if cfg is not None and cfg.cert_file else None
    loop = asyncio.get_running_loop()
    stopping = asyncio.Event()
    for sig in _STOP_SIGNALS:
        loop.add_signal_handler(sig, stopping.set)
    stop_task = asyncio.create_task(stopping.wait())
    tasks = {stop_task}
    try:
        if https is not None:
            https.prepare()
        start_task = asyncio.create_task(docker.start())
        tasks.add(start_task)
        await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        if stopping.is_set():
            return
        await start_task

        container_exit = asyncio.create_task(_watch_container(docker))
        watching = {stop_task, container_exit}
        tasks.add(container_exit)
        if https is not None:
            https_start = asyncio.create_task(https.start())
            tasks.add(https_start)
            done, _ = await asyncio.wait(watching | {https_start}, return_when=asyncio.FIRST_COMPLETED)
            if stopping.is_set():
                return
            if container_exit in done:
                await container_exit
            await https_start
            https_exit = asyncio.create_task(https.wait())
            watching.add(https_exit)
            tasks.add(https_exit)

        if ready_file is not None:
            ready_file.touch()
        done, _ = await asyncio.wait(watching, return_when=asyncio.FIRST_COMPLETED)
        if not stopping.is_set():
            for task in done - {stop_task}:
                await task
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        try:
            if https is None:
                await docker.stop()
            else:
                results = await asyncio.gather(https.stop(), docker.stop(), return_exceptions=True)
                for result in results:
                    if isinstance(result, BaseException):
                        raise result
        finally:
            for sig in _STOP_SIGNALS:
                loop.remove_signal_handler(sig)


def run() -> None:
    parser = argparse.ArgumentParser(description="Start the local LiveKit server and its configured HTTPS endpoint.")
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
