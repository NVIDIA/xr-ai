# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run the local LiveKit server independently of DeviceIOHub."""
from __future__ import annotations

import argparse
import asyncio
import signal
from pathlib import Path

from loguru import logger
from xr_ai_logging import setup_logging

from ._docker import LiveKitDocker, StartupError
from ._https import LiveKitHTTPS, LocalTokenIssuer
from .config import load_server_config, with_sample_config

_STOP_SIGNALS = (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)


async def _watch_container(docker: LiveKitDocker) -> None:
    status = await docker.wait()
    raise StartupError(f"LiveKit container exited unexpectedly (status {status})")


async def main(config: Path | None, *, dev: bool = False, ready_file: Path | None = None) -> None:
    cfg = None if dev else with_sample_config(load_server_config(config))
    docker = LiveKitDocker(cfg)
    endpoints = [LocalTokenIssuer(cfg)] if cfg is not None else []
    if cfg is not None:
        if cfg.cert_file:
            endpoints.append(LiveKitHTTPS(cfg))
        else:
            logger.warning(
                "LiveKit has no public HTTPS listener. Configure cert_file and key_file to serve "
                "client tokens and WSS, or supply a pre-issued JWT or external token issuer."
            )
    loop = asyncio.get_running_loop()
    stopping = asyncio.Event()
    for sig in _STOP_SIGNALS:
        loop.add_signal_handler(sig, stopping.set)
    stop_task = asyncio.create_task(stopping.wait())
    tasks = {stop_task}
    try:
        for endpoint in endpoints:
            endpoint.prepare()
        start_task = asyncio.create_task(docker.start())
        tasks.add(start_task)
        await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        if stopping.is_set():
            return
        await start_task

        container_exit = asyncio.create_task(_watch_container(docker))
        watching = {stop_task, container_exit}
        tasks.add(container_exit)
        for endpoint in endpoints:
            endpoint_start = asyncio.create_task(endpoint.start())
            tasks.add(endpoint_start)
            done, _ = await asyncio.wait(watching | {endpoint_start}, return_when=asyncio.FIRST_COMPLETED)
            if stopping.is_set():
                return
            for task in done:
                await task
            endpoint_exit = asyncio.create_task(endpoint.wait())
            watching.add(endpoint_exit)
            tasks.add(endpoint_exit)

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
            results = await asyncio.gather(
                docker.stop(), *(endpoint.stop() for endpoint in endpoints), return_exceptions=True,
            )
            for result in results:
                if isinstance(result, BaseException):
                    raise result
        finally:
            for sig in _STOP_SIGNALS:
                loop.remove_signal_handler(sig)


def run() -> None:
    parser = argparse.ArgumentParser(description="Start the local LiveKit server and its configured HTTPS endpoint.")
    options = parser.add_mutually_exclusive_group()
    options.add_argument(
        "--config", type=Path, help="YAML file with server ports, TLS settings and an optional credentials_file",
    )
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
