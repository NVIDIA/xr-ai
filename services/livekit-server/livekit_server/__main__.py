# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run the local LiveKit server independently of DeviceIOHub."""
from __future__ import annotations

import argparse
import asyncio
import json
import signal
from pathlib import Path

from loguru import logger
from xr_ai_logging import setup_logging

from ._docker import LiveKitDocker, StartupError
from ._https import LiveKitEndpoint
from ._preflight import livekit_ports
from .config import load_server_config, with_prepared_tls

_STOP_SIGNALS = (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)


async def _watch_container(docker: LiveKitDocker) -> None:
    status = await docker.wait()
    raise StartupError(f"LiveKit container exited unexpectedly (status {status})")


async def main(config: Path | None, *, dev: bool = False, ready_file: Path | None = None) -> None:
    cfg = None if dev else with_prepared_tls(load_server_config(config))
    docker = LiveKitDocker(cfg)
    endpoint = LiveKitEndpoint(cfg) if cfg is not None else None
    if cfg is not None and not cfg.cert_file:
        logger.warning(
            "LiveKit is serving tokens over loopback HTTP. Configure cert_file and key_file "
            "to serve tokens and WSS over HTTPS."
        )
    loop = asyncio.get_running_loop()
    stopping = asyncio.Event()
    for sig in _STOP_SIGNALS:
        loop.add_signal_handler(sig, stopping.set)
    stop_task = asyncio.create_task(stopping.wait())
    tasks = {stop_task}
    try:
        if endpoint is not None:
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
        if endpoint is not None:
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
            shutdown = [docker.stop()]
            if endpoint is not None:
                shutdown.append(endpoint.stop())
            results = await asyncio.gather(*shutdown, return_exceptions=True)
            for result in results:
                if isinstance(result, BaseException):
                    raise result
        finally:
            for sig in _STOP_SIGNALS:
                loop.remove_signal_handler(sig)


def run() -> None:
    parser = argparse.ArgumentParser(description="Start LiveKit and its configured signaling and token endpoint.")
    options = parser.add_mutually_exclusive_group()
    options.add_argument(
        "--config", type=Path, help="YAML file with server ports, TLS settings and an optional credentials_file",
    )
    options.add_argument("--dev", action="store_true", help="start LiveKit in loopback development mode")
    parser.add_argument("--ready-file", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--check-stack", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--hub-config", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--development-tls", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    try:
        if args.check_stack:
            print(json.dumps(livekit_ports(args.hub_config, args.config, development_tls=args.development_tls)))
            return
        setup_logging("livekit")
        asyncio.run(main(args.config, dev=args.dev, ready_file=args.ready_file))
    except (OSError, StartupError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    run()
