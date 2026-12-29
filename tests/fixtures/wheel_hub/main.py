# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A source app that echoes a client request through the DeviceIOHub service."""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import sys
from dataclasses import replace
from pathlib import Path

import xr_ai_hub
import xr_ai_launcher
import xr_ai_services
from xr_ai_hub import DataMessage, ProcessorEndpoint, Subscribe
from xr_ai_launcher import Process, run_stack
from xr_ai_sample_helpers.readiness import serve_readiness
from xr_ai_sample_helpers.shutdown import cancel_on_sigterm


def _record(run_dir: Path, event: str) -> None:
    record = {
        "event": event,
        "pid": os.getpid(),
        "prefix": sys.prefix,
        "hub_client": xr_ai_hub.__file__,
        "launcher": xr_ai_launcher.__file__,
    }
    with (run_dir / "app.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record) + "\n")


async def _echo(run_dir: Path, ready_file: Path) -> None:
    endpoint = ProcessorEndpoint(
        sub_addr=f"ipc://{run_dir}/pub",
        push_addr=f"ipc://{run_dir}/in",
        auto_subscribe=False,
        filter=Subscribe.DATA,
    )

    async def respond(message: DataMessage) -> None:
        if message.topic == "wheel.ping":
            await endpoint.send_return_data(replace(message, topic="wheel.pong", data=b"pong:" + message.data))

    endpoint.subscribe("wheel-client")
    endpoint.on_data(respond)
    worker = asyncio.create_task(endpoint.run(), name="echo")
    try:
        await endpoint.wait_until_running()
        if not await endpoint.wait_for_subscriptions(timeout=5):
            raise RuntimeError("Hub did not confirm the echo subscription")
        ready_file.touch()
        _record(run_dir, "ready")
        await worker
    finally:
        endpoint.stop()
        worker.cancel()
        await asyncio.gather(worker, return_exceptions=True)
        endpoint.close()


async def _main(config: Path, run_dir: Path) -> None:
    port = int(os.environ["XRAI_WHEEL_HUB_HEALTH_PORT"])
    try:
        with cancel_on_sigterm(), serve_readiness(port) as app_ready:
            services = [Process("hub", xr_ai_services.device_io_hub(), config=config)]
            async with run_stack(services), app_ready() as ready_file:
                await _echo(run_dir, ready_file)
    finally:
        _record(run_dir, "stop")


if __name__ == "__main__":
    assert not shutil.which("device_io_hub"), "service command leaked into the app's PATH"
    config = Path(__file__).resolve().with_name("hub.yaml")
    asyncio.run(_main(config, Path(os.environ["XRAI_WHEEL_HUB_RUN_DIR"]).resolve(strict=True)))
