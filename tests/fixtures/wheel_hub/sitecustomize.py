# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Enable a synthetic LiveKit client inside the fixture's Hub runtime."""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import sys
import traceback
from pathlib import Path


def _install_fixture() -> None:
    import device_io_hub
    from device_io_hub import _config_loader, _instance
    from device_io_hub.ipc import ConnectorEndpoint
    from device_io_hub.transport import livekit
    from device_io_hub.transport.livekit._web_server import WebServer
    from xr_ai_hub import DataMessage

    run_dir = Path(os.environ["XRAI_WHEEL_HUB_RUN_DIR"]).resolve(strict=True)
    lock = run_dir / "hub.lock"
    if not run_dir.is_dir() or lock.is_symlink():
        raise ValueError("Smoke fixture requires a private runtime directory and lock")
    module = Path(device_io_hub.__file__).resolve()

    load_config = _config_loader.load_config

    def _isolated_config(config_path=None):
        config = load_config(config_path)
        for setting, filename in (
            ("hub_push_addr", "in"),
            ("hub_sub_addr", "pub"),
            ("hub_file_push_addr", "file-in"),
            ("hub_file_sub_addr", "file-pub"),
        ):
            path = run_dir / filename
            if path.is_symlink() or getattr(config, setting) != f"ipc://{path}":
                raise ValueError(f"Smoke fixture requires {setting} to be ipc://{path}")
        if not config.enable_web_server or config.web_server_host != "127.0.0.1" or config.web_server_tls:
            raise ValueError("Smoke fixture requires a loopback HTTP server")
        if config.enable_token_server or (config.video_recording or {}).get("enabled"):
            raise ValueError("Smoke fixture requires disabled token server and video recording")
        return config

    class _LiveKitFixture:
        def __init__(self, config) -> None:
            self._room = config.room_name
            self._web = WebServer(config)
            self._done = asyncio.Event()
            self._endpoint = ConnectorEndpoint(
                push_addr=config.hub_push_addr, sub_addr=config.hub_sub_addr, num_slots=2, max_frame_bytes=4096,
            )
            self._endpoint.on_return_data(self._responded)

        def _record(self, event: str, **details) -> None:
            record = {
                "event": event, "pid": os.getpid(), "prefix": sys.prefix, "module": str(module), "room": self._room,
                **details,
            }
            with (run_dir / "hub.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(record) + "\n")

        async def _responded(self, message: DataMessage) -> None:
            if message.topic == "wheel.pong" and not self._done.is_set():
                if message.data != b"pong:wheel-smoke" or message.participant_id != "wheel-client":
                    raise ValueError("Unexpected echo payload or recipient")
                self._record("response", payload=message.data.decode("utf-8"), participant=message.participant_id)
                self._done.set()

        async def start(self) -> None:
            started = False
            try:
                await self._web.start()
                await self._endpoint.register()
                await self._endpoint.notify_participant_joined("wheel-client")
                self._record("start")
                started = True
            finally:
                if not started:
                    self._endpoint.close()
                    await self._web.stop()

        async def run(self) -> None:
            async with asyncio.TaskGroup() as tasks:
                tasks.create_task(self._endpoint.run(), name="wheel-client-return")
                async with asyncio.timeout(15):
                    while not self._done.is_set():
                        await self._endpoint.push_data(DataMessage("wheel-client", "wheel.ping", 1, b"wheel-smoke"))
                        with contextlib.suppress(TimeoutError):
                            await asyncio.wait_for(self._done.wait(), timeout=0.1)

        async def stop(self) -> None:
            self._endpoint.stop()
            self._endpoint.close()
            await self._web.stop()
            self._record("stop")

    _instance.LOCK_PATH = lock
    _config_loader.load_config = _isolated_config
    livekit.LiveKitConnector = _LiveKitFixture


if Path(sys.argv[0]).name == "device_io_hub":
    try:
        _install_fixture()
    except Exception:  # noqa: BLE001 - a startup hook failure must not fall through to real LiveKit.
        traceback.print_exc()
        os._exit(1)
