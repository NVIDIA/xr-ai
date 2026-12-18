# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Entry point for device_io_hub.

    uv run device_io_hub          # via pyproject.toml script
    python -m device_io_hub       # direct module invocation
"""
from __future__ import annotations

import argparse
import asyncio
import collections
import os
import signal
import sys
import time
from contextlib import AsyncExitStack
from pathlib import Path

from loguru import logger
from xr_ai_logging import setup_logging

from device_io_hub._config_loader import load_config
from device_io_hub._errors import StartupError
from device_io_hub._instance import acquire_instance_lock
from device_io_hub.ipc import AudioChunk, DataMessage, HubEndpoint, ParticipantEvent, SlotView
from device_io_hub.transport.livekit import LiveKitConnector

STATS_INTERVAL = 5.0

_frame_counts: dict[str, int] = collections.defaultdict(int)
_audio_counts: dict[str, int] = collections.defaultdict(int)
_data_counts:  dict[str, int] = collections.defaultdict(int)
_participants: set[str] = set()

_recorder = None


async def on_frame(view: SlotView) -> None:
    _frame_counts[view.signal.participant_id] += 1
    if _recorder is not None:
        await _recorder.on_frame(view)


async def on_audio(chunk: AudioChunk) -> None:
    _audio_counts[chunk.participant_id] += 1


async def on_data(msg: DataMessage) -> None:
    text = msg.data.decode("utf-8", errors="replace") if msg.data else ""
    logger.debug(
        "data  participant={}  topic={!r}  {!r}",
        msg.participant_id, msg.topic, text[:120],
    )
    _data_counts[msg.participant_id] += 1


async def on_participant(event: ParticipantEvent) -> None:
    action = "joined" if event.joined else "left"
    logger.info("participant {} {}", event.participant_id, action)
    if event.joined:
        _participants.add(event.participant_id)
    else:
        _participants.discard(event.participant_id)
        _frame_counts.pop(event.participant_id, None)
        _audio_counts.pop(event.participant_id, None)
        _data_counts.pop(event.participant_id, None)
        if _recorder is not None:
            _recorder.close_participant(event.participant_id)


async def _stats_loop() -> None:
    while True:
        await asyncio.sleep(STATS_INTERVAL)
        if not _participants:
            continue
        parts = []
        for pid in sorted(_participants):
            fps   = _frame_counts.pop(pid, 0) / STATS_INTERVAL
            achps = _audio_counts.pop(pid, 0) / STATS_INTERVAL
            dps   = _data_counts.pop(pid, 0)  / STATS_INTERVAL
            parts.append(f"{pid}  video={fps:.1f}fps  audio={achps:.1f}ch/s  data={dps:.1f}msg/s")
        logger.debug("stats ─ {}", " │ ".join(parts))


async def main(ready_file: Path | None = None) -> None:
    global _recorder

    setup_logging("hub")

    try:
        cfg = load_config()
    except (OSError, ValueError) as exc:
        raise StartupError(str(exc)) from exc

    hub = HubEndpoint(
        pull_addr=cfg.hub_push_addr,
        pub_addr=cfg.hub_sub_addr,
        file_pull_addr=cfg.hub_file_push_addr,
        file_pub_addr=cfg.hub_file_sub_addr,
        file_hwm=cfg.incoming_file_ipc_hwm,
        file_max_bytes=cfg.incoming_file_max_bytes,
    )
    hub.on_frame(on_frame)
    hub.on_audio(on_audio)
    hub.on_data(on_data)
    hub.on_participant(on_participant)

    connector = LiveKitConnector(cfg)
    hub_task = asyncio.create_task(hub.run(), name="hub")
    tasks = [hub_task]
    connector_started = False
    installed_signals = []
    loop = asyncio.get_running_loop()
    try:
        await asyncio.sleep(0)
        await connector.start()
        connector_started = True

        vr_cfg = cfg.video_recording or {}
        if vr_cfg.get("enabled"):
            from device_io_hub.video import VideoRecorder, VideoRecorderConfig
            rc_defaults = VideoRecorderConfig()
            rc = VideoRecorderConfig(
                out_dir         = vr_cfg.get("out_dir",         rc_defaults.out_dir),
                chunk_frames    = int(vr_cfg.get("chunk_frames",    rc_defaults.chunk_frames)),
                max_total_bytes = int(vr_cfg.get("max_total_bytes", rc_defaults.max_total_bytes)),
                sample_fps      = float(vr_cfg.get("sample_fps",    rc_defaults.sample_fps)),
                bitrate         = int(vr_cfg.get("bitrate",         rc_defaults.bitrate)),
                gpu_id          = int(vr_cfg.get("gpu_id",          rc_defaults.gpu_id)),
            )
            _recorder = VideoRecorder(rc)
            logger.info("Video recording enabled  out_dir={}", rc.out_dir)

        web_scheme = "https" if cfg.web_server_tls else "http"
        sample_gateway = bool(os.environ.get("_XR_AI_SAMPLE_HUB_WEB_PORT"))
        if cfg.enable_web_server and cfg.web_client_livekit_url:
            suffix = " (ready when the sample client URL appears)" if sample_gateway else ""
            logger.info("Browser LiveKit : {}{}", cfg.web_client_livekit_url, suffix)
        if cfg.enable_web_server and cfg.web_client_token_url:
            logger.info("Browser Token   : configured")
        logger.info("Hub LiveKit     : {}", cfg.lk_internal_url)
        logger.info("Room            : {}", cfg.room_name)
        if cfg.enable_web_server:
            if sample_gateway:
                logger.info("Hub web backend : loopback TCP {} behind the sample client URL", cfg.web_server_port)
            else:
                host = cfg.web_server_host
                host = "localhost" if host in {"0.0.0.0", "::"} else host
                if ":" in host:
                    host = f"[{host}]"
                logger.info("Web client      : {}://{}:{}", web_scheme, host, cfg.web_server_port)
        if _recorder is not None:
            logger.info("Recording       : {}", rc.out_dir)

        if ready_file:
            ready_file.touch()

        stop = asyncio.Event()
        for sig in (signal.SIGINT, signal.SIGTERM):
            loop.add_signal_handler(sig, stop.set)
            installed_signals.append(sig)

        logger.info("DeviceIOHub running — press Ctrl-C to exit")
        conn_task  = asyncio.create_task(connector.run(), name="connector")
        stats_task = asyncio.create_task(_stats_loop(),   name="stats")
        stop_task = asyncio.create_task(stop.wait(), name="shutdown-signal")
        tasks.extend([conn_task, stats_task, stop_task])
        done, _ = await asyncio.wait(
            (stop_task, conn_task),
            return_when=asyncio.FIRST_COMPLETED,
        )
        if conn_task in done:
            await conn_task
    finally:
        logger.info("Shutting down…")
        failure = sys.exception()
        try:
            async with AsyncExitStack() as cleanup:
                if connector_started:
                    cleanup.push_async_callback(connector.stop)
                cleanup.callback(hub.close)
                for sig in installed_signals:
                    loop.remove_signal_handler(sig)
                hub.stop()
                for task in tasks:
                    task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)
        except (Exception, asyncio.CancelledError):
            if failure is None:
                raise
            logger.exception("DeviceIOHub cleanup failed while handling an earlier failure")


def run() -> None:
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("--ready-file", type=Path, default=None)
    ns, _ = p.parse_known_args()
    try:
        # Taken before main() binds or starts anything; see _instance. Never
        # released here: the kernel drops it at process exit.
        acquire_instance_lock()
        asyncio.run(main(ready_file=ns.ready_file))
    except StartupError as e:
        # The message is a pre-formatted banner; print it as-is and exit
        # cleanly so the operator isn't buried under a traceback.
        print(str(e), file=sys.stderr, flush=True)
        sys.exit(1)


if __name__ == "__main__":
    run()
