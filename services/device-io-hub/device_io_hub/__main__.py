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
from device_io_hub.transport.livekit import LiveKitConnector, make_client_token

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

    cfg = load_config()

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
    main_task = asyncio.current_task()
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

        token = make_client_token(cfg, identity="ios-client") if cfg.lk_token_url is None else None
        web_scheme = "https" if cfg.web_server_tls else "http"
        # External clients reach LiveKit via the web server's /rtc proxy;
        # without that, LiveKit's native plain ws:// is the only path.
        if cfg.enable_web_server:
            lk_scheme   = "wss" if cfg.web_server_tls else "ws"
            lk_url_port = cfg.web_server_port
        else:
            lk_scheme   = "ws"
            lk_url_port = cfg.lk_port_ws
        logger.info("LiveKit URL : {}://localhost:{}", lk_scheme, lk_url_port)
        logger.info("Room        : {}", cfg.room_name)
        if token is not None:
            logger.info("Token       : {}", token)
        if cfg.enable_web_server:
            logger.info("Web client  : {}://localhost:{}", web_scheme, cfg.web_server_port)
        if _recorder is not None:
            logger.info("Recording   : {}", rc.out_dir)

        if hub_task.done():
            hub_task.result()
            raise RuntimeError("DeviceIOHub IPC stopped during startup")
        if ready_file:
            ready_file.touch()

        logger.info("DeviceIOHub running — press Ctrl-C to exit")
        conn_task  = asyncio.create_task(connector.run(), name="connector")
        stats_task = asyncio.create_task(_stats_loop(),   name="stats")
        tasks.extend([conn_task, stats_task])
        done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        for task in done:
            task.result()
            raise RuntimeError(f"DeviceIOHub task {task.get_name()} stopped unexpectedly")
    except asyncio.CancelledError:
        if not stopping:
            raise
    finally:
        stopping = True
        logger.info("Shutting down…")
        failure = sys.exception()
        try:
            async with AsyncExitStack() as cleanup:
                if connector_started:
                    cleanup.push_async_callback(connector.stop)
                cleanup.callback(hub.close)
                hub.stop()
                for task in tasks:
                    task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)
                if _recorder is not None:
                    recorder, _recorder = _recorder, None
                    for participant in _participants | _frame_counts.keys():
                        cleanup.callback(recorder.close_participant, participant)
        except (Exception, asyncio.CancelledError):
            if failure is None:
                raise
            logger.exception("DeviceIOHub cleanup failed while handling an earlier failure")
        finally:
            for sig in installed_signals:
                loop.remove_signal_handler(sig)


def run() -> None:
    p = argparse.ArgumentParser(description="Run the DeviceIOHub media and IPC service", allow_abbrev=False)
    p.add_argument("--config", type=Path, default=None)
    p.add_argument("--ready-file", type=Path, default=None)
    ns = p.parse_args()
    try:
        # Taken before main() binds or starts anything; see _instance. Never
        # released here: the kernel drops it at process exit, after atexit
        # handlers such as the LiveKit container stop have run.
        acquire_instance_lock()
        asyncio.run(main(ready_file=ns.ready_file))
    except StartupError as e:
        # The message is a pre-formatted banner; print it as-is and exit
        # cleanly so the operator isn't buried under a traceback.
        print(str(e), file=sys.stderr, flush=True)
        sys.exit(1)


if __name__ == "__main__":
    run()
