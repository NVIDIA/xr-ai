# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
simple-vlm-example orchestrator — vision Q&A over voice or text.

Pipeline
--------
Audio in (mic)     → STT → text query ─┐
Text in (data ch.) ─────→ text query ──┴→ latest video frame → VLM stream
                                                      │
                             sentence-batched TTS  ←──┴──→ data channel reply

Model deployment
----------------
STT, VLM, and TTS are reused from services started outside this sample. The
sample launches its hub and runs the agent inline, plus optional session recording, and never
starts or stops model servers.

Run ``uv run --locked python main.py`` from the sample directory.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from contextlib import AbstractAsyncContextManager
from pathlib import Path

import xr_ai_services
from xr_ai_launcher import Process, run_stack, run_with_signal_shutdown
from xr_ai_logging import setup_logging
from xr_ai_sample_helpers.readiness import serve_readiness
from xr_ai_sample_helpers.shutdown import prepare_inline_environment

_BASE = Path(__file__).resolve().parent
_APP_CONFIG = _BASE / "yaml/simple_vlm_example.yaml"


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Vision question answering over voice or text.",
    )
    parser.add_argument(
        "--session-recording",
        action="store_true",
        help=("enable session recording of participant video, bidirectional audio, and data-channel traffic"),
    )
    parser.add_argument(
        "--hub-config",
        type=Path,
        metavar="PATH",
        help="use hub YAML instead of the sample default (relative to launch directory)",
    )
    parser.add_argument(
        "--health-port",
        type=int,
        metavar="PORT",
        help="serve sample readiness on loopback PORT (1–65535; disabled by default)",
    )
    return parser.parse_args(argv)


async def run_sample(
    args: argparse.Namespace,
    log_file: Path,
    app_ready: Callable[[], AbstractAsyncContextManager[Path | None]],
) -> None:
    hub_config = args.hub_config.expanduser().resolve() if args.hub_config is not None else None
    processes = [
        Process("livekit", command=xr_ai_services.livekit_server(), config=_BASE / "yaml/livekit_server.yaml"),
        Process(
            "hub",
            command=xr_ai_services.device_io_hub(),
            config=hub_config or _BASE / "yaml/device_io_hub.yaml",
        ),
    ]
    if args.session_recording:
        processes.append(
            Process("capture", command=xr_ai_services.device_io_capture(), config=_BASE / "yaml/media_capture.yaml")
        )
    processes.append(
        Process("frontend", command=xr_ai_services.web_frontend(), config=_BASE / "yaml/web_frontend.yaml")
    )
    async with run_stack(processes), app_ready() as ready_file:
        from simple_vlm_example.app import answer_visual_questions
        from simple_vlm_example.config import load_config

        config = load_config(_APP_CONFIG)
        await answer_visual_questions(config, ready_file=ready_file, _log_file=log_file)


async def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    log_file = setup_logging("app", namespace="simple-vlm-example")
    with serve_readiness(args.health_port) as app_ready:
        await run_sample(args, log_file, app_ready)


if __name__ == "__main__":
    prepare_inline_environment()
    run_with_signal_shutdown(main())
