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
sample launches its hub and worker, plus optional session recording, and never
starts or stops model servers.

How to run (from agent-samples/simple-vlm-example/):
    uv sync && uv run simple_vlm_example
"""
from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from xr_ai_launcher import Process, run_stack
from xr_ai_logging import setup_logging

_BASE = Path(__file__).resolve().parent
_LIVEKIT_CONFIG = Path("../../services/livekit-server/sample_livekit_server.yaml")
_WEB_FRONTEND_CONFIG = Path("../../services/web-frontend/web_frontend.yaml")

_CAPTURE_PROCESS = Process(
    "capture",
    "../../services/device-io-hub",
    "device_io_capture",
    config="yaml/media_capture.yaml",
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Vision question answering over voice or text.",
    )
    parser.add_argument(
        "--session-recording",
        action="store_true",
        help=(
            "enable session recording of participant video, bidirectional audio, "
            "and data-channel traffic"
        ),
    )
    parser.add_argument("--hub-config", type=Path, metavar="PATH",
                        help=("use hub YAML (relative to launch directory). Use --no-local-livekit or "
                              "--no-web-frontend to skip starting those services"))
    parser.add_argument("--health-port", type=int, metavar="PORT",
                        help="serve stack process health on loopback PORT (1–65535; disabled by default)")
    livekit = parser.add_mutually_exclusive_group()
    livekit.add_argument(
        "--livekit-config", metavar="PATH", type=lambda value: Path(value).expanduser().resolve(),
        help="launch LiveKit with this YAML (relative to launch directory)",
    )
    livekit.add_argument(
        "--no-local-livekit", dest="livekit_config", action="store_const", const=None,
        help="skip local LiveKit and use the hub YAML lk_internal_url and lk_token_url",
    )
    frontend = parser.add_mutually_exclusive_group()
    frontend.add_argument(
        "--frontend-config", metavar="PATH", type=lambda value: Path(value).expanduser().resolve(),
        help="launch the web frontend with this YAML (relative to launch directory)",
    )
    frontend.add_argument(
        "--no-web-frontend", dest="frontend_config", action="store_const", const=None,
        help="leave web frontend startup to the deployment",
    )
    parser.set_defaults(livekit_config=_LIVEKIT_CONFIG, frontend_config=_WEB_FRONTEND_CONFIG)
    return parser


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    return _parser().parse_args(sys.argv[1:] if argv is None else argv)


def _build_processes(
    *, capture: bool = False, hub_config: Path | None = None,
    livekit_config: str | Path | None = _LIVEKIT_CONFIG,
    frontend_config: str | Path | None = _WEB_FRONTEND_CONFIG,
) -> list[Process]:
    processes = [
        Process(
            "hub",
            "../../services/device-io-hub",
            "device_io_hub",
            config=hub_config or "yaml/device_io_hub.yaml",
        ),
        Process(
            "worker",
            "worker",
            "simple_vlm_example_worker",
            config="yaml/simple_vlm_example_worker.yaml",
        ),
    ]
    if capture:
        processes.insert(1, _CAPTURE_PROCESS)
    if livekit_config is not None:
        processes.insert(0, Process(
            "livekit", "../../services/livekit-server", "livekit_server", config=livekit_config,
        ))
    if frontend_config is not None:
        processes.append(Process(
            "web-frontend", "../../services/web-frontend", "web_frontend", config=frontend_config,
        ))
    return processes


PROCESSES = _build_processes()


def run(argv: Sequence[str] | None = None) -> None:
    args = _parse_args(argv)
    hub_config = args.hub_config.expanduser().resolve() if args.hub_config is not None else None
    setup_logging("orchestrator", namespace="simple-vlm-example")
    processes = _build_processes(
        capture=args.session_recording, hub_config=hub_config,
        livekit_config=args.livekit_config, frontend_config=args.frontend_config,
    )
    run_stack(processes, _BASE, health_port=args.health_port)


if __name__ == "__main__":
    run()
