# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Launch native tea guidance with reused model services."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from contextlib import AbstractAsyncContextManager
from dataclasses import replace
from pathlib import Path

import xr_ai_services
from xr_ai_launcher import Process, run_stack, run_with_signal_shutdown
from xr_ai_logging import setup_logging
from xr_ai_sample_helpers.readiness import serve_readiness
from xr_ai_sample_helpers.shutdown import prepare_inline_environment

_BASE = Path(__file__).resolve().parent
_APP_CONFIG = _BASE / "yaml/tea_making_sample.yaml"


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Tea-making guidance with native XR agents.",
    )
    parser.add_argument(
        "--expose-web-events",
        action="store_true",
        help=("bind the unauthenticated event viewer to all IPv4 interfaces instead of loopback"),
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
    processes.append(Process("rag", command=xr_ai_services.rag_service(), config=_BASE / "yaml/rag_service.yaml"))
    async with run_stack(processes), app_ready() as ready_file:
        from tea_making_sample.app import run_tea_workflow
        from tea_making_sample.config import load_config

        config = replace(
            load_config(_APP_CONFIG),
            web_events_host="0.0.0.0" if args.expose_web_events else "127.0.0.1",
        )
        await run_tea_workflow(config, ready_file=ready_file, _log_file=log_file)


async def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    log_file = setup_logging("app", namespace="tea-making-sample")
    with serve_readiness(args.health_port) as app_ready:
        await run_sample(args, log_file, app_ready)


if __name__ == "__main__":
    prepare_inline_environment()
    run_with_signal_shutdown(main())
