# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Capture a demonstrated procedure or guide a participant through approved steps.

Capture saves evidence for creating a reusable procedure guide. Guide mode loads an
approved local guide and verifies progress while providing spoken guidance.

The application starts the hub and uses already available model services.
Choose --mode capture or --mode guide. In capture mode, say "start capture"
to begin and "stop capture" to finish; --output-root selects the packet directory.
Guide mode requires a guide file or directory path after --mode guide. Say "start guide" to begin
that guide and "stop guide" to cancel; connecting alone does not start it.
In either mode, --session-recording independently records the whole participant
connection; it does not start or stop procedure capture or guided execution.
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
_APP_CONFIG = _BASE / "yaml/procedure_capture_guide.yaml"


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Capture narrated procedures or follow an approved procedure with spoken guidance."
    )
    parser.add_argument("--mode", choices=("capture", "guide"), default="capture", help="capability to run")
    parser.add_argument(
        "guide_path",
        nargs="?",
        metavar="GUIDE_PATH",
        help=(
            "approved guide YAML file or directory containing exactly one top-level YAML file; "
            "absolute or relative to the sample directory (guide mode only)"
        ),
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        metavar="PATH",
        help="save task packets under PATH/sessions; overrides YAML artifacts_dir (relative to the launch directory)",
    )
    parser.add_argument(
        "--session-recording",
        action="store_true",
        help=(
            "record participant video, bidirectional audio, and data-channel traffic "
            "for the whole connection in either mode, independently of procedure capture or guide commands"
        ),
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
    args = parser.parse_args(argv)
    if args.mode == "capture" and args.guide_path is not None:
        parser.error("GUIDE_PATH requires --mode guide")
    if args.mode == "guide" and args.output_root is not None:
        parser.error("--output-root requires --mode capture")
    if args.mode == "guide" and (args.guide_path is None or not args.guide_path.strip()):
        parser.error("--mode guide requires a non-empty GUIDE_PATH")
    return args


async def run_sample(
    args: argparse.Namespace,
    log_file: Path,
    app_ready: Callable[[], AbstractAsyncContextManager[Path | None]],
) -> None:
    hub_config = args.hub_config.expanduser().resolve() if args.hub_config is not None else None
    processes = [
        Process("livekit", command=xr_ai_services.livekit_server(), config=_BASE / "yaml/livekit_server.yaml"),
        Process(
            "hub", command=xr_ai_services.device_io_hub(), config=hub_config or _BASE / "yaml/device_io_hub.yaml",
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
        from procedure_capture_guide.app import capture_or_guide
        from procedure_capture_guide.config import load_config

        config = load_config(
            _APP_CONFIG, mode=args.mode, guide_path=args.guide_path, output_root=args.output_root,
        )
        await capture_or_guide(config, ready_file=ready_file, _log_file=log_file)


async def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    if args.mode == "guide":
        args.guide_path = str((_BASE / Path(args.guide_path).expanduser()).resolve())
    elif args.output_root is not None:
        args.output_root = args.output_root.expanduser().resolve()
    log_file = setup_logging("app", namespace="procedure-capture-guide")
    with serve_readiness(args.health_port) as app_ready:
        await run_sample(args, log_file, app_ready)


if __name__ == "__main__":
    prepare_inline_environment()
    run_with_signal_shutdown(main())
