# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run the conversation-example hub and worker processes.

The worker composes voice input, Clef routing, four conversation destinations,
and the shared model clients. Its separately managed local model stack lives in
``model-servers/``. Optional session recording runs as a separate capture
process owned by DeviceIOHub.

Run from ``agent-samples/conversation-example/`` with ``uv run conversation_example``.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from xr_ai_launcher import Process, configure_sample_services, run_stack
from xr_ai_logging import setup_logging

_BASE = Path(__file__).resolve().parent

_CAPTURE_PROCESS = Process(
    "capture",
    "../../services/device-io-hub",
    "device_io_capture",
    config="yaml/media_capture.yaml",
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Conversational assistance with routed current-view observation.",
    )
    parser.add_argument(
        "--session-recording",
        action="store_true",
        help=("enable session recording of participant video, bidirectional audio, and data-channel traffic"),
    )
    parser.add_argument(
        "--hub-config", type=Path, metavar="PATH",
        help="use hub YAML (relative to launch directory)",
    )
    parser.add_argument(
        "--health-port", type=int, metavar="PORT",
        help="serve stack process health on loopback PORT (1–65535; disabled by default)",
    )
    return parser


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    return _parser().parse_args(sys.argv[1:] if argv is None else argv)


def _build_processes(
    *, capture: bool = False, hub_config: Path | None = None,
) -> list[Process]:
    """Build the hub, worker, and explicitly requested capture process."""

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
            "conversation_example_worker",
            config="yaml/conversation_example_worker.yaml",
        ),
    ]
    if capture:
        processes.insert(1, _CAPTURE_PROCESS)
    processes.insert(0, Process("livekit", "../../services/livekit-server", "livekit_server"))
    processes.append(Process("web-frontend", "../../services/web-frontend", "web_frontend"))
    return processes


PROCESSES = _build_processes()


def run(argv: Sequence[str] | None = None) -> None:
    args = _parse_args(argv)
    hub_config = args.hub_config.expanduser().resolve() if args.hub_config is not None else None
    setup_logging("orchestrator", namespace="conversation-example")
    processes = _build_processes(
        capture=args.session_recording, hub_config=hub_config,
    )
    run_stack(configure_sample_services(processes, _BASE), _BASE, health_port=args.health_port)


if __name__ == "__main__":
    run()
