# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run one of this group's samples on DeviceIOHub: the hub, optional session recording, then the app.

  uv run single-multimodal-model-examples simple-vlm

Every sample in this folder shares one model profile (`models.json`, served by
`model-servers/`) and one set of hub, voice-gate and session-recording files
(`yaml/`). The app process is the sample's own uv project, run as its
`<name>_app` script with its `app.yaml` (`simple-vlm` -> `simple_vlm_app`).
Model servers are never started here.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from xr_ai_launcher import Process, run_stack
from xr_ai_logging import setup_logging

HERE = Path(__file__).resolve().parent
SAMPLES = sorted(p.name for p in HERE.iterdir() if (p / "app.yaml").is_file())

# What a sample needs started before its app, beyond the hub. None of this group's samples needs anything yet.
EXTRA: dict[str, list[Process]] = {}


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="single-multimodal-model-examples",
        description="Run a single-multimodal-model sample: DeviceIOHub and its app.",
    )
    parser.add_argument("sample", help=f"the sample's folder: {', '.join(SAMPLES)}")
    parser.add_argument(
        "--session-recording",
        action="store_true",
        help=(
            "enable session recording of participant video, bidirectional "
            "audio, and data-channel traffic"
        ),
    )
    parser.add_argument(
        "--hub-config",
        type=Path,
        metavar="PATH",
        help="use hub YAML instead of yaml/device_io_hub.yaml "
        "(relative to launch directory)",
    )
    parser.add_argument(
        "--health-port",
        type=int,
        metavar="PORT",
        help="serve stack process health on loopback PORT "
        "(1–65535; disabled by default)",
    )
    return parser


def processes(
    sample: str, *, capture: bool = False, hub_config: Path | None = None
) -> list[Process]:
    """The hub, optional recording, the sample's extras, then its app."""
    hub_project = "../../services/device-io-hub"
    stack = [
        Process(
            "hub",
            hub_project,
            "device_io_hub",
            config=hub_config or "yaml/device_io_hub.yaml",
        )
    ]
    if capture:
        stack.append(
            Process(
                "capture",
                hub_project,
                "device_io_capture",
                config="yaml/media_capture.yaml",
            )
        )
    app = sample.replace("-", "_") + "_app"
    return [
        *stack,
        *EXTRA.get(sample, []),
        Process("app", sample, app, config=f"{sample}/app.yaml"),
    ]


def main(argv: Sequence[str] | None = None) -> None:
    parser = _parser()
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    sample = args.sample.rstrip("/")
    if sample not in SAMPLES:
        parser.error(f"no sample {args.sample!r}; one of {', '.join(SAMPLES)}")
    hub_config = (
        args.hub_config.expanduser().resolve()
        if args.hub_config is not None
        else None
    )
    setup_logging("orchestrator", namespace=sample)
    run_stack(
        processes(
            sample, capture=args.session_recording, hub_config=hub_config
        ),
        HERE,
        health_port=args.health_port,
    )


if __name__ == "__main__":
    main()
