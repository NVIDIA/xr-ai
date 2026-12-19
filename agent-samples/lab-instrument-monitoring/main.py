# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Launch lab instrument monitoring with reused model dependencies."""

from __future__ import annotations

import argparse
import json
import shutil
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path

from xr_ai_launcher import Process, read_config_scalar, run_stack
from xr_ai_logging import setup_logging

_BASE = Path(__file__).resolve().parent
_LIVEKIT_CONFIG = Path("../../services/livekit-server/sample_livekit_server.yaml")
_WEB_FRONTEND_CONFIG = Path("../../services/web-frontend/web_frontend.yaml")
_WORKER_CONFIG = _BASE / "yaml" / "lab_instrument_monitoring_worker.yaml"

_CAPTURE_PROCESS = Process(
    "capture",
    "../../services/device-io-hub",
    "device_io_capture",
    config="yaml/media_capture.yaml",
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run marker-associated lab instrument monitoring.",
    )
    parser.add_argument(
        "--expose-web-events",
        action="store_true",
        help=(
            "bind the unauthenticated event viewer to all IPv4 interfaces "
            "instead of loopback"
        ),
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


def _write_config(
    source: Path, target: Path, overrides: Mapping[str, str | Path]
) -> None:
    pending = set(overrides)
    lines: list[str] = []
    for line in source.read_text(encoding="utf-8").splitlines():
        key = line.partition(":")[0]
        if key in pending and line.startswith(f"{key}:"):
            lines.append(f"{key}: {json.dumps(str(overrides[key]))}")
            pending.remove(key)
        else:
            lines.append(line)
    if pending:
        raise ValueError(f"{source} has no top-level fields: {sorted(pending)}")
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _resolve_worker_path(key: str) -> Path:
    raw = read_config_scalar(_WORKER_CONFIG, key)
    if not raw:
        raise ValueError(f"{_WORKER_CONFIG} has no non-empty {key!r}")
    path = Path(raw)
    if not path.is_absolute():
        path = _WORKER_CONFIG.parent / path
    return path.resolve()


def _materialize_worker_config(
    runtime_dir: Path,
    *,
    expose_web_events: bool = False,
) -> Path:
    shutil.copyfile(_BASE / "yaml" / "models.json", runtime_dir / "models.json")
    worker_config = runtime_dir / "lab_instrument_monitoring_worker.yaml"
    _write_config(
        _WORKER_CONFIG,
        worker_config,
        {
            "voice_gate_yaml": _resolve_worker_path("voice_gate_yaml"),
            "device_map_yaml": _resolve_worker_path("device_map_yaml"),
            "artifacts_dir": _resolve_worker_path("artifacts_dir"),
            "web_events_host": "0.0.0.0" if expose_web_events else "127.0.0.1",
        },
    )
    return worker_config


def _build_processes(
    worker_config: Path = _WORKER_CONFIG, *, capture: bool = False, hub_config: Path | None = None,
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
            "lab_instrument_monitoring_worker",
            config=worker_config,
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


def run(argv: Sequence[str] | None = None) -> None:
    args = _parser().parse_args(argv)
    hub_config = args.hub_config.expanduser().resolve() if args.hub_config is not None else None
    setup_logging("orchestrator", namespace="lab-instrument-monitoring")
    with tempfile.TemporaryDirectory(prefix="lab-instrument-monitoring-config-") as directory:
        worker_config = _materialize_worker_config(
            Path(directory),
            expose_web_events=args.expose_web_events,
        )
        processes = _build_processes(
            worker_config, capture=args.session_recording, hub_config=hub_config,
            livekit_config=args.livekit_config, frontend_config=args.frontend_config,
        )
        run_stack(processes, _BASE, health_port=args.health_port)


if __name__ == "__main__":
    run()
