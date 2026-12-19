# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
xr-render-demo orchestrator. Runs the process stack for this sample.

Architecture (per AGENTS.md + the Agentic AI for XR design doc):

  Web client ── LiveKit ──► DeviceIOHub ──IPC──► worker (this sample's agent)
                                      └─IPC──► session recording (with --session-recording)
  Web client ── WebRTC ──► cloudxr-runtime
                        worker ──native tool──► scene ──► LOVR (OpenXR)

The worker receives voice queries from the hub and routes them through a
supervisor plus five focused subagents (placement, appearance, object,
vision, memory). Each subagent calls sample-local scene tools to read and
mutate the XR scene. The scene process owns LOVR and scene state. CloudXR
runs alongside as its own stream; neither stack passes through the other.

Prerequisites
-------------
All model services must already be running before this demo starts. The sample
never starts or stops them. The sample model stack includes Pocket TTS:

    uv run --project agent-samples/xr-render-demo/model-servers xr_render_demo_model_servers

How to run (from the repo root or any directory):
    uv run --project agent-samples/xr-render-demo xr_render_demo

On first run the orchestrator auto-downloads LOVR v0.18.0 to deps/lovr/ inside
the repo and, for WebRTC device profiles, builds the web vendor bundle
(requires npm + network). Native CloudXR profiles never load the web page, so
the vendor build is skipped and the hub serves only its signaling endpoints.
Both steps are skipped once their current-version outputs exist.

To use a custom LOVR build instead of the auto-downloaded one:
    export LOVR_BIN=/path/to/your/lovr      # or set lovr_bin: in scene/scene_service.yaml

Then open https://<host>:8080, click "Start Mic", click "Launch XR" (or the
WebXR DevUI on desktop). Speak a scene command; the agent interprets it and
mutates the XR scene (move, recolor, add, remove, etc.).

The CloudXR EULA is accepted via cloudxr_runtime.yaml (see ``accept_eula``).
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import urllib.request
from collections.abc import Sequence
from pathlib import Path

from loguru import logger
from xr_ai_launcher import (
    Process,
    is_native_profile,
    read_device_profile,
    run_stack,
)
from xr_ai_logging import setup_logging

_BASE = Path(__file__).resolve().parent
_LIVEKIT_CONFIG = Path("../../services/livekit-server/sample_livekit_server.yaml")

_WORKER_CONFIG = "yaml/xr_render_demo_worker.yaml"
_CLOUDXR_CONFIG = "yaml/cloudxr_runtime.yaml"
_WEB_FRONTEND_CONFIG = Path("yaml/web_frontend.yaml")


# ── Process stack ─────────────────────────────────────────────────────────────
#
_CAPTURE_PROCESS = Process(
    "capture",
    "../../services/device-io-hub",
    "device_io_capture",
    config="yaml/media_capture.yaml",
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Conversational agent for a live CloudXR scene.",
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
    *, capture: bool = False, hub_config: Path | None = None, frontend_cloudxr: bool = False,
    livekit_config: str | Path | None = _LIVEKIT_CONFIG,
    frontend_config: str | Path | None = _WEB_FRONTEND_CONFIG,
) -> list[Process]:
    processes = [
        Process("hub",        "../../services/device-io-hub",                "device_io_hub",
                config=hub_config or "yaml/device_io_hub.yaml"),
        Process("cloudxr",    "../../services/cloudxr-runtime",               "cloudxr_runtime",
                config="yaml/cloudxr_runtime.yaml",
                environment={"XR_AI_CLOUDXR_EXTERNAL_WEB_SIGNALING": "1"} if frontend_cloudxr else {}),
        Process("video-memory", "../../services/video-memory-service", "video_memory_service",
                config="yaml/video_memory_service.yaml"),
        Process("scene",      "scene",                                "xr_render_scene",
                config="scene/scene_service.yaml"),
        Process("openxr-service", "../../services/openxr-service",  "openxr_service",
                config="yaml/openxr_service.yaml",
                quiet_native_output=True),
        Process("worker",     "worker",                              "xr_render_demo_worker",
                config=_WORKER_CONFIG),
    ]
    if capture:
        hub_index = next(
            index for index, process in enumerate(processes) if process.name == "hub"
        )
        processes.insert(hub_index + 1, _CAPTURE_PROCESS)
    if livekit_config is not None:
        processes.insert(0, Process(
            "livekit", "../../services/livekit-server", "livekit_server", config=livekit_config,
        ))
    if frontend_config is not None:
        processes.append(Process(
            "web-frontend", "../../services/web-frontend", "web_frontend", config=frontend_config,
        ))
    return processes


# Match an uncommented `lovr_bin:` line with a non-empty value.
_LOVR_BIN_LINE = re.compile(r"^\s*lovr_bin\s*:\s*\S")

# ── LOVR auto-download ────────────────────────────────────────────────────────

_LOVR_VERSION  = "0.18.0"
_LOVR_CACHE    = (_BASE / "../../deps/lovr").resolve()
_LOVR_BASE_URL = f"https://github.com/bjornbytes/lovr/releases/download/v{_LOVR_VERSION}"

# (sys.platform, platform.machine().lower()) → release asset filename
_LOVR_ASSETS: dict[tuple[str, str], str] = {
    ("linux",  "x86_64"): f"lovr-v{_LOVR_VERSION}-x86_64.AppImage",
}


def _dl_progress(block_num: int, block_size: int, total_size: int) -> None:
    # Carriage-return progress is intentionally still raw print() — loguru
    # records are line-oriented and would emit a fresh line per update,
    # defeating the in-place spinner.  The "downloading…" log line is
    # emitted via logger before urlretrieve begins, providing the file-log
    # context the spinner doesn't.
    if total_size > 0:
        pct = min(100, block_num * block_size * 100 // total_size)
        print(f"\r  [setup]   {pct}%   ", end="", flush=True)
    else:
        mb = block_num * block_size // (1024 * 1024)
        print(f"\r  [setup]   {mb} MB  ", end="", flush=True)


def _ensure_lovr_bin() -> None:
    """Resolve, download if needed, and expose the LOVR binary via $LOVR_BIN.

    Resolution order:
      1. $LOVR_BIN env var (already set by caller or shell)
      2. lovr_bin: in scene/scene_service.yaml (scene reads it directly)
      3. Cached AppImage under deps/lovr/ inside the repo
      4. Auto-download from GitHub releases into the cache, then chmod +x
    """
    if os.environ.get("LOVR_BIN"):
        return

    yaml_path = (_BASE / "scene/scene_service.yaml").resolve()
    if yaml_path.exists():
        for line in yaml_path.read_text().splitlines():
            if _LOVR_BIN_LINE.match(line):
                return

    key = (sys.platform, platform.machine().lower())
    asset = _LOVR_ASSETS.get(key)
    if asset is None:
        sys.exit(
            f"\n  xr-render-demo: LOVR auto-download is not supported on "
            f"{sys.platform}/{platform.machine()}.\n"
            f"\n"
            f"  Download LOVR v{_LOVR_VERSION} manually from:\n"
            f"    https://github.com/bjornbytes/lovr/releases/tag/v{_LOVR_VERSION}\n"
            f"\n"
            f"  Then set one of:\n"
            f"    export LOVR_BIN=/path/to/lovr\n"
            f"    lovr_bin: /path/to/lovr   (in scene/scene_service.yaml)\n"
        )

    cached = _LOVR_CACHE / asset
    if not cached.exists():
        url = f"{_LOVR_BASE_URL}/{asset}"
        logger.info("LOVR v{} not found — downloading from {}", _LOVR_VERSION, url)
        _LOVR_CACHE.mkdir(parents=True, exist_ok=True)
        partial = cached.with_suffix(cached.suffix + ".partial")
        try:
            urllib.request.urlretrieve(url, partial, _dl_progress)
            print()  # end progress line (paired with _dl_progress's \r updates)
            partial.rename(cached)
        except Exception as exc:
            partial.unlink(missing_ok=True)
            sys.exit(f"\n  [setup] LOVR download failed: {exc}\n")
        cached.chmod(cached.stat().st_mode | 0o111)
        logger.info("LOVR saved to {}", cached)
    else:
        logger.info("Using cached LOVR: {}", cached)

    os.environ["LOVR_BIN"] = str(cached)


# ── Web vendor bundle ─────────────────────────────────────────────────────────

def _ensure_web_vendor() -> None:
    """Build the web vendor bundle when outputs are missing or out of date.

    Runs client-samples/web-xr-build/build.sh, which downloads the CloudXR SDK
    from NGC and produces vendor/cloudxr-sdk.esm.mjs and livekit-client.esm.mjs.
    Requires npm on PATH. Skipped when both outputs carry the CloudXR and
    LiveKit dependency versions selected by web-xr-build.
    """
    vendor_dir   = (_BASE / "../../client-samples/web-xr/vendor").resolve()
    cloudxr_out  = vendor_dir / "cloudxr-sdk.esm.mjs"
    livekit_out  = vendor_dir / "livekit-client.esm.mjs"
    build_sh = (_BASE / "../../client-samples/web-xr-build/build.sh").resolve()
    if not build_sh.exists():
        logger.warning(
            "web vendor bundle missing or stale and {} not found — skipping",
            build_sh,
        )
        return

    sdk_version_path = build_sh.parent / ".sdk-version"
    package_json_path = build_sh.parent / "package.json"
    version_marker = vendor_dir / ".cloudxr-sdk-version"
    livekit_version_marker = vendor_dir / ".livekit-client-version"
    try:
        sdk_version = sdk_version_path.read_text(encoding="utf-8").strip()
    except OSError as exc:
        sys.exit(f"\n  [setup] failed to read {sdk_version_path}: {exc}\n")
    if not sdk_version:
        sys.exit(f"\n  [setup] {sdk_version_path} is empty.\n")
    try:
        package = json.loads(package_json_path.read_text(encoding="utf-8"))
        livekit_version = package["dependencies"]["livekit-client"]
    except (OSError, KeyError, TypeError, json.JSONDecodeError) as exc:
        sys.exit(f"\n  [setup] failed to read {package_json_path}: {exc}\n")

    try:
        built_version = version_marker.read_text(encoding="utf-8").strip()
    except OSError:
        built_version = ""
    try:
        built_livekit_version = livekit_version_marker.read_text(
            encoding="utf-8"
        ).strip()
    except OSError:
        built_livekit_version = ""
    if (
        cloudxr_out.exists()
        and livekit_out.exists()
        and built_version == sdk_version
        and built_livekit_version == livekit_version
    ):
        return

    if not shutil.which("npm"):
        sys.exit(
            "\n  xr-render-demo: web vendor bundle missing or stale and npm is "
            "not on PATH.\n"
            "  Install Node.js (https://nodejs.org), then re-run, or build manually:\n"
            f"    cd {build_sh.parent} && ./build.sh\n"
        )

    logger.info(
        "Web vendor bundle missing or stale "
        "(CloudXR have={!r}, want={!r}; LiveKit have={!r}, want={!r}) — "
        "running build.sh: {}",
        built_version or None,
        sdk_version,
        built_livekit_version or None,
        livekit_version,
        build_sh,
    )
    result = subprocess.run([str(build_sh)], cwd=str(build_sh.parent))
    if result.returncode != 0:
        sys.exit(
            f"\n  [setup] build.sh failed (exit {result.returncode}).\n"
            f"  Check the output above, then re-run.\n"
        )
    missing = [path.name for path in (cloudxr_out, livekit_out) if not path.exists()]
    if missing:
        sys.exit(
            "\n  [setup] build.sh completed without producing: "
            f"{', '.join(missing)}.\n"
            "  Check the output above, then re-run.\n"
        )
    try:
        built_version = version_marker.read_text(encoding="utf-8").strip()
    except OSError:
        built_version = ""
    try:
        built_livekit_version = livekit_version_marker.read_text(
            encoding="utf-8"
        ).strip()
    except OSError:
        built_livekit_version = ""
    if built_version != sdk_version or built_livekit_version != livekit_version:
        sys.exit(
            "\n  [setup] build.sh completed without recording the requested "
            "vendor versions.\n"
        )
    logger.info("Web vendor bundle ready")


# ── Entry point ───────────────────────────────────────────────────────────────

def run(argv: Sequence[str] | None = None) -> None:
    args = _parse_args(argv)
    hub_config = args.hub_config.expanduser().resolve() if args.hub_config is not None else None
    setup_logging("orchestrator", namespace="xr-render-demo")
    frontend_config = args.frontend_config
    frontend_cloudxr = False
    if frontend_config is not None:
        frontend_cloudxr = not is_native_profile(read_device_profile(_BASE / _CLOUDXR_CONFIG))
        if frontend_cloudxr:
            _ensure_web_vendor()
        elif (_BASE / frontend_config).resolve() == (_BASE / _WEB_FRONTEND_CONFIG).resolve():
            frontend_config = "yaml/native_frontend.yaml"
            logger.info("native device profile: web client page disabled, skipping vendor build")
    _ensure_lovr_bin()
    processes = _build_processes(
        capture=args.session_recording,
        hub_config=hub_config,
        frontend_cloudxr=frontend_cloudxr,
        livekit_config=args.livekit_config,
        frontend_config=frontend_config,
    )
    run_stack(processes, _BASE, health_port=args.health_port)


if __name__ == "__main__":
    run()
