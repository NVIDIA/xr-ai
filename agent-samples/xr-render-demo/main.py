# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Run the XR Render application and its services.

Architecture (per AGENTS.md + the Agentic AI for XR design doc):

  Web client ── LiveKit ──► DeviceIOHub ──IPC──► XR Render agent
                                      └─IPC──► session recording (with --session-recording)
  Web client ── WebRTC ──► cloudxr-runtime
                        XR Render agent ──native tool──► scene ──► LOVR (OpenXR)

The agent receives voice queries from the hub and routes them through a
supervisor plus five focused subagents (placement, appearance, object,
vision, memory). Each subagent calls sample-local scene tools to read and
mutate the XR scene. The scene process owns LOVR and scene state. CloudXR
runs alongside as its own stream; neither stack passes through the other.

The sample consumes model endpoints that are started separately. Run
``uv run --locked python main.py`` from the sample directory.
Set ``LOVR_BIN`` to use an existing LÖVR installation. Otherwise the sample
uses a cached release or downloads it on the supported platform.
"""

from __future__ import annotations

import argparse
import asyncio
import ctypes
import fcntl
import json
import os
import platform
import shutil
import signal
import subprocess
import sys
import sysconfig
from collections.abc import Callable, Sequence
from contextlib import AbstractAsyncContextManager, ExitStack, suppress
from pathlib import Path

import xr_ai_services
import yaml
from loguru import logger
from xr_ai_launcher import (
    Process,
    is_native_profile,
    read_device_profile,
    run_stack,
    run_with_signal_shutdown,
)
from xr_ai_logging import setup_logging
from xr_ai_sample_helpers.readiness import serve_readiness
from xr_ai_sample_helpers.shutdown import prepare_inline_environment

_BASE = Path(__file__).resolve().parent
_APP_CONFIG = _BASE / "yaml/xr_render_demo.yaml"
_CLOUDXR_CONFIG = _BASE / "yaml/cloudxr_runtime.yaml"
_HUB_CONFIG = _BASE / "yaml/device_io_hub.yaml"

_LOVR_CACHE = (_BASE / "../../deps/lovr").resolve()
_LOVR_VERSION = "0.18.0"
_LOVR_BASE_URL = f"https://github.com/bjornbytes/lovr/releases/download/v{_LOVR_VERSION}"

# (sys.platform, platform.machine().lower()) → release asset filename
_LOVR_ASSETS: dict[tuple[str, str], str] = {
    ("linux", "x86_64"): f"lovr-v{_LOVR_VERSION}-x86_64.AppImage",
}


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Conversational agent for a live CloudXR scene.",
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
    with ExitStack() as stack:
        hub_config = args.hub_config.expanduser().resolve() if args.hub_config is not None else None
        await _ensure_lovr_bin()
        if hub_config is None:
            if is_native_profile(read_device_profile(_CLOUDXR_CONFIG)):
                # Keep signaling active and resolve assets relative to the original Hub YAML.
                key = "DEVICE_IO_HUB_NO_WEB_CLIENT"
                if key in os.environ:
                    stack.callback(os.environ.__setitem__, key, os.environ[key])
                else:
                    stack.callback(os.environ.pop, key, None)
                os.environ[key] = "1"
            else:
                clients = _BASE.parents[1] / "client-samples"
                await _ensure_web_vendor(clients / "web-xr-build/build.sh", clients / "web-xr/vendor")
        processes = [
            Process("hub", command=xr_ai_services.device_io_hub(), config=hub_config or _HUB_CONFIG),
        ]
        if args.session_recording:
            processes.append(
                Process("capture", command=xr_ai_services.device_io_capture(), config=_BASE / "yaml/media_capture.yaml")
            )
        processes.extend([
            Process("cloudxr", command=xr_ai_services.cloudxr_runtime(), config=_CLOUDXR_CONFIG),
            Process(
                "video-memory",
                command=xr_ai_services.video_memory_service(),
                config=_BASE / "yaml/video_memory_service.yaml",
            ),
            Process(
                "scene",
                command=Path(sysconfig.get_path("scripts")) / "xr_render_scene",
                config=_BASE / "scene/scene_service.yaml",
            ),
            Process(
                "openxr-service",
                command=xr_ai_services.openxr_service(),
                config=_BASE / "yaml/openxr_service.yaml",
                quiet_native_output=True,
            ),
        ])
        async with run_stack(processes), app_ready() as ready_file:
            from xr_render_demo.app import run_xr_demo
            from xr_render_demo.config import load_config

            config = load_config(_APP_CONFIG)
            await run_xr_demo(config, ready_file=ready_file, _log_file=log_file)


async def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    log_file = setup_logging("app", namespace="xr-render-demo")
    with serve_readiness(args.health_port) as app_ready:
        await run_sample(args, log_file, app_ready)


async def _stop_setup(child: subprocess.Popen) -> None:
    # Keep the leader unreaped until escalation to reserve its group ID.
    with suppress(ProcessLookupError):
        os.killpg(child.pid, signal.SIGTERM)
    try:
        await asyncio.sleep(0.5)
    finally:
        with suppress(ProcessLookupError):
            os.killpg(child.pid, signal.SIGKILL)
        async with asyncio.timeout(2):
            while child.poll() is None:
                await asyncio.sleep(0.01)
            # npm can outlive the shell. Reap only descendants of this setup group.
            with suppress(ChildProcessError):
                while True:
                    if os.waitpid(-child.pid, os.WNOHANG)[0] == 0:
                        await asyncio.sleep(0.01)


async def _run_setup(command: list[str], *, cwd: Path) -> int:
    """Run a setup command before the service stack starts, keeping cancellation responsive."""
    # On Linux adopt orphaned build children only for the duration of setup.
    libc = ctypes.CDLL(None, use_errno=True)
    previous = ctypes.c_int()
    get_subreaper, set_subreaper = 37, 36
    if libc.prctl(get_subreaper, ctypes.byref(previous), 0, 0, 0) or libc.prctl(set_subreaper, 1, 0, 0, 0):
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error))
    try:
        child = subprocess.Popen(command, cwd=cwd, start_new_session=True)
        try:
            while child.poll() is None:
                await asyncio.sleep(0.05)
            return child.returncode
        finally:
            if child.returncode is None:
                await _stop_setup(child)
    finally:
        libc.prctl(set_subreaper, previous.value, 0, 0, 0)


async def _ensure_lovr_bin() -> None:
    """Resolve or download the LÖVR binary and expose it via $LOVR_BIN."""
    if os.environ.get("LOVR_BIN"):
        return
    scene = yaml.safe_load((_BASE / "scene/scene_service.yaml").read_text(encoding="utf-8"))
    if scene is None:
        scene = {}
    if not isinstance(scene, dict):
        raise ValueError("scene_service.yaml must contain a mapping")
    if scene.get("lovr_bin"):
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
        )

    cached = _LOVR_CACHE / asset
    if cached.is_file() and os.access(cached, os.X_OK):
        os.environ["LOVR_BIN"] = str(cached)
        return
    cached.parent.mkdir(parents=True, exist_ok=True)
    with (cached.parent / "download.lock").open("a", encoding="utf-8") as lock:
        while True:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                await asyncio.sleep(0.05)
        if not (cached.is_file() and os.access(cached, os.X_OK)):
            url = f"{_LOVR_BASE_URL}/{asset}"
            logger.info("LOVR v{} not found — downloading from {}", _LOVR_VERSION, url)
            partial = cached.with_suffix(cached.suffix + ".partial")
            try:
                downloader = _BASE / "xr_render_demo/_download_lovr.py"
                status = await _run_setup(
                    [sys.executable, "-I", str(downloader), url, str(partial)], cwd=cached.parent
                )
                if status:
                    sys.exit(status if status > 0 else 128 - status)
                partial.chmod(partial.stat().st_mode | 0o111)
                partial.rename(cached)
            except OSError as exc:
                sys.exit(f"\n  [setup] LOVR download failed: {exc}\n")
            finally:
                partial.unlink(missing_ok=True)
            logger.info("LOVR saved to {}", cached)
        else:
            logger.info("Using cached LOVR: {}", cached)

    os.environ["LOVR_BIN"] = str(cached)


# ── Web vendor bundle ─────────────────────────────────────────────────────────


async def _ensure_web_vendor(build_sh: Path, vendor_dir: Path) -> None:
    """Build the sample's web vendor bundle when outputs are missing or out of date."""
    cloudxr_out = vendor_dir / "cloudxr-sdk.esm.mjs"
    livekit_out = vendor_dir / "livekit-client.esm.mjs"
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
        built_livekit_version = livekit_version_marker.read_text(encoding="utf-8").strip()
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
    status = await _run_setup(["bash", str(build_sh)], cwd=build_sh.parent)
    if status:
        sys.exit(f"\n  [setup] build.sh failed (exit {status}).\n  Check the output above, then re-run.\n")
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
        built_livekit_version = livekit_version_marker.read_text(encoding="utf-8").strip()
    except OSError:
        built_livekit_version = ""
    if built_version != sdk_version or built_livekit_version != livekit_version:
        sys.exit("\n  [setup] build.sh completed without recording the requested vendor versions.\n")
    logger.info("Web vendor bundle ready")


if __name__ == "__main__":
    prepare_inline_environment()
    run_with_signal_shutdown(main())
