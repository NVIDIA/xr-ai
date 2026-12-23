# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
LiveKit server Docker lifecycle.

Owns a foreground docker run process and stops only the container identified
by that run's cidfile. Startup errors distinguish an occupied signaling port,
a missing Docker command, an early container exit, and a readiness timeout.
"""
from __future__ import annotations

import asyncio
import atexit
import os
import subprocess
import tempfile
from collections import deque
from contextlib import suppress
from pathlib import Path
from time import monotonic

import yaml
from loguru import logger

from .config import LiveKitServerConfig

_STOP_TIMEOUT = 10.0          # seconds Docker gives the container to stop
_SHUTDOWN_BUDGET = 17.0       # leave time before the launcher's 20 s escalation
_FORCE_REMOVE_TIMEOUT = 2.0
_FORCE_CLEANUP_RESERVE = _FORCE_REMOVE_TIMEOUT + 1.0
_READY_TIMEOUT = 30.0         # seconds to wait for the LiveKit port to open
_OUTPUT_CAPTURE_BYTES = 4096  # how much subprocess output to retain for diagnostics
_BANNER = "━" * 56

_CONTAINER_NAME = "xr-ai-livekit-server"
_LIVEKIT_IMAGE = "livekit/livekit-server:v1.13.5"


def _render_livekit_config(cfg: LiveKitServerConfig) -> str:
    return yaml.safe_dump({
        "port": cfg.lk_port_ws,
        "rtc": {
            "tcp_port": cfg.lk_port_tcp,
            "udp_port": cfg.lk_port_udp,
            "use_external_ip": cfg.lk_use_external_ip,
            "skip_external_ip_validation": cfg.lk_skip_external_ip_validation,
        },
        "keys": {cfg.api_key: cfg.api_secret},
        "logging": {"json": False, "level": "info"},
        "room": {"auto_create": True},
    }, sort_keys=False)


def _write_livekit_config(path: Path, cfg: LiveKitServerConfig) -> None:
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as cfg_file:
        cfg_file.write(_render_livekit_config(cfg))


class StartupError(RuntimeError):
    """User-facing LiveKit server startup or runtime failure."""


class LiveKitDocker:
    def __init__(self, cfg: LiveKitServerConfig | None) -> None:
        self._cfg    = cfg
        self._tmpdir: tempfile.TemporaryDirectory | None = None
        self._cidfile: Path | None = None
        self._proc:   asyncio.subprocess.Process | None  = None
        self._output: deque[bytes] = deque()
        self._output_size: int = 0
        self._log_task: asyncio.Task | None = None

    async def start(self) -> None:
        port = 7880 if self._cfg is None else self._cfg.lk_port_ws
        if await _signaling_port_open(port):
            hint = await asyncio.to_thread(_name_conflict_hint)
            raise StartupError(f"LiveKit signaling port {port} is already in use.{hint}")
        self._tmpdir = tempfile.TemporaryDirectory(prefix="xr_livekit_")
        directory = Path(self._tmpdir.name)
        self._cidfile = directory / "container.id"
        if self._cfg is None:
            container_args = [_LIVEKIT_IMAGE, "--dev", "--bind", "127.0.0.1"]
        else:
            config_path = directory / "livekit.yaml"
            _write_livekit_config(config_path, self._cfg)
            container_args = ["-v", f"{config_path}:/etc/livekit.yaml:ro",
                              _LIVEKIT_IMAGE, "--config", "/etc/livekit.yaml"]

        logger.info("Starting LiveKit container (port {})…", port)
        try:
            launch = asyncio.create_task(asyncio.create_subprocess_exec(
                "docker", "run", "--rm",
                "--name", _CONTAINER_NAME,
                "--cidfile", str(self._cidfile),
                "--network", "host",
                *container_args,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.STDOUT,
            ))
            try:
                self._proc = await asyncio.shield(launch)
            except asyncio.CancelledError:
                self._proc = await launch
                raise
        except FileNotFoundError:
            self._cleanup_tmpdir()
            raise _docker_missing() from None

        # Belt-and-suspenders: kill the container if Python exits without stop().
        atexit.register(self._atexit_kill)

        self._log_task = asyncio.create_task(self._drain_logs(), name="livekit-logs")
        try:
            await self._wait_ready(port)
        except StartupError:
            await self.stop()
            raise
        logger.info(
            "LiveKit container ready on port {}  pid={}",
            port, self._proc.pid,
        )

    async def wait(self) -> int:
        assert self._proc is not None
        return await self._proc.wait()

    def _container_id(self) -> str:
        if self._cidfile is None:
            return ""
        try:
            return self._cidfile.read_text(encoding="ascii").strip()
        except FileNotFoundError:
            return ""

    async def stop(self) -> None:
        proc = self._proc
        if proc is None:
            self._cleanup_tmpdir()
            return
        deadline = monotonic() + _SHUTDOWN_BUDGET

        def remaining() -> float:
            return max(0.0, deadline - monotonic())

        def graceful_time() -> float:
            return max(0.0, remaining() - _FORCE_CLEANUP_RESERVE)

        try:
            container = self._container_id()
            if container:
                logger.info("Stopping LiveKit container (pid={})…", proc.pid)
                stopped = await asyncio.to_thread(
                    subprocess.run,
                    ["docker", "stop", "--time", str(int(_STOP_TIMEOUT)), container],
                    stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True,
                    timeout=min(_STOP_TIMEOUT + 2, graceful_time()),
                )
                if "No such container" not in stopped.stderr:
                    stopped.check_returncode()
            elif proc.returncode is None:
                proc.terminate()
            await asyncio.wait_for(proc.wait(), timeout=min(5.0, graceful_time()))
        except (OSError, asyncio.TimeoutError, subprocess.SubprocessError) as exc:
            details = exc.stderr if isinstance(exc, subprocess.CalledProcessError) else None
            logger.warning("Graceful LiveKit shutdown failed: {}", (details or str(exc)).strip())
            if proc.returncode is None:
                with suppress(ProcessLookupError):
                    proc.kill()
            container = self._container_id()
            if container:
                await asyncio.to_thread(_remove_owned_container, container, min(_FORCE_REMOVE_TIMEOUT, remaining()))
            if proc.returncode is None:
                try:
                    await asyncio.wait_for(proc.wait(), timeout=remaining())
                except TimeoutError:
                    logger.warning("Timed out reaping the LiveKit Docker process (pid={})", proc.pid)
        finally:
            self._proc = None
            atexit.unregister(self._atexit_kill)
            await self._cancel_log_task()
            self._cleanup_tmpdir()

    # ── internals ─────────────────────────────────────────────────────────────

    async def _drain_logs(self) -> None:
        """
        Forward container output to the Python logger and retain the first
        ``_OUTPUT_CAPTURE_BYTES`` for diagnostics if startup fails.
        """
        if self._proc is None or self._proc.stdout is None:
            return
        try:
            async for line in self._proc.stdout:
                if self._output_size < _OUTPUT_CAPTURE_BYTES:
                    self._output.append(line)
                    self._output_size += len(line)
                logger.debug("[livekit] {}", line.decode(errors="replace").rstrip())
        except asyncio.CancelledError:
            raise
        except OSError:
            logger.exception(
                "LiveKit log drainer crashed — captured output may be truncated",
            )

    async def _wait_ready(self, port: int) -> None:
        loop = asyncio.get_running_loop()
        deadline = loop.time() + _READY_TIMEOUT
        while True:
            if self._proc is not None and self._proc.returncode is not None:
                # Give the log drainer a beat to flush any final output before
                # we read the captured buffer.
                await asyncio.sleep(0.1)
                output = self._captured()
                if "already in use" in output and _CONTAINER_NAME in output:
                    output += await asyncio.to_thread(_name_conflict_hint)
                raise _docker_exited_early(self._proc.returncode, output)
            if self._container_id() and await _signaling_port_open(port):
                return
            if loop.time() >= deadline:
                raise _docker_ready_timeout(_READY_TIMEOUT, port, self._captured())
            await asyncio.sleep(0.5)

    def _captured(self) -> str:
        if not self._output:
            return "(no output captured)"
        text = b"".join(self._output).decode("utf-8", errors="replace").rstrip()
        return text or "(empty output)"

    async def _cancel_log_task(self) -> None:
        """Cancel and await the log drainer task so no output lines are leaked."""
        task = self._log_task
        self._log_task = None
        if task is None:
            return
        if not task.done():
            task.cancel()
        await asyncio.gather(task, return_exceptions=True)

    def _cleanup_tmpdir(self) -> None:
        if self._tmpdir:
            self._tmpdir.cleanup()
            self._tmpdir = None

    def _atexit_kill(self) -> None:
        """Last-resort synchronous stop registered with atexit."""
        container = self._container_id()
        if container:
            subprocess.run(
                ["docker", "stop", "--time", "5", container],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=7,
            )


def _name_conflict_hint() -> str:
    try:
        listed = subprocess.run(
            ["docker", "ps", "-a", "--filter", f"name=^/{_CONTAINER_NAME}$", "--format", "{{.Names}}"],
            capture_output=True, text=True, timeout=2, check=True,
        )
    except (OSError, subprocess.SubprocessError):
        return ""
    if _CONTAINER_NAME not in listed.stdout.splitlines():
        return ""
    return (
        f"\nContainer {_CONTAINER_NAME} may be from another running deployment or a previous run. "
        f"If it is a leftover, run `docker stop {_CONTAINER_NAME}`."
    )


def _remove_owned_container(container: str, timeout: float) -> None:
    try:
        removed = subprocess.run(
            ["docker", "rm", "-f", container], capture_output=True, text=True, timeout=timeout,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        logger.warning("Could not remove the owned LiveKit container: {}", exc)
        return
    if removed.returncode and "No such container" not in removed.stderr:
        logger.warning("Could not remove the owned LiveKit container: {}", removed.stderr.strip())


async def _signaling_port_open(port: int) -> bool:
    try:
        _, writer = await asyncio.open_connection("127.0.0.1", port)
    except OSError:
        return False
    writer.close()
    await writer.wait_closed()
    return True



# ── error builders ───────────────────────────────────────────────────────────


def _docker_missing() -> StartupError:
    lines = [
        "",
        _BANNER,
        "  Docker not found — refusing to start",
        _BANNER,
        "  The local LiveKit server runs in a Docker container, but the",
        "  `docker` command is not on PATH.",
        "",
        "  Install Docker Engine and ensure your user can run containers:",
        "    https://docs.docker.com/engine/install/",
        _BANNER,
    ]
    return StartupError("\n".join(lines))


def _docker_exited_early(rc: int | None, output: str) -> StartupError:
    lines = [
        "",
        _BANNER,
        "  LiveKit container failed to start",
        _BANNER,
        f"  Exit code : {rc}",
        "",
        "  docker output (verbatim, first %d bytes):" % _OUTPUT_CAPTURE_BYTES,
        _indent(output),
        _BANNER,
    ]
    return StartupError("\n".join(lines))


def _docker_ready_timeout(timeout: float, port: int, output: str) -> StartupError:
    lines = [
        "",
        _BANNER,
        "  LiveKit container did not become ready in time",
        _BANNER,
        f"  Port    : {port}",
        f"  Timeout : {timeout:.0f}s",
        "",
        "  If the image is not cached yet, the pull may still be in flight;",
        f"  run `docker pull {_LIVEKIT_IMAGE}` and retry.",
        "",
        "  docker output so far (verbatim):",
        _indent(output),
        _BANNER,
    ]
    return StartupError("\n".join(lines))


def _indent(text: str, prefix: str = "    ") -> str:
    if not text:
        return f"{prefix}(no output)"
    return "\n".join(f"{prefix}{line}" for line in text.splitlines())
