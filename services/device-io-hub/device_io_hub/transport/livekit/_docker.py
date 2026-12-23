# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
LiveKit server Docker lifecycle.

Runs Docker in the foreground and records the new container's ID to scope
shutdown to the container started by this invocation.

Failure surfaces
----------------
We surface the operator-fixable failure modes as :class:`StartupError`
so the entry point prints the banner and exits cleanly:

* ``docker`` not on PATH (``FileNotFoundError`` from ``exec``).
* ``docker run`` exits before the LiveKit port opens — its verbatim
  stdout/stderr is captured and embedded in the banner. Most common
  causes are the daemon not running, the user not in the ``docker``
  group, or an image-pull failure; the docker output names which.
* ``docker run`` is alive but the port never opens within the timeout
  — also surfaced as :class:`StartupError` with whatever output was
  captured up to that point.
"""
from __future__ import annotations

import asyncio
import atexit
import contextlib
import os
import re
import subprocess
import tempfile
from collections import deque
from pathlib import Path
from uuid import uuid4

from loguru import logger

from device_io_hub._errors import StartupError

from .config import LiveKitConnectorConfig

_LIVEKIT_YAML = """\
port: {lk_port_ws}
rtc:
  tcp_port: {lk_port_tcp}
  udp_port: {lk_port_udp}
  use_external_ip: {lk_use_external_ip}
  skip_external_ip_validation: {lk_skip_external_ip_validation}
keys:
  {api_key}: {api_secret}
logging:
  json: false
  level: info
room:
  auto_create: true
"""

_STOP_TIMEOUT = 5.0          # seconds to wait for graceful SIGTERM before SIGKILL
_READY_TIMEOUT = 30.0         # seconds to wait for the LiveKit port to open
_OUTPUT_CAPTURE_BYTES = 4096  # how much subprocess output to retain for diagnostics
_BANNER = "━" * 56

_CONTAINER_NAME = "xr-ai-livekit-server"
_LIVEKIT_IMAGE = "livekit/livekit-server:v1.13.5"


def _render_livekit_config(cfg: LiveKitConnectorConfig) -> str:
    return _LIVEKIT_YAML.format(
        lk_port_ws=cfg.lk_port_ws,
        lk_port_tcp=cfg.lk_port_tcp,
        lk_port_udp=cfg.lk_port_udp,
        lk_use_external_ip=str(cfg.lk_use_external_ip).lower(),
        lk_skip_external_ip_validation=str(
            cfg.lk_skip_external_ip_validation
        ).lower(),
        api_key=cfg.api_key,
        api_secret=cfg.api_secret,
    )


def _write_livekit_config(path: Path, cfg: LiveKitConnectorConfig) -> None:
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as cfg_file:
        cfg_file.write(_render_livekit_config(cfg))


class LiveKitDocker:
    def __init__(self, cfg: LiveKitConnectorConfig) -> None:
        self._cfg    = cfg
        self._owner_label: str | None = None
        self._tmpdir: tempfile.TemporaryDirectory | None = None
        self._proc:   asyncio.subprocess.Process | None  = None
        self._output: deque[bytes] = deque()
        self._output_size: int = 0
        self._log_task: asyncio.Task | None = None

    async def start(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory(prefix="xr_livekit_")
        self._owner_label = f"xr-ai.livekit.owner={uuid4().hex}"
        cfg_path = Path(self._tmpdir.name) / "livekit.yaml"
        _write_livekit_config(cfg_path, self._cfg)

        logger.info("Starting LiveKit container (port {})…", self._cfg.lk_port_ws)
        cancelled = False
        try:
            spawn = asyncio.create_task(asyncio.create_subprocess_exec(
                "docker", "run", "--rm",
                "--name", _CONTAINER_NAME,
                "--label", self._owner_label,
                "--cidfile", str(cfg_path.with_name("container.cid")),
                "--network", "host",
                "-v", f"{cfg_path}:/etc/livekit.yaml:ro",
                _LIVEKIT_IMAGE,
                "--config", "/etc/livekit.yaml",
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.STDOUT,
            ))
            try:
                self._proc = await asyncio.shield(spawn)
            except asyncio.CancelledError:
                # The Docker command can start a container before asyncio
                # hands back its process. Retain ownership through startup.
                self._proc = await spawn
                cancelled = True
        except FileNotFoundError:
            self._cleanup_tmpdir()
            raise _docker_missing() from None

        # Belt-and-suspenders: kill the container if Python exits without stop().
        atexit.register(self._atexit_kill)

        self._log_task = asyncio.create_task(self._drain_logs(self._proc), name="livekit-logs")
        if cancelled:
            raise asyncio.CancelledError
        await self._wait_ready(self._cfg.lk_port_ws)
        logger.info(
            "LiveKit container ready on port {}  pid={}",
            self._cfg.lk_port_ws, self._proc.pid,
        )

    async def _wait_for_exit(self) -> None:
        if self._proc is None:
            raise RuntimeError("LiveKit container was not started")
        status = await self._proc.wait()
        raise RuntimeError(f"LiveKit container exited unexpectedly (status {status})")

    async def stop(self) -> None:
        if self._proc is not None:
            try:
                await self._stop_owned(self._proc)
            finally:
                await self._cancel_log_task()
        # Keep the CID file and atexit fallback if removal failed.
        self._proc = None
        atexit.unregister(self._atexit_kill)
        self._cleanup_tmpdir()

    async def _stop_owned(self, proc: asyncio.subprocess.Process) -> None:
        container_id = self._owned_id()
        if container_id is not None and proc.returncode is None:
            logger.info("Stopping LiveKit container (pid={})…", proc.pid)
            try:
                await asyncio.to_thread(
                    subprocess.run,
                    ["docker", "stop", "--time", str(int(_STOP_TIMEOUT)), container_id],
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                    timeout=_STOP_TIMEOUT + 2, check=True,
                )
                await asyncio.wait_for(proc.wait(), timeout=2.0)
            except (subprocess.SubprocessError, TimeoutError, OSError):
                logger.warning("Docker stop failed; cleaning up the LiveKit client and owned container")
            else:
                return

        if proc.returncode is None:
            with contextlib.suppress(ProcessLookupError):
                proc.kill()
        await asyncio.wait_for(proc.wait(), timeout=1.0)
        # Creation may have written the ID after the initial check. The
        # attached client exiting does not prove the container stopped.
        container_id = self._owned_id()
        if container_id is None and self._owner_label is not None:
            container_id = await self._recover_id()
        if container_id is None:
            return
        for attempt in range(2):
            try:
                await asyncio.to_thread(
                    subprocess.run, ["docker", "rm", "-f", container_id],
                    stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True,
                    timeout=2.0, check=True,
                )
                return
            except (subprocess.SubprocessError, OSError) as exc:
                # --rm may have already removed the container.
                if isinstance(exc, subprocess.CalledProcessError) and "No such container" in (exc.stderr or ""):
                    return
                if attempt:
                    raise RuntimeError(f"Could not remove owned LiveKit container {container_id}") from exc
                logger.warning("Retrying removal of LiveKit container {}: {}", container_id, exc)

    async def _recover_id(self) -> str | None:
        # The daemon can commit creation before the attached CLI writes the
        # CID file. Only this launch's label identifies that pending request.
        assert self._tmpdir is not None
        for attempt in range(2):
            if attempt:
                await asyncio.sleep(0.5)
            result = await asyncio.to_thread(
                subprocess.run,
                ["docker", "container", "ls", "--all", "--quiet", "--no-trunc",
                 "--filter", f"label={self._owner_label}"],
                capture_output=True, text=True, timeout=2, check=True,
            )
            value = result.stdout.strip()
            if value:
                if not re.fullmatch(r"[0-9a-f]{64}", value):
                    raise RuntimeError(f"Invalid LiveKit container identity for {self._owner_label}")
                # Retain the ID for another stop attempt if removal fails.
                (Path(self._tmpdir.name) / "container.cid").write_text(value)
                return value
        return None

    def _owned_id(self) -> str | None:
        if self._tmpdir is None:
            return None
        try:
            value = (Path(self._tmpdir.name) / "container.cid").read_bytes().strip()
        except FileNotFoundError:
            return None
        except OSError as exc:
            logger.warning("Could not read the LiveKit container ID: {}", exc)
            return None
        if re.fullmatch(rb"[0-9a-f]{64}", value) is not None:
            return value.decode("ascii")
        return None

    # ── internals ─────────────────────────────────────────────────────────────

    async def _drain_logs(self, proc: asyncio.subprocess.Process) -> None:
        """
        Forward container output to the Python logger and retain the last
        ``_OUTPUT_CAPTURE_BYTES`` for diagnostics if startup fails.
        """
        if proc.stdout is None:
            return
        try:
            async for line in proc.stdout:
                self._output.append(line[-_OUTPUT_CAPTURE_BYTES:])
                self._output_size += len(self._output[-1])
                while self._output_size - len(self._output[0]) >= _OUTPUT_CAPTURE_BYTES:
                    self._output_size -= len(self._output.popleft())
                logger.debug("[livekit] {}", line.decode(errors="replace").rstrip())
        except asyncio.CancelledError:
            raise
        except Exception:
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
                raise _docker_exited_early(self._proc.returncode, self._captured())
            if self._owned_id() is not None:
                with contextlib.suppress(OSError):
                    _, writer = await asyncio.open_connection("127.0.0.1", port)
                    writer.close()
                    await writer.wait_closed()
                    return
            if loop.time() >= deadline:
                raise _docker_ready_timeout(_READY_TIMEOUT, port, self._captured())
            await asyncio.sleep(0.5)

    def _captured(self) -> str:
        if not self._output:
            return "(no output captured)"
        text = b"".join(self._output)[-_OUTPUT_CAPTURE_BYTES:].decode("utf-8", errors="replace").rstrip()
        return text or "(empty output)"

    async def _cancel_log_task(self) -> None:
        """Cancel and await the log drainer task so no output lines are leaked."""
        task = self._log_task
        self._log_task = None
        if task is None:
            return
        if not task.done():
            task.cancel()
        try:
            await task
        # We just cancelled; CancelledError is the success path and any other
        # drainer error is moot now that the container is gone.
        except (asyncio.CancelledError, Exception):
            pass

    def _cleanup_tmpdir(self) -> None:
        if self._tmpdir:
            self._tmpdir.cleanup()
            self._tmpdir = None

    def _atexit_kill(self) -> None:
        """Last-resort synchronous stop registered with atexit."""
        container_id = self._owned_id()
        if container_id is None:
            return
        subprocess.run(
            ["docker", "stop", "--time", "5", container_id],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=7.0,
        )


# ── error builders ───────────────────────────────────────────────────────────


def _docker_missing() -> StartupError:
    lines = [
        "",
        _BANNER,
        "  Docker not found — refusing to start",
        _BANNER,
        "  The LiveKit transport runs inside a Docker container, but the",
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
        f"  Container : {_CONTAINER_NAME}",
        "",
        "  docker output (verbatim, last %d bytes):" % _OUTPUT_CAPTURE_BYTES,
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
