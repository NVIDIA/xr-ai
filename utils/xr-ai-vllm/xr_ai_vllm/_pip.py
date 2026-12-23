# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Foreground lifecycle for the pip-installed vLLM CLI."""
from __future__ import annotations

import contextlib
import ctypes
import logging
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

from . import _lifecycle

log = logging.getLogger(__name__)


_STOP_TIMEOUT = 5.0


@contextlib.contextmanager
def _adopt_workers():
    """On Linux, reap engine workers even when the CLI exits before them."""
    if sys.platform != "linux":
        yield
        return
    libc = ctypes.CDLL(None, use_errno=True)
    previous = ctypes.c_int()
    get_subreaper, set_subreaper = 37, 36
    if libc.prctl(get_subreaper, ctypes.byref(previous), 0, 0, 0) or libc.prctl(set_subreaper, 1, 0, 0, 0):
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error))
    try:
        yield
    finally:
        if not previous.value and libc.prctl(set_subreaper, 0, 0, 0, 0):
            error = ctypes.get_errno()
            raise OSError(error, os.strerror(error))


def _engine_running(proc: subprocess.Popen) -> bool:
    if proc.poll() is None:
        return True
    # Only reap adopted children of this service's own vLLM group. Popen
    # must have collected its leader first to preserve the CLI exit code.
    while True:
        try:
            pid, _ = os.waitpid(-proc.pid, os.WNOHANG)
        except ChildProcessError:
            return False
        if pid == 0:
            return True


def _stop_child(proc: subprocess.Popen) -> None:
    for sig, timeout in ((signal.SIGTERM, _STOP_TIMEOUT), (signal.SIGKILL, 2.0)):
        if not _engine_running(proc):
            return
        with contextlib.suppress(ProcessLookupError):
            os.killpg(proc.pid, sig)
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if not _engine_running(proc):
                return
            time.sleep(0.02)
    if _engine_running(proc):
        raise RuntimeError(f"vLLM process group {proc.pid} did not stop")


def run(
    *,
    log_prefix: str,
    vllm_argv: list[str],
    host: str,
    port: int,
    ready_file: Path | None,
) -> None:
    health_url = _lifecycle.health_url(host, port)
    # Invoking this service by absolute path selects its interpreter but
    # leaves the application's PATH in place. Use the runtime's own CLI.
    if vllm_argv[0] == "vllm":
        vllm_argv = [str(Path(sys.executable).with_name("vllm")), *vllm_argv[1:]]
    executable = vllm_argv[0]
    with _lifecycle.shutdown_signals() as shutdown, _adopt_workers():
        _lifecycle.require_free_port(host, port)
        shutdown.check()
        print(
            f"[{log_prefix}] Launching vLLM (pip)  http://{host}:{port}/v1",
            flush=True,
        )
        try:
            proc = subprocess.Popen(vllm_argv, start_new_session=True)
        except OSError as exc:
            log.error(
                "could not start pip vLLM executable %s for %s: %s",
                executable,
                health_url,
                exc,
            )
            raise

        try:
            try:
                _lifecycle.wait_until_healthy(
                    health_url,
                    is_alive=lambda: proc.poll() is None,
                    shutdown=shutdown,
                )
            except _lifecycle.BackendExited:
                log.error(
                    "pip vLLM executable %s exited before readiness at %s (rc=%s)",
                    executable,
                    health_url,
                    proc.poll(),
                )
                raise

            shutdown.check()
            log.info("Ready  →  http://localhost:%d/v1", port)
            with _lifecycle.ready_marker(ready_file):
                while proc.poll() is None:
                    shutdown.wait(0.2)
                shutdown.check()
                if proc.returncode:
                    raise SystemExit(proc.returncode)
        finally:
            _stop_child(proc)
