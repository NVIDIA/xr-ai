# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Prepare the checkout service's environment and exec its console command."""

from __future__ import annotations

import contextlib
import ctypes
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
_PR_SET_CHILD_SUBREAPER = 36


def _set_child_subreaper(enabled: bool) -> None:
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(_PR_SET_CHILD_SUBREAPER, int(enabled), 0, 0, 0) != 0:
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error))


def _stop_sync(child: subprocess.Popen) -> None:
    # Keep the leader unreaped until escalation so the group ID cannot be reused.
    with contextlib.suppress(ProcessLookupError):
        os.killpg(child.pid, signal.SIGTERM)
    time.sleep(1)
    with contextlib.suppress(ProcessLookupError):
        os.killpg(child.pid, signal.SIGKILL)
    child.wait()

    # Orphaned build processes are reparented here. Restrict reaping
    # to the process group this sync created.
    with contextlib.suppress(ChildProcessError):
        while True:
            os.waitpid(-child.pid, 0)


class _Runtime:
    def __init__(self) -> None:
        self.env = os.environ.copy()
        for key in (
            "PYTHONHOME",
            "PYTHONPATH",
            "VIRTUAL_ENV",
            "UV_PROJECT_ENVIRONMENT",
            "UV_WORKING_DIR",
            "UV_NO_CONFIG",
        ):
            self.env.pop(key, None)
        self.signum: int | None = None
        self.execing = False
        for sig in (signal.SIGINT, signal.SIGTERM):
            signal.signal(sig, self._interrupt)

    def _interrupt(self, signum: int, _frame: object) -> None:
        # Defer cancellation during Popen until we own a handle to the child.
        if self.signum is None:
            self.signum = signum
        if self.execing:
            self._check()

    def _check(self) -> None:
        if self.signum is not None:
            raise SystemExit(128 + self.signum)

    def sync(self, project: Path) -> Path:
        self._check()
        uv = shutil.which("uv", path=self.env.get("PATH", os.defpath))
        if uv is None:
            raise FileNotFoundError("uv was not found on PATH")
        venv = project / ".venv"
        label = project.relative_to(_ROOT)
        action = "Checking" if (venv / "bin/python").exists() else "Preparing"
        print(f"{action} checkout environment for {label} with uv", file=sys.stderr, flush=True)
        _set_child_subreaper(True)
        child = subprocess.Popen(
            [
                os.path.abspath(uv), "--config-file", str(_ROOT / "uv.toml"),
                "sync", "--inexact", "--project", str(project),
            ],
            cwd=project,
            env=self.env | {"UV_PROJECT_ENVIRONMENT": str(venv)},
            start_new_session=True,
        )
        try:
            while self.signum is None:
                status = os.waitid(os.P_PID, child.pid, os.WEXITED | os.WNOHANG | os.WNOWAIT)
                if status is not None:
                    # Reap immediately only on success. Failed builds can
                    # leave workers in the group after uv has exited.
                    if status.si_code == os.CLD_EXITED and status.si_status == 0 and self.signum is None:
                        child.wait()
                    break
                time.sleep(0.05)
            if self.signum is not None:
                print(f"Stopping uv sync for {label}", file=sys.stderr, flush=True)
                self._check()
        finally:
            if child.returncode is None:
                _stop_sync(child)
        self._check()
        result = child.returncode
        if result:
            print(f"uv sync failed for {label} (exit {result})", file=sys.stderr)
            raise SystemExit(result if result > 0 else 128 - result)
        return venv

    def execute(self, venv: Path, command: str, args: list[str]) -> None:
        executable = venv / "bin" / command
        self.env["VIRTUAL_ENV"] = str(venv)
        self.env["PATH"] = os.pathsep.join([str(venv / "bin"), self.env.get("PATH", os.defpath)])
        # Linux preserves subreaper status across exec. The console command
        # should enter with its usual process semantics.
        _set_child_subreaper(False)
        self.execing = True
        self._check()
        os.execve(executable, [str(executable), *args], self.env)


if __name__ == "__main__":
    if sys.platform != "linux":
        sys.exit("XR-AI checkout service commands require Linux.")
    project = Path(sys.argv[1]).resolve()
    command = sys.argv[2]
    try:
        runtime = _Runtime()
        venv = runtime.sync(project)
        runtime.execute(venv, command, sys.argv[3:])
    except OSError as error:
        raise SystemExit(f"{command}: {error}") from error
