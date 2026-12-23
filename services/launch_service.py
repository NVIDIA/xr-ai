# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Prepare a private service environment, then replace this process with its console script."""

from __future__ import annotations

import contextlib
import ctypes
import fcntl
import hashlib
import os
import signal
import subprocess
import sys
import time
from collections.abc import Sequence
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
    """Own uv and its build processes until the selected environment is usable."""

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

    def _uv(self, policy: Path, cwd: Path, args: list[str], env: dict[str, str]) -> None:
        self._check()
        label = cwd.relative_to(_ROOT) if cwd.is_relative_to(_ROOT) else cwd
        _set_child_subreaper(True)
        child = subprocess.Popen(
            ["uv", "--config-file", str(policy), *args],
            cwd=cwd,
            env=env,
            start_new_session=True,
        )
        try:
            while self.signum is None:
                if os.waitid(os.P_PID, child.pid, os.WEXITED | os.WNOHANG | os.WNOWAIT) is not None:
                    break
                time.sleep(0.05)
            if self.signum is not None:
                print(f"Stopping uv {args[0]} for {label}", file=sys.stderr, flush=True)
                self._check()
            result = child.wait()
        finally:
            if child.returncode is None:
                _stop_sync(child)
        self._check()
        if result:
            print(f"uv {args[0]} failed for {label} (exit {result})", file=sys.stderr)
            raise SystemExit(result if result > 0 else 128 - result)

    def sync(self, project: Path) -> Path:
        venv = project / ".venv"
        action = "Checking" if (venv / "bin/python").exists() else "Preparing"
        print(f"{action} checkout environment for {project.relative_to(_ROOT)} with uv", file=sys.stderr, flush=True)
        self._uv(
            _ROOT / "uv.toml",
            project,
            ["sync", "--project", str(project)],
            self.env | {"UV_PROJECT_ENVIRONMENT": str(venv)},
        )
        return venv

    def bundled(self, project: Path, command: str) -> Path:
        wheels = sorted((project / "wheels").glob("*.whl"))
        policy = project / "uv.toml"
        if not wheels or not policy.is_file():
            sys.exit(f"{command}: incomplete service bundle (missing wheels or uv.toml)")
        version = hashlib.sha256(policy.read_bytes())
        version.update(self.env.get("UV_PYTHON", "").encode())
        for wheel in wheels:
            version.update(wheel.name.encode())
            version.update(wheel.read_bytes())
        cache = Path(self.env.get("XDG_CACHE_HOME") or Path.home() / ".cache")
        if not cache.is_absolute():
            cache = Path.home() / ".cache"
        root = cache / "xr-ai" / project.name / version.hexdigest()
        root.mkdir(mode=0o700, parents=True, exist_ok=True)
        venv = root / "venv"
        executable = venv / "bin" / command
        with (root / "setup.lock").open("a") as lock:
            while True:
                self._check()
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    time.sleep(0.05)
            if (root / "ready").exists() and os.access(executable, os.X_OK) and (venv / "bin/python").exists():
                return venv
            print(f"Preparing {command} runtime in {venv}", file=sys.stderr, flush=True)
            self._uv(policy, root, ["venv", "--no-project", "--allow-existing", str(venv)], self.env)
            self._uv(
                policy, root, ["pip", "install", "--python", str(venv / "bin/python"), *map(str, wheels)], self.env
            )
            if not os.access(executable, os.X_OK):
                sys.exit(f"{command}: missing console command after provisioning: {executable}")
            (root / "ready").touch()
        return venv

    def execute(self, venv: Path, command: str, args: list[str], bins: Sequence[str] = ()) -> None:
        executable = venv / "bin" / command
        self.env["VIRTUAL_ENV"] = str(venv)
        self.env["PATH"] = os.pathsep.join([*bins, str(venv / "bin"), self.env.get("PATH", os.defpath)])
        # Linux preserves subreaper status across exec. The console command
        # should enter with its usual process semantics.
        _set_child_subreaper(False)
        self.execing = True
        self._check()
        os.execve(executable, [str(executable), *args], self.env)


if __name__ == "__main__":
    if sys.platform != "linux":
        sys.exit("XR-AI service commands require Linux.")
    project = Path(sys.argv[1]).resolve()
    command = sys.argv[2]
    try:
        runtime = _Runtime()
        venv = runtime.sync(project) if (project / "pyproject.toml").is_file() else runtime.bundled(project, command)
        runtime.execute(venv, command, sys.argv[3:])
    except OSError as error:
        sys.exit(f"{command}: {error}")
