# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Stack launcher with per-process readiness files.

Design
------
Every launchable sub-project is self-describing: it exposes an entry-point
command and accepts an explicitly configured ``--config <path>.yaml`` when
needed and ``--ready-file <path>`` (injected by the launcher).

The stack is declared as a sequence of ``Process`` or ``Parallel`` items:

* ``Process`` — started alone; the launcher waits for it to signal ready
  before moving on.
* ``Parallel([p1, p2, ...])`` — all processes in the group are started at
  once; the launcher waits for *every* member to signal ready before the
  next item in the sequence begins.

For each process the launcher:

  1. Resolves the project directory and YAML config from the sample root.
  2. Spawns ``uv run --project <dir> <command> --config <yaml> --ready-file <f>``.
  3. Waits for the process to create *<f>* (the ready file), printing a
     progress line every five seconds so slow starts remain visible.
  4. Once all processes are ready, monitors them: any exit triggers a
     graceful shutdown of the rest.

Each process is responsible for creating its own ready file at the moment it
is fully initialized and able to serve requests — after model warm-up, after
the IPC socket connects, after the HTTP server starts listening, etc.
"""
from __future__ import annotations

import glob
import json
import logging
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Iterator, Sequence, Union

from ._credentials import load_credentials
from ._failure import FailureContext, emit_failure_summary, failure_exit_status
from ._health import stack_health

_READY_INTERVAL = 5.0   # seconds between progress lines
_STOP_TIMEOUT   = 20.0  # seconds before SIGKILL during shutdown
_KILL_TIMEOUT = 5.0
_OUTPUT_DRAIN_TIMEOUT = 1.0
_PROCESS_GROUP_OWNER_ENV = "_XR_AI_LAUNCHER_PROCESS_GROUP_OWNER"
_READY_PROCESS_MAY_EXIT_ENV = "_XR_AI_LAUNCHER_READY_PROCESS_MAY_EXIT"
_LOCAL_LIVEKIT_LOCK = Path("/tmp/xr-ai-sample-livekit.lock")
_STOCK_LIVEKIT_SIGNALING, _STOCK_LIVEKIT_HTTPS = 7880, 7883

# Launcher logging uses the standard library, so this module uses
# ``logging.getLogger`` rather than loguru. The orchestrator's
# ``setup_logging()`` installs an InterceptHandler that routes these
# stdlib records into loguru, so output ends up in the same sinks as
# the rest of the stack.
log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Process:
    """Declare one process in a launcher-managed stack."""

    name:                str
    """Label used in launcher output and readiness diagnostics."""

    project:             str | Path
    """uv project path, relative to the sample root or absolute."""

    command:             str
    """Entry-point command to run inside the project's environment."""

    config:              str | Path | None = None
    """Optional YAML path, relative to the sample root or absolute.

    The launcher passes the resolved path to the process as ``--config``.
    """

    gpu:                 str | None = None
    """Optional ``CUDA_VISIBLE_DEVICES`` value, such as ``"0"`` or ``"0,1"``."""

    launch_mode:         str = "own"
    """Spawn and shutdown behavior.

    ``own`` starts the process and stops it with the stack. ``persist`` starts
    it but leaves it running at shutdown once it has signaled readiness,
    including when another process fails during startup. ``reuse`` assumes
    the process is already running and neither starts nor stops it.
    """

    port:                int | None = None
    """Optional service port metadata.

    The launcher stores but does not inspect this value or stop persistent
    services by port.
    """

    quiet_native_output: bool = False
    """Route unformatted native output to DEBUG instead of the terminal.

    Use this for processes that interleave native C/C++ output with Python
    loguru records. All output remains available in the per-process log file.
    """
    environment: dict[str, str] = field(default_factory=dict, hash=False, repr=False)
    """Overrides for this child process environment."""


@dataclass(frozen=True)
class Parallel:
    """
    A group of processes that start simultaneously.

    The launcher spawns every member at once and waits for *all* of them to
    signal readiness before advancing to the next item in the stack sequence.
    Every launched child remains monitored until the whole stack is ready.
    An unexpected exit during that interval stops owned processes and
    persistent processes that have not signaled readiness. A successful
    ``persist`` process may exit after readiness only when
    ``run_stack(..., exit_after_ready=True)`` permits bootstrap wrappers to
    outlive the launcher.

    Example::

        Parallel([
            Process("stt", "../../services/stt-server", "stt_server"),
            Process("tts", "../../services/pocket-tts",  "pocket_tts_server"),
        ])
    """
    processes: tuple[Process, ...]
    """Processes started together before the launcher advances."""

    def __init__(self, processes: Sequence[Process]) -> None:
        object.__setattr__(self, "processes", tuple(processes))


# ── subprocess helpers ─────────────────────────────────────────────────────────

# Subprocess Python loguru lines start with the format set in
# xr_ai_logging.setup_logging: "HH:mm:ss.SSS LEVEL    name message".
# Used to distinguish loguru-formatted Python output (terminal-visible) from
# untimed C-level native output (file-only) when ``quiet_native_output`` is set.
_LOGURU_TIME_RE = re.compile(r"^\d{2}:\d{2}:\d{2}\.\d{3}\s")


def _forward(stream, prefix: str, *, quiet_native: bool = False) -> None:
    """Drain *stream* line-by-line, printing each with *prefix*.

    When *quiet_native* is True, lines that don't carry a loguru-style
    ``HH:MM:SS.SSS`` prefix are routed through stdlib ``logging`` at DEBUG
    instead of printed. Those records reach the orchestrator's loguru file
    sink (DEBUG) but not its stderr sink (INFO), keeping the terminal clean
    of native C-level chatter while preserving full output in the log file.
    """
    for raw in stream:
        line = raw.decode(errors='replace').rstrip()
        formatted = f"{prefix} {line}"
        if quiet_native and not _LOGURU_TIME_RE.match(line):
            log.debug(formatted)
        else:
            print(formatted, flush=True)


# Dedup key for the LD_LIBRARY_PATH cuDNN warning — the dropped dirs are the
# same for every spawned process, so warn once per unique set rather than once
# per process.
_warned_cudnn_ld: set[str] = set()


def _strip_conflicting_cudnn(ld_library_path: str | None) -> tuple[str | None, list[str]]:
    """Drop ``LD_LIBRARY_PATH`` entries that ship their own ``libcudnn``.

    Each sub-project's venv installs (via the ``nvidia-cudnn-cu12`` wheel that
    PyTorch pulls in) the exact cuDNN that its PyTorch was compiled against.
    When the host exports an ``LD_LIBRARY_PATH`` pointing at a *different*
    system cuDNN, the dynamic loader finds the system copy first and PyTorch
    aborts at import with, e.g.::

        RuntimeError: cuDNN version incompatibility: PyTorch was compiled
        against (9, 20, 0) but found runtime version (9, 13, 1) ...

    Removing only the directories that actually contain a ``libcudnn.so*``
    lets the venv-bundled cuDNN win while leaving every unrelated entry (CUDA
    toolkit, driver libs, application libraries) on the path untouched.

    Returns the cleaned value (``None`` when nothing remains, so the caller
    drops the variable entirely) and the list of removed directories.
    """
    if not ld_library_path:
        return ld_library_path, []

    kept: list[str] = []
    dropped: list[str] = []
    for entry in ld_library_path.split(os.pathsep):
        # An empty entry means "current directory" — never a cuDNN dir; keep it.
        if entry and glob.glob(os.path.join(entry, "libcudnn.so*")):
            dropped.append(entry)
        else:
            kept.append(entry)

    if not dropped:
        return ld_library_path, []
    return (os.pathsep.join(kept) if kept else None), dropped


def _project_command(project: Path, command: str, *, module: str | None = None) -> list[str]:
    if shutil.which("uv"):
        # --quiet drops "Installed/Uninstalled N package" pre-run chatter.
        return ["uv", "run", "--quiet", "--project", str(project), command]
    return [sys.executable, "-m", module or command]


def _child_environment(proc: Process) -> dict[str, str]:
    env = os.environ.copy()
    for name in (
        "VIRTUAL_ENV",
        "XR_AI_CLOUDXR_EXTERNAL_WEB_SIGNALING",
        "_XR_AI_PREPARED_DEV_TLS",
    ):
        env.pop(name, None)
    env.update(proc.environment)
    if proc.command in {"device_io_hub", "livekit_server"}:
        env.pop("LIVEKIT_API_KEY", None)
        env.pop("LIVEKIT_API_SECRET", None)
    return env


def _spawn(
    proc: Process,
    base: Path,
    ready_file: Path,
    *,
    ready_process_may_exit: bool = False,
    failure_contexts: dict[str, FailureContext] | None = None,
    output_readers: dict[str, tuple[threading.Thread, ...]] | None = None,
) -> subprocess.Popen:
    project = (base / proc.project).resolve()

    cmd = _project_command(project, proc.command)

    config_path = (base / proc.config).resolve() if proc.config is not None else None
    if config_path is not None:
        cmd += ["--config", str(config_path)]
    cmd += ["--ready-file", str(ready_file)]
    failure_context = FailureContext(
        service=proc.name,
        command=tuple(cmd),
        project_path=project,
        config_path=config_path,
    )

    env = _child_environment(proc)
    # The child can record this launcher's dedicated session without creating
    # a nested session that would escape _shutdown's SIGKILL escalation.
    env[_PROCESS_GROUP_OWNER_ENV] = proc.command
    env.pop(_READY_PROCESS_MAY_EXIT_ENV, None)
    if ready_process_may_exit:
        env[_READY_PROCESS_MAY_EXIT_ENV] = "1"
    if proc.gpu is not None:
        env["CUDA_VISIBLE_DEVICES"] = proc.gpu

    # Keep a host system cuDNN on LD_LIBRARY_PATH from shadowing the
    # venv-bundled cuDNN each project's PyTorch was compiled against — without
    # this, GPU services (e.g. the NeMo STT server) abort at torch import with
    # a "cuDNN version incompatibility" RuntimeError.
    cleaned, dropped = _strip_conflicting_cudnn(env.get("LD_LIBRARY_PATH"))
    if dropped:
        if cleaned is None:
            env.pop("LD_LIBRARY_PATH", None)
        else:
            env["LD_LIBRARY_PATH"] = cleaned
        key = os.pathsep.join(dropped)
        if key not in _warned_cudnn_ld:
            _warned_cudnn_ld.add(key)
            log.warning(
                "Removed cuDNN dir(s) from LD_LIBRARY_PATH so the venv-bundled "
                "cuDNN (which PyTorch was compiled against) is used instead: %s",
                key,
            )

    # start_new_session=True puts uv + its children (e.g. device_io_hub) in a
    # new process group.  _shutdown then kills the whole group so grandchild
    # processes don't survive as orphans when uv exits without forwarding signals.
    try:
        p = subprocess.Popen(
            cmd,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            start_new_session=True,
        )
    except Exception as exc:
        _emit_failure_summary(failure_context, "spawn", error=exc)
        raise
    if failure_contexts is not None:
        failure_contexts[proc.name] = failure_context
    prefix = f"[{proc.name}]"
    readers: list[threading.Thread] = []
    for stream in (p.stdout, p.stderr):
        reader = threading.Thread(
            target=_forward,
            args=(stream, prefix),
            kwargs={"quiet_native": proc.quiet_native_output},
            daemon=True,
        )
        reader.start()
        readers.append(reader)
    if output_readers is not None:
        output_readers[proc.name] = tuple(readers)
    return p


def _drain_output_readers(
    readers: Sequence[threading.Thread],
    timeout: float = _OUTPUT_DRAIN_TIMEOUT,
) -> None:
    """Give a terminated child's output readers one shared deadline to finish."""
    deadline = time.monotonic() + timeout
    for reader in readers:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return
        try:
            reader.join(remaining)
        except (Exception, KeyboardInterrupt):
            try:
                log.debug("Output reader drain failed", exc_info=True)
            except (Exception, KeyboardInterrupt):
                pass


# ── readiness wait ─────────────────────────────────────────────────────────────

class _Cancellation:
    def __init__(self) -> None:
        self.signum: int | None = None

    def _request(self, signum, _frame) -> None:
        # Event methods take non-reentrant locks; cleanup clears readiness.
        # Do not interrupt Popen before its handle is registered for cleanup.
        if self.signum is None:
            self.signum = signum

    def check(self) -> None:
        if self.signum is not None:
            raise SystemExit(128 + self.signum)

    def __enter__(self):
        signals = (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)
        self._original = {sig: signal.getsignal(sig) for sig in signals}
        if self._original[signal.SIGHUP] == signal.SIG_IGN:
            # Preserve the disposition set by nohup or an ignoring parent.
            del self._original[signal.SIGHUP]
        for sig in self._original:
            signal.signal(sig, self._request)
        return self

    def __exit__(self, *_exc) -> None:
        for sig, handler in self._original.items():
            signal.signal(sig, handler)


class _ReadinessFailure(SystemExit):
    def __init__(self, name: str, returncode: int) -> None:
        super().__init__(failure_exit_status(returncode))
        self.name = name
        self.returncode = returncode


def _check_startup_processes(
    launched: dict[str, subprocess.Popen],
    ready_dir: Path,
    allowed_exits: set[str],
) -> None:
    for name, proc in launched.items():
        rc = proc.poll()
        if rc is None:
            continue
        ready = (ready_dir / f"{name}.ready").exists()
        if rc == 0 and name in allowed_exits and ready:
            continue
        if ready:
            reason = "after signaling ready during startup"
        elif name in allowed_exits:
            reason = "with no ready file present"
        else:
            reason = "before signaling ready"
        log.error("[%s] exited (rc=%s) %s", name, rc, reason)
        raise _ReadinessFailure(name, rc)


def _wait_ready(
    name: str,
    ready_file: Path,
    proc: subprocess.Popen,
    cancellation: _Cancellation | None = None,
    *,
    ready_processes_may_exit: set[str],
    launched: dict[str, subprocess.Popen],
) -> None:
    """Wait for one child while supervising every child launched so far."""
    _wait_ready_parallel(
        [(name, ready_file, proc)], cancellation,
        ready_processes_may_exit=ready_processes_may_exit, launched=launched,
    )


_ReadyEntry = tuple[str, Path, subprocess.Popen]


def _wait_ready_parallel(
    group: list[_ReadyEntry],
    cancellation: _Cancellation | None = None,
    *,
    ready_processes_may_exit: set[str],
    launched: dict[str, subprocess.Popen],
) -> None:
    """Wait for the group while supervising every process launched so far."""
    ready: set[str] = set()
    t0 = time.monotonic()
    last_report = {name: -_READY_INTERVAL for name, _, _ in group}

    while len(ready) < len(group):
        if cancellation is not None:
            cancellation.check()
        _check_startup_processes(launched, group[0][1].parent, ready_processes_may_exit)
        elapsed = time.monotonic() - t0
        for name, ready_file, _proc in group:
            if name not in ready and ready_file.exists():
                ready.add(name)
                log.info("[%s] ready (%.0fs)", name, elapsed)

            if name not in ready and elapsed - last_report[name] >= _READY_INTERVAL:
                log.debug("[%s] waiting... (%.0fs)", name, elapsed)
                last_report[name] = elapsed

        if len(ready) < len(group):
            time.sleep(0.5)


# ── monitor + shutdown ─────────────────────────────────────────────────────────

def _monitor(
    procs: dict[str, subprocess.Popen],
    cancellation: _Cancellation,
) -> tuple[str, subprocess.Popen] | None:
    """Return the first exited process, or ``None`` after a shutdown signal."""
    while cancellation.signum is None:
        for name, p in procs.items():
            if p.poll() is not None:
                if cancellation.signum is not None:
                    return None
                log.warning("[%s] exited (rc=%s)", name, p.returncode)
                return name, p
        time.sleep(1.0)


def _killpg(p: subprocess.Popen, sig: int) -> None:
    """Send *sig* to the process group of *p* (covers uv + its children)."""
    try:
        os.killpg(os.getpgid(p.pid), sig)
    except (ProcessLookupError, OSError):
        pass


def _emit_failure_summary(
    context: FailureContext,
    phase: str,
    *,
    returncode: int | None = None,
    error: BaseException | None = None,
) -> None:
    """Keep summary failures and interruptions from replacing the child failure."""
    try:
        emit_failure_summary(
            context,
            phase,
            returncode=returncode,
            error=error,
        )
    except KeyboardInterrupt:
        pass
    except Exception:
        try:
            log.debug("Failure summary generation failed", exc_info=True)
        except (Exception, KeyboardInterrupt):
            pass


def _shutdown(
    procs: dict[str, subprocess.Popen],
    no_kill: set[str] | None = None,
) -> None:
    """Terminate all running processes; escalate to SIGKILL after the timeout.

    Processes whose names are in *no_kill* (launch_mode "persist" or "reuse")
    are left running — their underlying service outlives this launcher.
    """
    skip = no_kill or set()
    for name, p in procs.items():
        if name in skip:
            log.info("[%s] keeping alive (launch_mode=persist)", name)
            continue
        if p.poll() is None:
            log.info("[%s] stopping…", name)
            _killpg(p, signal.SIGTERM)

    deadline = time.monotonic() + _STOP_TIMEOUT
    for name, p in procs.items():
        if name in skip:
            continue
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        if p.poll() is None:
            try:
                p.wait(timeout=remaining)
            except (subprocess.TimeoutExpired, KeyboardInterrupt):
                break

    # Escalate every remaining child before waiting on any one of them.
    for name, p in procs.items():
        if name not in skip and p.poll() is None:
            log.warning("[%s] force-killing", name)
            _killpg(p, signal.SIGKILL)

    deadline = time.monotonic() + _KILL_TIMEOUT
    for name, p in procs.items():
        if name in skip or p.poll() is not None:
            continue
        try:
            p.wait(timeout=max(0.0, deadline - time.monotonic()))
        except KeyboardInterrupt:
            break
        except Exception as exc:
            # isolation boundary: a failed reap must not mask the stack failure or skip peers.
            log.warning(
                "[%s] wait() failed after SIGKILL: %s — process may be zombie",
                name, exc,
            )


# ── readiness banner ───────────────────────────────────────────────────────────

def _print_ready_banner(names: list[str]) -> None:
    """Loud, single-message banner so the ready milestone is visible at a glance.

    Style mirrors ``_print_log_dir_banner`` in xr_ai_logging — same width and
    dim-grey bar — so the run begins and ends with matching brackets in the
    user's terminal. ANSI is TTY-only; the file sink still has the loguru
    record from ``log.info`` above.
    """
    bar = "─" * 78
    is_tty = sys.stderr.isatty()
    on  = "\x1b[1;32m" if is_tty else ""   # bright green, bold
    dim = "\x1b[2m"    if is_tty else ""
    off = "\x1b[0m"    if is_tty else ""
    print(f"\n{dim}{bar}{off}",                  file=sys.stderr, flush=True)
    print(f"  {on}All processes ready{off}",     file=sys.stderr, flush=True)
    if names:
        print(f"  {dim}{', '.join(names)}{off}", file=sys.stderr, flush=True)
    print(f"{dim}{bar}{off}\n",                  file=sys.stderr, flush=True)


def _open_local_livekit_lock(path: Path) -> int:
    # In sticky /tmp, open an existing file without O_CREAT so other users
    # can take the same lock under Linux fs.protected_regular.
    flags = os.O_RDONLY | os.O_NOFOLLOW
    try:
        try:
            fd = os.open(path, flags | os.O_CREAT | os.O_EXCL, 0o644)
        except FileExistsError:
            return os.open(path, flags)
        with ExitStack() as on_failure:
            on_failure.callback(os.close, fd)
            # A restrictive umask must not block the next user.
            os.fchmod(fd, 0o644)
            on_failure.pop_all()
        return fd
    except PermissionError as exc:
        try:
            owner = f"UID {path.lstat().st_uid}"
        except OSError:
            owner = "unknown"
        raise SystemExit(
            f"Cannot open local LiveKit launch lock {path} (owner: {owner}): {exc.strerror}. "
            "Ask the owner to make the file readable."
        ) from None


@contextmanager
def _local_livekit_lock(owned: bool) -> Iterator[None]:
    if not owned:
        yield
        return

    import fcntl

    # Hold the lock through the port probe and the owned server's lifetime.
    with os.fdopen(_open_local_livekit_lock(_LOCAL_LIVEKIT_LOCK)) as lock:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(
                "A sample already holds the local LiveKit launch lock. "
                "Stop it with Ctrl-C and retry. "
                f"To find it, run: fuser -v {_LOCAL_LIVEKIT_LOCK}"
            ) from None

        yield


def _reuse_local_livekit() -> bool:
    try:
        connection = socket.create_connection(("127.0.0.1", _STOCK_LIVEKIT_SIGNALING), timeout=0.25)
    except OSError:
        return False
    connection.close()
    try:
        issuer = socket.create_connection(("127.0.0.1", _STOCK_LIVEKIT_HTTPS), timeout=0.25)
    except OSError:
        raise SystemExit(
            f"Found LiveKit signaling on 127.0.0.1:{_STOCK_LIVEKIT_SIGNALING} but no "
            f"stock token issuer on 127.0.0.1:{_STOCK_LIVEKIT_HTTPS}. "
            "If a leftover sample container owns port 7880, stop it with "
            "'docker stop xr-ai-livekit-server' and retry. For your own deployment, "
            "set livekit.launch_mode to reuse in the sample's services.toml and set "
            "lk_internal_url and lk_token_url in the hub YAML."
        ) from None
    issuer.close()
    log.info(
        "Reusing local LiveKit signaling on 127.0.0.1:%s and issuer on 127.0.0.1:%s",
        _STOCK_LIVEKIT_SIGNALING, _STOCK_LIVEKIT_HTTPS,
    )
    return True

def _require_reused_livekit_https(tls_paths: str) -> None:
    import ssl

    _, _, root_ca = json.loads(tls_paths)
    address = ("127.0.0.1", _STOCK_LIVEKIT_HTTPS)
    try:
        context = ssl.create_default_context(cafile=root_ca)
        context.minimum_version = ssl.TLSVersion.TLSv1_2
        with socket.create_connection(address, timeout=2) as connection:
            with context.wrap_socket(connection, server_hostname=address[0]):
                pass
    except OSError as exc:
        raise SystemExit(
            f"Reusing local LiveKit requires HTTPS on 127.0.0.1:{_STOCK_LIVEKIT_HTTPS} with the sample "
            f"development CA ({exc}). "
            "If another sample started this LiveKit before the development CA changed, stop that sample and retry. "
            "Otherwise configure local HTTPS, or set livekit.launch_mode to reuse in the sample's services.toml "
            "and point lk_internal_url and lk_token_url in the hub YAML at your server."
        ) from None
    log.info("Verified reused LiveKit HTTPS on 127.0.0.1:%s", _STOCK_LIVEKIT_HTTPS)


def _prepare_development_tls(base: Path, frontend: Process, cancellation: _Cancellation) -> dict[str, str]:
    command = _project_command((base / frontend.project).resolve(), frontend.command)
    if frontend.config is not None:
        command += ["--config", str((base / frontend.config).resolve())]
    command.append("--prepare-tls")
    paths = _run_preflight(
        command, frontend, cancellation, label="development TLS certificate",
        failure="Could not prepare development TLS via services/web-frontend",
    )
    return {"_XR_AI_PREPARED_DEV_TLS": paths} if paths else {}


def _prepare_livekit_tls(base: Path, livekit: Process, cancellation: _Cancellation) -> dict[str, str]:
    project = (base / livekit.project).resolve()
    command = _project_command(project, "check_hub_web_settings", module="xr_ai_dev_tls")
    paths = _run_preflight(
        [*command, "--prepare-tls"], livekit, cancellation, label="development TLS certificate",
        failure=f"Could not prepare development TLS via {project}",
    )
    return {"_XR_AI_PREPARED_DEV_TLS": paths}


def _sample_hub_web_port(
    base: Path, hub: Process, frontend: Process, cancellation: _Cancellation,
) -> int | None:
    project = (base / hub.project).resolve()
    command = _project_command(project, "check_hub_web_settings", module="xr_ai_dev_tls")
    hub_config = (base / hub.config).resolve()
    command += ["--config", str(hub_config)]
    if frontend.config is not None:
        command += ["--frontend-config", str((base / frontend.config).resolve())]
    frontend_yaml = (base / frontend.config).resolve() if frontend.config is not None else "the frontend defaults"
    log.info(
        "Checking DeviceIOHub web settings in %s for %s. First run installs the DeviceIOHub environment.",
        hub_config, frontend_yaml,
    )
    port = _run_preflight(
        command, hub, cancellation, label="hub web settings",
        failure=f"Could not check hub web settings via {project}",
    )
    return int(port) if port else None


def _sample_livekit_ports(
    base: Path, hub: Process | None, livekit: Process, cancellation: _Cancellation, *, development_tls: bool,
) -> dict[str, int]:
    project = (base / livekit.project).resolve()
    command = _project_command(project, livekit.command)
    command.append("--check-stack")
    if development_tls:
        command.append("--development-tls")
    if livekit.config is not None:
        command += ["--config", str((base / livekit.config).resolve())]
    if hub is not None and hub.config is not None:
        command += ["--hub-config", str((base / hub.config).resolve())]
    output = _run_preflight(
        command, livekit, cancellation, label="LiveKit settings",
        failure=f"Could not check sample LiveKit settings via {project}",
    )
    return json.loads(output)


def _run_preflight(
    command: list[str], process: Process, cancellation: _Cancellation, *, label: str, failure: str,
) -> str:
    try:
        proc = subprocess.Popen(
            command, env=_child_environment(process), stdout=subprocess.PIPE, text=True, start_new_session=True,
        )
    except OSError as exc:
        cancellation.check()
        raise SystemExit(f"{failure}: {exc}") from None

    try:
        while True:
            cancellation.check()
            try:
                output, _ = proc.communicate(timeout=0.25)
            except subprocess.TimeoutExpired:
                continue
            break
        cancellation.check()
    except BaseException:
        _shutdown({label: proc})
        raise
    finally:
        proc.stdout.close()

    if proc.returncode != 0:
        raise SystemExit(f"{failure} (status {proc.returncode}); see the message above.")
    return output.strip()


def _check_frontend(
    base: Path, frontend: Process, cancellation: _Cancellation, reserved_ports: dict[int, str],
) -> None:
    command = _project_command((base / frontend.project).resolve(), frontend.command)
    if frontend.config is not None:
        command += ["--config", str((base / frontend.config).resolve())]
    command.append("--check-config")
    for port, owner in reserved_ports.items():
        command.extend(["--reserved-port", f"{port}={owner}"])
    _run_preflight(
        command, frontend, cancellation, label="web frontend",
        failure="The web frontend check failed",
    )


# ── public API ─────────────────────────────────────────────────────────────────

def run_stack(
    processes: Sequence[Union[Process, Parallel]],
    base: Path,
    *,
    exit_after_ready: bool = False,
    health_port: int | None = None,
) -> None:
    """
    Start *processes* in declaration order, waiting for each item to signal
    readiness before advancing to the next.

    Each item is either a single ``Process`` (started and awaited alone) or a
    ``Parallel`` group (all members started at once; the launcher waits for
    *every* member before moving on).

    Each process receives ``--ready-file <path>``. When initialized, it must
    call ``Path(ready_file).touch()`` to signal the launcher. The launcher
    reports progress every five seconds while models or CloudXR start.

    Declare LiveKit and the web frontend as separate processes when the sample
    owns them. Put LiveKit before the hub in its own stack step and the web
    frontend after the application services. The launcher checks a declared
    LiveKit against the hub YAML. With a declared frontend, it also checks the
    hub web settings and prepares shared development TLS before startup. A
    LiveKit process declared without ``config`` can reuse a compatible server.

    To expose ``GET http://127.0.0.1:<port>/healthz`` for the foreground stack,
    pass ``health_port`` as an integer TCP port (1–65535). It returns 503 during
    startup or cleanup, or after any spawned process exits. It returns 200 when
    startup completes and every spawned process is still running. The endpoint
    is disabled with ``health_port=None`` (the default) and for
    ``exit_after_ready=True``. Invalid ports and bind failures abort before any
    process is launched. This is process health, not an inference probe, and
    does not check services declared with ``launch_mode="reuse"``. The JSON body
    reports ``status``, spawned ``processes`` (running or exited), and
    ``unchecked_reuse`` process names. HEAD is also supported.

    Every launched child is supervised throughout startup. Only a ``persist``
    wrapper under ``exit_after_ready=True`` may exit with status 0 after
    creating its ready file; all other exits abort startup. After all processes
    are ready the launcher monitors them: if any exits, the remaining foreground
    processes are terminated. The launcher preserves a positive child status,
    maps a signal to ``128 + signal``, and maps an unexpected zero exit to 1.
    Startup failure or cancellation stops owned processes and persistent
    processes that have not signaled readiness. Already-ready persistent
    processes and reused services are left running. SIGINT, SIGTERM, or SIGHUP
    during startup exits with ``128 + signal``. After readiness, signals follow
    normal shutdown. Spawn errors, readiness failures, and unexpected monitored
    exits print a concise summary with the constructed command and an existing
    configured run-log directory when available. Pass ``exit_after_ready=True``
    to return immediately once everything is ready instead — useful for
    launchers whose processes are all ``launch_mode="persist"`` and should
    outlive the orchestrator (e.g. ``model-servers``).

    *base* is the sample root — all relative paths in ``Process.project`` and
    ``Process.config`` are resolved against it::

        _BASE = Path(__file__).resolve().parent

        PROCESSES = [
            Process("hub",    "../../services/device-io-hub", "device_io_hub",
                    config="yaml/device_io_hub.yaml"),
            Parallel([
                Process("stt", "../../services/stt-server", "stt_server"),
                Process("tts", "../../services/pocket-tts",  "pocket_tts_server"),
            ]),
            Process("worker", "worker", "my_worker",
                    config="yaml/my_worker.yaml"),
        ]

        def run() -> None:
            run_stack(PROCESSES, _BASE)
    """
    load_credentials()

    # "persist" and "reuse" processes are left running on shutdown.
    # "reuse" processes are not spawned at all — assumed already running.
    declared = [p for item in processes for p in (item.processes if isinstance(item, Parallel) else [item])]
    livekit = next((p for p in declared if p.command == "livekit_server" and p.launch_mode == "own"), None)
    frontend = next((p for p in declared if p.command == "web_frontend" and p.launch_mode != "reuse"), None)
    stock_livekit = livekit is not None and livekit.config is None
    _no_kill = {p.name for p in declared if p.launch_mode in ("persist", "reuse")}
    unchecked_reuse = tuple(p.name for p in declared if p.launch_mode == "reuse")
    allowed_exits = {p.name for p in declared if exit_after_ready and p.launch_mode == "persist"}

    launched: dict[str, subprocess.Popen] = {}
    failure_contexts: dict[str, FailureContext] = {}
    output_readers: dict[str, tuple[threading.Thread, ...]] = {}

    # Startup aborts must clean up unfinished persistent launches without
    # unloading models that are already ready.
    aborted = False
    failure_status: int | None = None
    if health_port is not None and (type(health_port) is not int or not 1 <= health_port <= 65535):
        raise ValueError("health_port must be an integer port from 1 to 65535")
    if exit_after_ready:
        health_port = None

    with (
        _local_livekit_lock(livekit is not None),
        stack_health(launched, health_port, unchecked_reuse) as initialized,
        _Cancellation() as cancellation,
        tempfile.TemporaryDirectory(prefix="xr-ai-") as _tmpdir,
    ):
        tmpdir = Path(_tmpdir)
        prepared: dict[str, Process] = {}
        tls: dict[str, str] = {}
        hub = next((p for p in declared if p.command == "device_io_hub"), None)
        if frontend is not None:
            tls = _prepare_development_tls(base, frontend, cancellation)
        elif livekit is not None:
            tls = _prepare_livekit_tls(base, livekit, cancellation)
        ports = {}
        if livekit is not None:
            ports = _sample_livekit_ports(base, hub, livekit, cancellation, development_tls=bool(tls))
            if hub is not None and hub.launch_mode != "reuse" and hub.config is None and tls:
                raise SystemExit(
                    "DeviceIOHub has no YAML, so it would request its default http://127.0.0.1:7883/token, "
                    f"but the declared LiveKit serves HTTPS on port {ports['https_port']}. "
                    "Give the hub process a config YAML that sets "
                    f"lk_token_url: https://127.0.0.1:{ports['https_port']}/token."
                )
        probe_stock = stock_livekit and (
            ports["lk_port_ws"], ports["https_port"],
        ) == (_STOCK_LIVEKIT_SIGNALING, _STOCK_LIVEKIT_HTTPS)
        reused_livekit = probe_stock and _reuse_local_livekit()
        if frontend is not None:
            reserved_ports = {
                ports[key]: owner for key, owner in (
                    ("lk_port_ws", "LiveKit signaling"), ("lk_port_tcp", "LiveKit WebRTC TCP fallback"),
                    ("https_port", "the LiveKit token and signaling endpoint"),
                ) if key in ports
            }
            if hub is not None and hub.config is not None and hub.launch_mode != "reuse":
                hub_port = _sample_hub_web_port(base, hub, frontend, cancellation)
                if hub_port is not None:
                    reserved_ports[hub_port] = (
                        f"the DeviceIOHub web server in {(base / hub.config).resolve()}. "
                        "To keep the hub page, set web-frontend.launch_mode to reuse in the sample's services.toml. "
                        "To use the frontend, set enable_web_server: false in the hub YAML."
                    )
            if any(p.command == "cloudxr_runtime" and p.launch_mode != "reuse" for p in declared):
                reserved_ports[49100] = "CloudXR Runtime signaling"
            frontend = replace(frontend, environment={**frontend.environment, **tls})
            prepared[frontend.name] = frontend
            _check_frontend(base, frontend, cancellation, reserved_ports)
        if reused_livekit and tls:
            _require_reused_livekit_https(tls["_XR_AI_PREPARED_DEV_TLS"])
        if livekit is not None:
            if hub is not None and tls:
                prepared[hub.name] = replace(hub, environment={**hub.environment, **tls})
            prepared[livekit.name] = replace(
                livekit, environment={**livekit.environment, **tls},
                launch_mode="reuse" if reused_livekit else livekit.launch_mode,
            )
        try:
            for item in processes:
                cancellation.check()
                if isinstance(item, Parallel):
                    members = [prepared.get(p.name, p) for p in item.processes]
                    to_spawn = [p for p in members if p.launch_mode != "reuse"]
                    if not to_spawn:
                        continue
                    group: list[_ReadyEntry] = []
                    for proc in to_spawn:
                        cancellation.check()
                        ready_file = tmpdir / f"{proc.name}.ready"
                        launched[proc.name] = _spawn(
                            proc,
                            base,
                            ready_file,
                            ready_process_may_exit=(
                                exit_after_ready and proc.launch_mode == "persist"
                            ),
                            failure_contexts=failure_contexts,
                            output_readers=output_readers,
                        )
                        group.append((proc.name, ready_file, launched[proc.name]))
                        cancellation.check()
                    print(f"  [parallel] starting: {', '.join(p.name for p in to_spawn)}",
                          flush=True)
                    _wait_ready_parallel(
                        group, cancellation,
                        ready_processes_may_exit=allowed_exits, launched=launched,
                    )
                else:
                    item = prepared.get(item.name, item)
                    if item.launch_mode == "reuse":
                        continue
                    ready_file = tmpdir / f"{item.name}.ready"
                    launched[item.name] = _spawn(
                        item,
                        base,
                        ready_file,
                        ready_process_may_exit=(
                            exit_after_ready and item.launch_mode == "persist"
                        ),
                        failure_contexts=failure_contexts,
                        output_readers=output_readers,
                    )
                    _wait_ready(
                        item.name, ready_file, launched[item.name], cancellation,
                        ready_processes_may_exit=allowed_exits, launched=launched,
                    )

            cancellation.check()
            _check_startup_processes(launched, tmpdir, allowed_exits)
            initialized.set()
            log.info("All processes ready.")
            _print_ready_banner(list(launched.keys()))
            cancellation.check()
            if exit_after_ready:
                return
            exited = _monitor(launched, cancellation)
            if exited is not None:
                name, proc = exited
                failure_status = failure_exit_status(proc.returncode)
                _drain_output_readers(output_readers[name])
                _emit_failure_summary(
                    failure_contexts[name],
                    "runtime",
                    returncode=proc.returncode,
                )

        except _ReadinessFailure as exc:
            aborted = True
            failure_status = failure_exit_status(exc.returncode)
            _drain_output_readers(output_readers[exc.name])
            _emit_failure_summary(
                failure_contexts[exc.name],
                "readiness",
                returncode=exc.returncode,
            )
            print(
                "\nAborting — stopping owned and unfinished processes…",
                flush=True,
            )
        except KeyboardInterrupt:
            aborted = True
            failure_status = 130
            print(
                "\nAborting — stopping owned and unfinished processes…",
                flush=True,
            )
        except SystemExit as exc:
            aborted = True
            failure_status = exc.code if isinstance(exc.code, int) and exc.code else 1
            print(
                "\nAborting — stopping owned and unfinished processes…",
                flush=True,
            )
        except Exception:
            # A spawn/wait failure still needs startup cleanup; re-raise so
            # the original traceback remains visible.
            aborted = True
            print(
                "\nAborting — stopping owned and unfinished processes…",
                flush=True,
            )
            raise
        finally:
            initialized.clear()
            # Inspect readiness files even if cancellation or a parallel peer's
            # failure interrupted the wait before it observed them.
            no_kill = _no_kill
            if aborted:
                no_kill = {
                    name for name in _no_kill
                    if (tmpdir / f"{name}.ready").exists()
                }
            livekit_child = launched.pop(livekit.name, None) if livekit is not None else None
            try:
                _shutdown(launched, no_kill=no_kill)
            finally:
                if livekit_child is not None:
                    _shutdown({livekit.name: livekit_child})

    if failure_status is not None:
        sys.exit(failure_status)
