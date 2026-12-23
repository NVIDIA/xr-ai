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
  2. Spawns ``uv run --locked --exact --project <dir> <command> --config <yaml> --ready-file <f>``.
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
import logging
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence, Union

from ._credentials import load_credentials
from ._failure import FailureContext, emit_failure_summary, failure_exit_status
from ._health import stack_health

_POLL_INTERVAL = 0.05
_READY_INTERVAL = 5.0   # seconds between progress lines
_STOP_TIMEOUT   = 20.0  # seconds before SIGKILL during shutdown
_KILL_TIMEOUT = 5.0
_OUTPUT_DRAIN_TIMEOUT = 1.0
_PROCESS_GROUP_OWNER_ENV = "_XR_AI_LAUNCHER_PROCESS_GROUP_OWNER"
_READY_PROCESS_MAY_EXIT_ENV = "_XR_AI_LAUNCHER_READY_PROCESS_MAY_EXIT"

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
    """Label used in launcher output and readiness diagnostics.

    Names of spawned processes must be unique across the stack.
    """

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
    with stream:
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


class _Child:
    def __init__(self, process: subprocess.Popen) -> None:
        self._process = process
        self.pid = process.pid
        self._observed_status: int | None = None
        self._waitable = True

    @property
    def returncode(self) -> int | None:
        status = self._process.returncode
        return self._observed_status if status is None else status

    def poll(self) -> int | None:
        # A waitable leader pins the PGID even after the last live member exits.
        # Both health requests and the supervisor must observe without reaping.
        if self._process.returncode is not None:
            return self._process.returncode
        try:
            status = os.waitid(os.P_PID, self.pid, os.WEXITED | os.WNOHANG | os.WNOWAIT)
        except ChildProcessError:
            # A caller that consumes SIGCHLD status can invalidate ownership.
            self._waitable = False
            if self._observed_status is None:
                self._observed_status = 1
        else:
            if status is not None:
                self._observed_status = status.si_status if status.si_code == os.CLD_EXITED else -status.si_status
        return self.returncode

    def owns_group(self) -> bool:
        self.poll()
        return self._waitable and self._process.returncode is None

    def wait(self, timeout: float) -> int:
        return self._process.wait(timeout=timeout)


def _spawn(
    proc: Process,
    base: Path,
    ready_file: Path,
    *,
    launched: dict[str, _Child],
    ready_process_may_exit: bool = False,
    failure_contexts: dict[str, FailureContext] | None = None,
    output_readers: dict[str, tuple[threading.Thread, ...]] | None = None,
) -> _Child:
    project = (base / proc.project).resolve()

    if shutil.which("uv"):
        # --quiet drops "Installed/Uninstalled N package" pre-run chatter.
        # Refuse missing or stale locks instead of selecting dependencies during startup.
        cmd: list[str] = ["uv", "run", "--locked", "--exact", "--quiet", "--project", str(project), proc.command]
    else:
        cmd = [sys.executable, "-m", proc.command]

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

    env = {k: v for k, v in os.environ.items() if k != "VIRTUAL_ENV"}
    # Exact synchronization must only modify this child project's environment.
    env["UV_PROJECT_ENVIRONMENT"] = str(project / ".venv")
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
    child = launched[proc.name] = _Child(p)
    readers: list[threading.Thread] = []
    try:
        if failure_contexts is not None:
            failure_contexts[proc.name] = failure_context
        prefix = f"[{proc.name}]"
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
    except BaseException as exc:
        for stream in (p.stdout, p.stderr)[len(readers):]:
            stream.close()
        _emit_failure_summary(failure_context, "spawn", error=exc)
        raise
    return child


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
        self._original = {sig: signal.getsignal(sig) for sig in (signal.SIGINT, signal.SIGTERM)}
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
    launched: dict[str, _Child],
    ready_files: dict[str, Path],
    allowed_exits: set[str],
) -> None:
    for name, proc in launched.items():
        rc = proc.poll()
        if rc is None:
            continue
        ready = ready_files[name].is_file()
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
    proc: _Child,
    cancellation: _Cancellation | None = None,
    *,
    ready_processes_may_exit: set[str],
    launched: dict[str, _Child],
    ready_files: dict[str, Path],
) -> None:
    """Wait for one child while supervising every child launched so far."""
    _wait_ready_parallel(
        [(name, ready_file, proc)], cancellation,
        ready_processes_may_exit=ready_processes_may_exit, launched=launched, ready_files=ready_files,
    )


_ReadyEntry = tuple[str, Path, _Child]


def _wait_ready_parallel(
    group: list[_ReadyEntry],
    cancellation: _Cancellation | None = None,
    *,
    ready_processes_may_exit: set[str],
    launched: dict[str, _Child],
    ready_files: dict[str, Path],
) -> None:
    """Wait for the group while supervising every process launched so far."""
    ready: set[str] = set()
    t0 = time.monotonic()
    last_report = {name: -_READY_INTERVAL for name, _, _ in group}

    while len(ready) < len(group):
        if cancellation is not None:
            cancellation.check()
        _check_startup_processes(launched, ready_files, ready_processes_may_exit)
        elapsed = time.monotonic() - t0
        for name, ready_file, _proc in group:
            if name not in ready and ready_file.is_file():
                ready.add(name)
                log.info("[%s] ready (%.0fs)", name, elapsed)

            if name not in ready and elapsed - last_report[name] >= _READY_INTERVAL:
                log.debug("[%s] waiting... (%.0fs)", name, elapsed)
                last_report[name] = elapsed

        if len(ready) < len(group):
            time.sleep(_POLL_INTERVAL)
    _check_startup_processes(launched, ready_files, ready_processes_may_exit)


# ── monitor + shutdown ─────────────────────────────────────────────────────────

def _monitor(
    procs: dict[str, _Child],
    cancellation: _Cancellation,
) -> tuple[str, _Child] | None:
    """Return the first exited process, or ``None`` after SIGINT / SIGTERM."""
    while cancellation.signum is None:
        for name, p in procs.items():
            if p.poll() is not None:
                if cancellation.signum is not None:
                    return None
                log.warning("[%s] exited (rc=%s)", name, p.returncode)
                return name, p
        time.sleep(_POLL_INTERVAL)


def _signal_group(p: _Child, sig: int) -> bool:
    if not p.owns_group():
        return False
    try:
        os.killpg(p.pid, sig)
    except ProcessLookupError:
        return False
    except OSError:
        log.warning("Could not signal process group %s with signal %s", p.pid, sig, exc_info=True)
        return False
    return True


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


def _live_groups(groups: set[int]) -> set[int]:
    """Find groups with live members while their leaders still pin the PGIDs."""
    live: set[int] = set()
    try:
        if os.readlink("/proc/self") != str(os.getpid()):
            return groups  # The mount belongs to a different PID namespace.
        with os.scandir("/proc") as entries:
            for entry in entries:
                if not entry.name.isdecimal():
                    continue
                try:
                    stat = Path(entry.path, "stat").read_bytes()
                except (FileNotFoundError, ProcessLookupError):
                    continue
                # The comm field can itself contain spaces and parentheses.
                fields = stat.rsplit(b")", 1)[1].split()
                pgid = int(fields[2])
                if pgid in groups and (fields[0] != b"Z" or int(fields[17]) > 1):
                    live.add(pgid)
                    if live == groups:
                        break
    except OSError:
        # Without a readable process table, allow the full grace period.
        return groups
    return live


def _shutdown(
    procs: dict[str, _Child],
    no_kill: set[str] | None = None,
) -> None:
    """Stop owned groups with one grace period and reap their direct children."""
    reap: dict[str, _Child] = {}
    pending_groups: dict[str, _Child] = {}
    for name, p in procs.items():
        if no_kill and name in no_kill:
            log.info("[%s] keeping alive (launch_mode=persist)", name)
            if p.poll() is not None:
                reap[name] = p
            continue
        reap[name] = p
        if _signal_group(p, signal.SIGTERM):
            log.info("[%s] stopping…", name)
            pending_groups[name] = p

    deadline = time.monotonic() + _STOP_TIMEOUT
    while pending_groups:
        exited = {name: p.pid for name, p in pending_groups.items() if p.poll() is not None}
        if exited:
            live = _live_groups(set(exited.values()))
            for name, pgid in exited.items():
                if pgid not in live:
                    del pending_groups[name]
        remaining = deadline - time.monotonic()
        if not pending_groups or remaining <= 0:
            break
        time.sleep(min(_POLL_INTERVAL, remaining))

    # Escalate every remaining group before waiting on any one child.
    for name, p in pending_groups.items():
        if _signal_group(p, signal.SIGKILL):
            log.warning("[%s] force-killing", name)

    deadline = time.monotonic() + _KILL_TIMEOUT
    for name, p in reap.items():
        try:
            p.wait(timeout=max(0.0, deadline - time.monotonic()))
        except Exception as exc:
            # isolation boundary: a failed reap must not mask the stack failure or skip peers.
            log.warning(
                "[%s] wait() failed after shutdown: %s — process may be zombie",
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

    Each process receives ``--ready-file <path>``.  When fully initialized
    it must ``Path(ready_file).touch()`` to signal the launcher.  Progress
    is printed every five seconds so model-loading or CloudXR start-up
    remains visible.

    Pass ``health_port`` as an integer TCP port (1–65535) to expose
    ``GET http://127.0.0.1:<port>/healthz`` for this foreground stack. It returns
    503 during startup and cleanup, or when any spawned process has exited;
    200 means startup completed and every spawned process is still running.
    The endpoint is disabled with ``health_port=None`` (the default) and for
    ``exit_after_ready=True``. Invalid ports and bind failures abort
    before any process is launched. This is process health, not an inference
    probe, and does not check services declared with ``launch_mode="reuse"``.
    The JSON body reports ``status``, spawned ``processes`` (running or exited),
    and ``unchecked_reuse`` process names. HEAD is also supported.

    Every launched child is supervised throughout startup. Only a ``persist``
    wrapper under ``exit_after_ready=True`` may exit with status 0 after creating
    its ready file; all other exits abort startup.
    After all processes are ready the launcher monitors them: if any exits,
    the remaining foreground processes are terminated. The launcher preserves
    a positive child status, maps a signal to ``128 + signal``, and maps an
    unexpected zero exit to 1.
    Startup failure or cancellation stops owned processes and persistent
    processes that have not signaled readiness. Already-ready persistent
    processes and reused services are left running. SIGINT or SIGTERM during
    startup exits with ``128 + signal``. After readiness, signals follow
    normal shutdown.
    Spawn errors, readiness failures, and unexpected monitored exits print a
    concise summary with the constructed command and an existing configured
    run-log directory when available. Pass
    ``exit_after_ready=True`` to return immediately once everything is ready
    instead — useful for launchers whose processes are all ``launch_mode="persist"``
    and should outlive the orchestrator (e.g. ``model-servers``).

    *base* is the sample root — all relative paths in ``Process.project``
    and ``Process.config`` are resolved against it::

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
    _no_kill = {p.name for p in declared if p.launch_mode == "persist"}
    spawn_names = [p.name for p in declared if p.launch_mode != "reuse"]
    if len(set(spawn_names)) != len(spawn_names):
        raise ValueError("Spawned process names must be unique within the stack")
    unchecked_reuse = tuple(p.name for p in declared if p.launch_mode == "reuse")
    allowed_exits = {p.name for p in declared if exit_after_ready and p.launch_mode == "persist"}

    launched: dict[str, _Child] = {}
    failure_contexts: dict[str, FailureContext] = {}
    output_readers: dict[str, tuple[threading.Thread, ...]] = {}

    # Startup aborts must clean up unfinished persistent launches without
    # unloading models that are already ready.
    aborted = False
    failure_status: int | None = None
    child_failure: tuple[str, str, int] | None = None
    if health_port is not None and (type(health_port) is not int or not 1 <= health_port <= 65535):
        raise ValueError("health_port must be an integer port from 1 to 65535")
    if exit_after_ready:
        health_port = None

    with (
        stack_health(launched, health_port, unchecked_reuse) as initialized,
        _Cancellation() as cancellation,
        tempfile.TemporaryDirectory(prefix="xr-ai-") as _tmpdir,
    ):
        tmpdir = Path(_tmpdir)
        ready_files: dict[str, Path] = {}
        try:
            for item in processes:
                cancellation.check()
                if isinstance(item, Parallel):
                    to_spawn = [p for p in item.processes if p.launch_mode != "reuse"]
                    if not to_spawn:
                        continue
                    group: list[_ReadyEntry] = []
                    for proc in to_spawn:
                        cancellation.check()
                        ready_file = ready_files[proc.name] = tmpdir / f"{len(ready_files)}.ready"
                        child = _spawn(
                            proc,
                            base,
                            ready_file,
                            launched=launched,
                            ready_process_may_exit=(
                                exit_after_ready and proc.launch_mode == "persist"
                            ),
                            failure_contexts=failure_contexts,
                            output_readers=output_readers,
                        )
                        group.append((proc.name, ready_file, child))
                        cancellation.check()
                    print(f"  [parallel] starting: {', '.join(p.name for p in to_spawn)}",
                          flush=True)
                    _wait_ready_parallel(
                        group, cancellation,
                        ready_processes_may_exit=allowed_exits, launched=launched, ready_files=ready_files,
                    )
                else:
                    if item.launch_mode == "reuse":
                        continue
                    ready_file = ready_files[item.name] = tmpdir / f"{len(ready_files)}.ready"
                    child = _spawn(
                        item,
                        base,
                        ready_file,
                        launched=launched,
                        ready_process_may_exit=(
                            exit_after_ready and item.launch_mode == "persist"
                        ),
                        failure_contexts=failure_contexts,
                        output_readers=output_readers,
                    )
                    _wait_ready(
                        item.name, ready_file, child, cancellation,
                        ready_processes_may_exit=allowed_exits, launched=launched, ready_files=ready_files,
                    )

            cancellation.check()
            _check_startup_processes(launched, ready_files, allowed_exits)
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
                child_failure = name, "runtime", proc.returncode

        except _ReadinessFailure as exc:
            aborted = True
            failure_status = failure_exit_status(exc.returncode)
            child_failure = exc.name, "readiness", exc.returncode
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
            no_kill = {
                name for name in _no_kill
                if name in output_readers and (not aborted or ready_files[name].is_file())
            }
            _shutdown(launched, no_kill=no_kill)
            if child_failure is not None:
                name, phase, returncode = child_failure
                _drain_output_readers(output_readers[name])
                _emit_failure_summary(failure_contexts[name], phase, returncode=returncode)

    if failure_status is not None:
        sys.exit(failure_status)
