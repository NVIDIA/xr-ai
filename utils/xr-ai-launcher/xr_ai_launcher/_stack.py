# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Supervise the direct children of a foreground application."""

from __future__ import annotations

import asyncio
import glob
import logging
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path

from ._credentials import load_credentials
from ._failure import FailureContext, emit_failure_summary

_READY_INTERVAL = 5.0
_STOP_TIMEOUT = 20.0
_KILL_TIMEOUT = 5.0
_OUTPUT_DRAIN_TIMEOUT = 1.0
log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Process:
    """Declare one process in a launcher-managed stack."""

    name:                str
    """Unique label used in launcher output and readiness diagnostics."""

    command:             str | Path | tuple[str | Path, *tuple[str, ...]]
    """Absolute executable path, optionally followed by argument strings in a tuple.

    The launcher passes these arguments directly to the subprocess.
    """

    config:              str | Path | None = None
    """Optional service configuration path, relative to ``base`` or absolute.

    The launcher passes the resolved path to the process as ``--config``.
    The service owns the configuration schema and contents.
    """

    launch_mode:         str = "own"
    """Start an owned service, or use ``reuse`` to leave an external one unchecked."""

    port:                int | None = None
    """Optional service port metadata.

    The launcher never uses this value to discover or signal a process.
    """

    quiet_native_output: bool = False
    """Route unformatted native output to DEBUG instead of the terminal.

    Use this for processes that interleave native C/C++ output with Python
    loguru records. All output remains available in the per-process log file.
    """

    def __post_init__(self) -> None:
        argv = self.command if isinstance(self.command, tuple) else (self.command,)
        if not argv:
            raise ValueError(f"{self.name}: command requires an absolute executable path")
        executable, *args = argv
        if not isinstance(executable, (str, Path)) or any(not isinstance(arg, str) for arg in args):
            raise TypeError(f"{self.name}: command requires an absolute str or Path executable and string arguments")
        if not Path(executable).is_absolute():
            raise ValueError(f"{self.name}: command executable must be an absolute path: {str(executable)!r}")
        if "\0" in str(executable) or any("\0" in arg for arg in args):
            raise ValueError(f"{self.name}: command must not contain NUL characters")


@dataclass(frozen=True)
class Parallel:
    """
    A group of processes that start simultaneously.

    The launcher spawns every member at once and waits for *all* of them to
    signal readiness before advancing to the next item in the stack sequence.
    Every launched child remains monitored throughout the scope.

    Example::

        import xr_ai_services

        Parallel([
            Process("stt", xr_ai_services.stt_server()),
            Process("tts", xr_ai_services.pocket_tts_server()),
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


@dataclass
class _Child:
    process: subprocess.Popen
    context: FailureContext
    exited: asyncio.Future[int]
    readers: list[threading.Thread]


def _spawn(proc: Process, base: Path | None, ready_file: Path) -> _Child:
    argv = proc.command if isinstance(proc.command, tuple) else (proc.command,)
    cmd = [str(argv[0]), *argv[1:]]
    config_path = None
    if proc.config is not None:
        path = Path(proc.config)
        if not path.is_absolute():
            if base is None:
                raise ValueError(f"{proc.name}: relative configuration requires an explicit base")
            path = base / path
        config_path = path.resolve()
        cmd += ["--config", str(config_path)]
    cmd += ["--ready-file", str(ready_file)]
    failure_context = FailureContext(
        service=proc.name,
        command=tuple(cmd),
        config_path=config_path,
    )

    env = os.environ.copy()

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

    # Isolate terminal signals. Only this child, never its session or a port
    # owner, is a target for orderly shutdown or escalation.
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
    readers: list[threading.Thread] = []
    try:
        loop = asyncio.get_running_loop()
        exited = loop.create_future()

        def reap() -> None:
            # An inherited output pipe must not delay notice of child exit.
            # Dedicated waiters leave the app's default executor available.
            status = p.wait()
            if not loop.is_closed():
                loop.call_soon_threadsafe(exited.set_result, status)

        threading.Thread(target=reap, daemon=True).start()
        for stream in (p.stdout, p.stderr):
            reader = threading.Thread(
                target=_forward,
                args=(stream, f"[{proc.name}]"),
                kwargs={"quiet_native": proc.quiet_native_output},
                daemon=True,
            )
            reader.start()
            readers.append(reader)
    except BaseException as exc:
        for stream in (p.stdout, p.stderr)[len(readers):]:
            stream.close()
        p.kill()
        p.wait(timeout=_KILL_TIMEOUT)
        _emit_failure_summary(failure_context, "spawn", error=exc)
        raise
    return _Child(p, failure_context, exited, readers)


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


def _print_ready_banner(names: list[str]) -> None:
    """Loud, single-message banner so the ready milestone is visible at a glance.

    Style mirrors ``_print_log_dir_banner`` in xr_ai_logging — same width and
    dim-grey bar. ANSI styling is enabled only for a terminal.
    """
    bar = "─" * 78
    is_tty = sys.stderr.isatty()
    on  = "\x1b[1;32m" if is_tty else ""   # bright green, bold
    dim = "\x1b[2m"    if is_tty else ""
    off = "\x1b[0m"    if is_tty else ""
    print(f"\n{dim}{bar}{off}",                  file=sys.stderr, flush=True)
    print(f"  {on}All managed services ready{off}",     file=sys.stderr, flush=True)
    if names:
        print(f"  {dim}{', '.join(names)}{off}", file=sys.stderr, flush=True)
    print(f"{dim}{bar}{off}\n",                  file=sys.stderr, flush=True)


async def _shutdown(children: Sequence[_Child]) -> None:
    """Stop in reverse declaration order with a single grace period."""
    if not children:
        return
    for child in reversed(children):
        try:
            child.process.terminate()
        except OSError as exc:
            log.warning("[%s] terminate failed: %s", child.context.service, exc)
    _, pending = await asyncio.wait([child.exited for child in children], timeout=_STOP_TIMEOUT)
    for child in children:
        if child.exited in pending:
            log.warning("Killing unresponsive service %s", child.context.service)
            try:
                child.process.kill()
            except OSError as exc:
                log.warning("[%s] kill failed: %s", child.context.service, exc)
    if pending:
        _, pending = await asyncio.wait(pending, timeout=_KILL_TIMEOUT)
        for child in children:
            if child.exited in pending:
                log.error("[%s] still running after shutdown deadline", child.context.service)
    _drain_output_readers([reader for child in children for reader in child.readers])


async def _wait_ready(pending: dict[str, Path]) -> None:
    loop = asyncio.get_running_loop()
    report_at = loop.time() + _READY_INTERVAL
    while pending:
        pending = {name: path for name, path in pending.items() if not path.is_file()}
        if not pending:
            return
        if loop.time() >= report_at:
            log.info("Waiting for readiness: %s", ", ".join(pending))
            report_at = loop.time() + _READY_INTERVAL
        await asyncio.sleep(0.05)


def _has_exited(process: subprocess.Popen) -> bool:
    # Popen.poll() can report a live child after the waiter thread has
    # reaped it but before that thread publishes the return code.
    if not hasattr(os, "waitid"):
        return process.poll() is not None
    try:
        # Leave the actual exit status for the waiter thread.
        return os.waitid(os.P_PID, process.pid, os.WEXITED | os.WNOHANG | os.WNOWAIT) is not None
    except ChildProcessError:
        return True  # Already reaped.


@asynccontextmanager
async def run_stack(
    processes: Sequence[Process | Parallel],
    base: Path | None = None,
) -> AsyncIterator[None]:
    """Run an app with its declared service dependencies.

    Enter only after every owned foreground command creates its fresh
    ``--ready-file``. An exit at any point, even with status zero, interrupts
    the app and raises ``subprocess.CalledProcessError`` after cleanup. The
    app owns signal policy and may bound startup using asyncio cancellation.
    Scope exit stops and reaps only the children started here.

    A relative service config requires an explicit ``base``.
    """
    batches = [item.processes if isinstance(item, Parallel) else (item,) for item in processes]
    declared = [proc for batch in batches for proc in batch]
    if len({p.name for p in declared}) != len(declared):
        raise ValueError("Process names must be unique within the stack")
    if any(p.launch_mode not in ("own", "reuse") for p in declared):
        raise ValueError("launch_mode must be 'own' or 'reuse'")

    load_credentials()
    initialized = asyncio.Event()
    children: list[_Child] = []
    watchers: list[asyncio.Task] = []
    failures: list[tuple[FailureContext, str, int]] = []

    async def watch(child: _Child) -> None:
        status = await asyncio.shield(child.exited)
        phase = "runtime" if initialized.is_set() else "readiness"
        # Unwind the app before stopping dependencies or draining inherited pipes.
        failures.append((child.context, phase, status))
        raise subprocess.CalledProcessError(status, child.context.command)

    async def check_exits() -> None:
        # The waiter thread can already have reaped a child while the loop
        # was running synchronous app code. Let its watcher report the failure.
        for child, watcher in zip(children, watchers, strict=True):
            if _has_exited(child.process):
                await watcher

    with tempfile.TemporaryDirectory(prefix="xr-ai-") as directory:
        try:
            async with asyncio.TaskGroup() as group:
                try:
                    for batch in batches:
                        pending = {}
                        for proc in batch:
                            if proc.launch_mode == "reuse":
                                continue
                            marker = Path(directory) / f"{len(children)}.ready"
                            child = _spawn(proc, base, marker)
                            children.append(child)
                            watchers.append(group.create_task(watch(child)))
                            pending[proc.name] = marker
                        await _wait_ready(pending)
                    await check_exits()
                    initialized.set()
                    _print_ready_banner([child.context.service for child in children])
                    yield
                    await check_exits()
                finally:
                    for watcher in watchers:
                        watcher.cancel()
        except ExceptionGroup as errors:
            if len(errors.exceptions) == 1:
                raise errors.exceptions[0] from None
            raise
        finally:
            # A second caller cancellation cannot interrupt child reaping.
            cleanup = asyncio.create_task(_shutdown(children))
            interrupted = False
            while not cleanup.done():
                try:
                    await asyncio.shield(cleanup)
                except asyncio.CancelledError:
                    interrupted = True
            cleanup.result()
            for context, phase, status in failures:
                _emit_failure_summary(context, phase, returncode=status)
            if interrupted:
                raise asyncio.CancelledError
