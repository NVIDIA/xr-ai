# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Coordinate CLI signals and child failures on the same asyncio task."""

from __future__ import annotations

import asyncio
import signal
from collections.abc import Coroutine, Iterator
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from subprocess import CalledProcessError
from typing import Any

from ._failure import failure_exit_status


@dataclass
class _Shutdown:
    """One outstanding launcher cancellation per task, independent of timeouts."""

    owner: asyncio.Task | None
    issuer: object | None = None
    signalled: bool = False

    def request(self, source: object) -> None:
        if self.owner is not None and self.issuer is None and not self.signalled:
            if self.owner.cancel():
                self.issuer = source

    def signal(self) -> None:
        self.request(self)
        self.signalled = True

    def release(self, source: object) -> None:
        if self.issuer is source:
            assert self.owner is not None
            self.owner.uncancel()
            self.issuer = None


_current: ContextVar[_Shutdown | None] = ContextVar("launcher_shutdown", default=None)


@contextmanager
def _shutdown_scope() -> Iterator[_Shutdown]:
    owner = asyncio.current_task()
    assert owner is not None
    state = _current.get()
    # create_task copies context, but each task needs its own shutdown.
    if state is not None and state.owner is owner:
        if state.issuer is not None or state.signalled:
            raise asyncio.CancelledError
        yield state
        return
    state = _Shutdown(owner)
    token = _current.set(state)
    try:
        yield state
    finally:
        state.release(state)
        state.owner = None
        _current.reset(token)


def run_with_signal_shutdown(app: Coroutine[Any, Any, None]) -> None:
    """Run a foreground CLI with graceful SIGINT and SIGTERM shutdown.

    Call from the main thread on Unix, outside a running event loop. The
    launcher runs the coroutine with asyncio.run and coordinates signals
    with service failures in run_stack on the same task. Repeated requests
    do not interrupt cleanup. A signal alone returns normally.

    An uncaught subprocess.CalledProcessError exits the CLI with the child's
    status, mapping zero to 1 and a signal to 128 plus its number.
    Applications that own their event loop can use run_stack directly.
    """
    async def run() -> None:
        loop = asyncio.get_running_loop()
        with _shutdown_scope() as state, ExitStack() as handlers:

            try:
                for sig in (signal.SIGINT, signal.SIGTERM):
                    previous = signal.getsignal(sig)
                    loop.add_signal_handler(sig, state.signal)
                    handlers.callback(signal.signal, sig, previous)
                    handlers.callback(loop.remove_signal_handler, sig)
            except BaseException:
                app.close()
                raise
            try:
                await app
            except asyncio.CancelledError:
                if not state.signalled:
                    raise
            except CalledProcessError as exc:
                raise SystemExit(failure_exit_status(exc.returncode)) from None

    asyncio.run(run())
