# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Signal and cancellation policy for foreground samples."""

import asyncio
import signal
from collections.abc import Coroutine, Iterator
from contextlib import contextmanager
from subprocess import CalledProcessError
from typing import Any


@contextmanager
def cancel_on_sigterm(*, include_sigint: bool = False) -> Iterator[None]:
    """Cancel the running sample once, preserving ordinary asyncio Ctrl+C."""
    loop = asyncio.get_running_loop()
    task = asyncio.current_task()
    assert task is not None
    stopping = False

    def stop() -> None:
        nonlocal stopping
        if not stopping:
            stopping = True
            task.cancel()

    signals = (signal.SIGTERM, signal.SIGINT) if include_sigint else (signal.SIGTERM,)
    for signum in signals:
        loop.add_signal_handler(signum, stop)
    try:
        yield
    except asyncio.CancelledError:
        if not stopping:
            raise
    except CalledProcessError as exc:
        status = 128 - exc.returncode if exc.returncode < 0 else exc.returncode or 1
        raise SystemExit(status) from None
    finally:
        for signum in signals:
            loop.remove_signal_handler(signum)


def run_with_signal_shutdown(app: Coroutine[Any, Any, None]) -> None:
    """Run a sample app or model launcher with one graceful stop on SIGINT or SIGTERM."""
    async def run() -> None:
        with cancel_on_sigterm(include_sigint=True):
            await app

    asyncio.run(run())
