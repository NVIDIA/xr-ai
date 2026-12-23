# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Readiness and shutdown helpers for the pip and Docker vLLM backends."""
from __future__ import annotations

import contextlib
import http.client
import os
import signal
import socket
import time
import urllib.request
from collections.abc import Callable, Iterator
from pathlib import Path


class BackendExited(SystemExit):
    """The owned backend exited before readiness."""


class Shutdown(SystemExit):
    """A termination signal interrupted the service."""


class _ShutdownRequest:
    def __init__(self) -> None:
        self.signum: int | None = None

    def request(self, signum: int, _frame: object) -> None:
        # Deferring interruption lets an in-flight acquisition record its
        # resource before cleanup, and repeated signals cannot interrupt it.
        if self.signum is None:
            self.signum = signum

    def check(self) -> None:
        if self.signum is not None:
            raise Shutdown(128 + self.signum)

    def wait(self, seconds: float) -> None:
        deadline = time.monotonic() + seconds
        while True:
            self.check()
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return
            time.sleep(min(remaining, 0.2))


@contextlib.contextmanager
def shutdown_signals() -> Iterator[_ShutdownRequest]:
    requested = _ShutdownRequest()
    previous = {}
    try:
        for sig in (signal.SIGINT, signal.SIGTERM):
            previous[sig] = signal.signal(sig, requested.request)
        yield requested
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)


@contextlib.contextmanager
def ready_marker(path: Path | None) -> Iterator[None]:
    """Publish readiness while serving and leave any replacement marker alone."""
    if path is None:
        yield
        return
    with path.open("x") as marker:
        try:
            yield
        finally:
            with contextlib.suppress(FileNotFoundError):
                if os.path.samestat(os.fstat(marker.fileno()), path.lstat()):
                    path.unlink()


def require_free_port(host: str, port: int) -> None:
    """Fail startup if the requested address or readiness port is occupied."""
    # The readiness probe uses loopback even if the configured host differs.
    # Reject an occupied probe address before it can announce false readiness.
    addresses = dict.fromkeys((host, "127.0.0.1"))
    for address in addresses:
        try:
            for family, socktype, proto, _, endpoint in socket.getaddrinfo(
                address, port, type=socket.SOCK_STREAM, flags=socket.AI_PASSIVE,
            ):
                with socket.socket(family, socktype, proto) as listener:
                    listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                    listener.bind(endpoint)
        except OSError as exc:
            raise RuntimeError(f"cannot serve vLLM on {address}:{port}: {exc}") from exc


def health_url(host: str, port: int) -> str:
    """Probe the loopback endpoint for the service's /health route."""
    del host
    return f"http://127.0.0.1:{port}/health"


_HEALTH_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def health_ok(url: str, timeout: float = 3.0) -> bool:
    try:
        with _HEALTH_OPENER.open(url, timeout=timeout) as response:
            return response.status == 200
    except (OSError, http.client.HTTPException):
        return False


def wait_until_healthy(
    url: str,
    *,
    is_alive: Callable[[], bool],
    shutdown: _ShutdownRequest,
    poll_s: float = 2.0,
) -> None:
    """Wait for /health to return 200 while the owned backend is alive."""
    while True:
        shutdown.check()
        if not is_alive():
            shutdown.check()
            raise BackendExited(1)
        if health_ok(url, timeout=2.0):
            shutdown.check()
            if is_alive():
                return
        shutdown.wait(poll_s)
