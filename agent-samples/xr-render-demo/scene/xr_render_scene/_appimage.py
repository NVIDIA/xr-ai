# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Own the Linux LÖVR AppImage and the renderer it forks without forwarding signals."""

import ctypes
import os
import signal
import subprocess
import sys
import time
from contextlib import suppress


def _group_alive(image: subprocess.Popen) -> bool:
    if image.poll() is None:
        return True
    # Once the AppImage exits, collect only orphans in this launch's session.
    while True:
        try:
            pid, _ = os.waitpid(-image.pid, os.WNOHANG)
        except ChildProcessError:
            return False
        if pid == 0:
            return True


def _stop(image: subprocess.Popen) -> None:
    # Leave time for the scene to unwind inside the launcher's 20s deadline.
    for sig, timeout in ((signal.SIGTERM, 5.0), (signal.SIGKILL, 2.0)):
        if not _group_alive(image):
            return
        with suppress(ProcessLookupError):
            os.killpg(image.pid, sig)
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if not _group_alive(image):
                return
            time.sleep(0.02)
    if _group_alive(image):
        raise RuntimeError(f"LÖVR group {image.pid} did not stop")


def _run(command: list[str]) -> int:
    stopping = False

    def stop(*_args):
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)
    # Adopt orphaned renderers in this helper alone, never in the scene server.
    libc = ctypes.CDLL(None, use_errno=True)
    pr_set_child_subreaper = 36
    if libc.prctl(pr_set_child_subreaper, 1, 0, 0, 0):
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error))

    image = subprocess.Popen(command, start_new_session=True)
    try:
        while not stopping and image.poll() is None:
            time.sleep(0.05)
    finally:
        _stop(image)
    return 0 if stopping else image.returncode


if __name__ == "__main__":
    sys.exit(_run(sys.argv[1:]))
