# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Scope, ownership, and cancellation with real foreground commands."""

import asyncio
import os
import signal
import subprocess
import sys
import threading

import pytest
from xr_ai_launcher import Process, _stack, run_stack

pytestmark = pytest.mark.integration

_SERVICE = """
import os, signal, sys, time
from pathlib import Path
root = Path(sys.argv[1])
mode = sys.argv[2]
def stop(*_):
    (root / "stopping").touch()
    if mode == "stuck":
        return
    if mode in {"startup", "runtime"}:
        while not (root / "finish-shutdown").exists():
            time.sleep(.01)
    (root / "stopped").touch()
    raise SystemExit(0)
signal.signal(signal.SIGTERM, stop)
signal.alarm(15)
pending_pid = root / "pid.pending"
pending_pid.write_text(str(os.getpid()))
pending_pid.replace(root / "pid")
if mode not in {"startup", "timed"}:
    Path(sys.argv[-1]).touch()
while True:
    signal.pause()
"""


@pytest.fixture(autouse=True)
def no_credentials(monkeypatch):
    monkeypatch.setattr(_stack, "load_credentials", lambda: None)


def service(directory, mode="normal"):
    return Process("owned", (sys.executable, "-c", _SERVICE, str(directory), mode))


async def wait_for(path):
    async with asyncio.timeout(5):
        while not path.exists():
            await asyncio.sleep(.01)


def assert_reaped(directory):
    with pytest.raises(ProcessLookupError):
        os.kill(int((directory / "pid").read_text()), 0)


@pytest.mark.parametrize("mode", ["startup", "runtime", "stuck"])
async def test_cancellation_during_start_or_run_and_repeated_while_stopping(tmp_path, monkeypatch, mode):
    if mode == "stuck":
        monkeypatch.setattr(_stack, "_STOP_TIMEOUT", 2)
    entered = asyncio.Event()

    async def app():
        async with run_stack([service(tmp_path, mode)]):
            entered.set()
            try:
                await asyncio.Future()
            finally:
                # The application can still use the dependency when it unwinds.
                assert not (tmp_path / "stopping").exists()
                os.kill(int((tmp_path / "pid").read_text()), 0)

    task = asyncio.create_task(app())
    finish_shutdown = tmp_path / "finish-shutdown"
    try:
        await wait_for(tmp_path / "pid")
        if mode != "startup":
            await asyncio.wait_for(entered.wait(), 5)
        task.cancel()
        await wait_for(tmp_path / "stopping")
        assert not task.done()
        task.cancel()
        finish_shutdown.touch()
        with pytest.raises(asyncio.CancelledError):
            await task
    finally:
        finish_shutdown.touch()
        if not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
    assert entered.is_set() == (mode != "startup")
    assert (tmp_path / "stopped").exists() == (mode != "stuck")
    assert_reaped(tmp_path)


@pytest.mark.parametrize("fail", [False, True])
async def test_inline_exit_and_error_leave_external_process_and_signals_alone(tmp_path, fail):
    handlers = [signal.getsignal(sig) for sig in (signal.SIGINT, signal.SIGTERM)]
    with subprocess.Popen([sys.executable, "-c", "import time; time.sleep(15)"]) as external:
        try:
            processes = [Process("external", tmp_path / "external", launch_mode="reuse"), service(tmp_path)]

            async def app():
                async with run_stack(processes) as result:
                    assert result is None
                    assert handlers == [signal.getsignal(s) for s in (signal.SIGINT, signal.SIGTERM)]
                    if fail:
                        raise ValueError("application failure")

            if fail:
                with pytest.raises(ValueError, match="application failure"):
                    await app()
            else:
                await app()
            assert external.poll() is None
            assert (tmp_path / "stopped").exists()
            assert_reaped(tmp_path)
        finally:
            external.terminate()


async def test_caller_can_bound_readiness_without_leaking_dependencies(tmp_path):
    loop = asyncio.get_running_loop()
    with pytest.raises(TimeoutError):
        async with asyncio.timeout(None) as deadline, asyncio.TaskGroup() as tasks:
            async def expire_after_spawn():
                await wait_for(tmp_path / "pid")
                deadline.reschedule(loop.time())

            tasks.create_task(expire_after_spawn())
            async with run_stack([service(tmp_path, "timed")]):
                pytest.fail("unready service entered")
    assert_reaped(tmp_path)


async def test_startup_failure_reaps_predecessor(tmp_path):
    with pytest.raises(FileNotFoundError):
        async with run_stack([service(tmp_path), Process("missing", str(tmp_path / "absent"))]):
            pytest.fail("unavailable service entered")
    assert (tmp_path / "stopped").is_file()
    assert_reaped(tmp_path)


async def test_child_failure_cancels_app_then_reaps_healthy_dependency(tmp_path):
    other = tmp_path / "other"
    other.mkdir()
    crashing = Process("crashing", service(other).command)
    with pytest.raises(subprocess.CalledProcessError) as error:
        async with asyncio.timeout(5), run_stack([service(tmp_path), crashing]):
            os.kill(int((other / "pid").read_text()), signal.SIGKILL)
            try:
                await asyncio.Future()
            finally:
                assert not (tmp_path / "stopping").exists()
    assert error.value.returncode == -signal.SIGKILL
    assert_reaped(tmp_path)
    assert_reaped(other)


async def test_child_failure_unwinds_app_before_draining_held_output(tmp_path, monkeypatch):
    other = tmp_path / "other"
    other.mkdir()
    reader_held = threading.Event()
    release_reader = threading.Event()
    events = []
    forward = _stack._forward
    drain = _stack._drain_output_readers
    summary = _stack._emit_failure_summary

    def held_forward(stream, prefix, **kwargs):
        if prefix == "[crashing]":
            reader_held.set()
            release_reader.wait()
        forward(stream, prefix, **kwargs)

    def checked_drain(readers):
        events.append("drain")
        # Release even on a regression so the test cannot strand reader threads.
        release_reader.set()
        drain(readers)

    def checked_summary(*args, **kwargs):
        events.append("summary")
        assert_reaped(tmp_path)
        assert_reaped(other)
        summary(*args, **kwargs)

    monkeypatch.setattr(_stack, "_forward", held_forward)
    monkeypatch.setattr(_stack, "_drain_output_readers", checked_drain)
    monkeypatch.setattr(_stack, "_emit_failure_summary", checked_summary)
    crashing = Process("crashing", service(other).command)
    try:
        with pytest.raises(subprocess.CalledProcessError) as error:
            async with asyncio.timeout(5), run_stack([service(tmp_path), crashing]):
                assert await asyncio.to_thread(reader_held.wait, 5)
                os.kill(int((other / "pid").read_text()), signal.SIGKILL)
                try:
                    await asyncio.Future()
                finally:
                    events.append("app cleanup")
                    assert not release_reader.is_set()
                    assert not (tmp_path / "stopping").exists()
                    os.kill(int((tmp_path / "pid").read_text()), 0)
                    release_reader.set()
        assert error.value.returncode == -signal.SIGKILL
        assert events == ["app cleanup", "drain", "summary"]
    finally:
        release_reader.set()


@pytest.mark.parametrize("status", [0, 37])
async def test_already_reaped_child_exit_cannot_be_lost_on_app_return(tmp_path, status, monkeypatch):
    reaped = threading.Event()
    publish = threading.Event()
    child_pid = None
    waitpid = os.waitpid

    def pause_after_reap(pid, options):
        result = waitpid(pid, options)
        if result[0] == child_pid:
            # The kernel has reaped the child, but Popen.wait() has not yet
            # received the status. Keep that interval open across app return.
            reaped.set()
            publish.wait(timeout=5)
        return result

    monkeypatch.setattr(os, "waitpid", pause_after_reap)
    command = (
        sys.executable, "-c",
        "import os, sys, time; from pathlib import Path; "
        "root = Path(sys.argv[1]); (root / 'pid').write_text(str(os.getpid())); "
        "Path(sys.argv[-1]).touch()\n"
        "while not (root / 'release').exists(): time.sleep(.01)\n"
        "sys.exit(int(sys.argv[2]))",
        str(tmp_path), str(status),
    )
    try:
        with pytest.raises(subprocess.CalledProcessError) as error:
            async with run_stack([Process("early", command)]):
                child_pid = int((tmp_path / "pid").read_text())
                (tmp_path / "release").touch()
                assert reaped.wait(timeout=5)
                asyncio.get_running_loop().call_soon(publish.set)
    finally:
        publish.set()
    assert error.value.returncode == status
