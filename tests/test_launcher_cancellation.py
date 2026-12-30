# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Scope, ownership, and cancellation with real foreground commands."""

import asyncio
import gc
import os
import signal
import subprocess
import sys
import threading
import weakref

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


@pytest.fixture
def release_and_observe_exit(tmp_path, monkeypatch):
    # Block the loop until the child has definitely exited. Prefer leaving
    # its status for the launcher to collect where the OS supports that.
    spawn = _stack._spawn
    processes = []

    def capture(*args):
        child = spawn(*args)
        processes.append(child.process)
        return child

    monkeypatch.setattr(_stack, "_spawn", capture)

    def release(status):
        process, = processes
        (tmp_path / "release").touch()
        if hasattr(os, "waitid"):
            result = os.waitid(os.P_PID, process.pid, os.WEXITED | os.WNOWAIT)
            assert result.si_code == os.CLD_EXITED and result.si_status == status
        else:
            assert process.wait(timeout=5) == status

    return release


def exiting_service(directory, status):
    return Process("early", (sys.executable, "-c", """
import os, signal, sys, time
from pathlib import Path
signal.alarm(5)
root = Path(sys.argv[1])
(root / "pid").write_text(str(os.getpid()))
Path(sys.argv[-1]).touch()
while not (root / "release").exists():
    time.sleep(.01)
sys.exit(int(sys.argv[2]))
""", str(directory), str(status)))


@pytest.mark.parametrize("status", [0, 37])
async def test_child_exit_on_app_return(tmp_path, status, release_and_observe_exit, capsys):
    with pytest.raises(subprocess.CalledProcessError) as error:
        async with run_stack([exiting_service(tmp_path, status)]):
            release_and_observe_exit(status)
    assert error.value.returncode == status
    assert capsys.readouterr().err.count("Process failure: early (runtime)") == 1
    assert_reaped(tmp_path)


async def test_exit_after_readiness_prevents_next_batch(tmp_path, monkeypatch, release_and_observe_exit, capsys):
    ready = _stack._wait_ready

    async def finish_batch(pending, children):
        assert await ready(pending, children) is None
        release_and_observe_exit(37)

    monkeypatch.setattr(_stack, "_wait_ready", finish_batch)
    with pytest.raises(subprocess.CalledProcessError) as error:
        async with run_stack([exiting_service(tmp_path, 37), Process("next", tmp_path / "missing")]):
            pytest.fail("failed startup entered the app")
    assert error.value.returncode == 37
    assert capsys.readouterr().err.count("Process failure: early (readiness)") == 1
    assert_reaped(tmp_path)


@pytest.mark.parametrize("exit_code, expected", [(0, 1), (37, 37), (-signal.SIGTERM, 143)])
def test_public_cli_reports_failed_service_without_sample_helpers(tmp_path, exit_code, expected):
    script = """
import sys
from xr_ai_launcher import Process, run_stack, run_with_signal_shutdown

async def main():
    async with run_stack([Process("worker", (sys.executable, "-c", sys.argv[1]))]):
        raise AssertionError("worker never became ready")

assert "xr_ai_sample_helpers" not in sys.modules
run_with_signal_shutdown(main())
"""
    child = f"raise SystemExit({exit_code})" if exit_code >= 0 else f"import signal; signal.raise_signal({-exit_code})"
    result = subprocess.run([sys.executable, "-I", "-c", script, child], cwd=tmp_path,
                            capture_output=True, text=True, timeout=10)
    assert result.returncode == expected, result.stderr
    assert "Process failure: worker (readiness)" in result.stderr


def test_cli_restores_previous_handlers_if_registration_fails(monkeypatch):
    from xr_ai_launcher import run_with_signal_shutdown

    signals = (signal.SIGINT, signal.SIGTERM)
    handlers = [signal.getsignal(sig) for sig in signals]
    register = asyncio.SelectorEventLoop.add_signal_handler

    def fail_second(loop, sig, callback, *args):
        if sig == signal.SIGTERM:
            raise RuntimeError("registration failed")
        register(loop, sig, callback, *args)

    monkeypatch.setattr(asyncio.SelectorEventLoop, "add_signal_handler", fail_second)
    with pytest.raises(RuntimeError, match="registration failed"):
        run_with_signal_shutdown(asyncio.sleep(0))
    assert [signal.getsignal(sig) for sig in signals] == handlers


async def test_caught_failure_does_not_disable_later_or_independent_stacks(tmp_path):
    async def fail(directory):
        directory.mkdir()
        with pytest.raises(subprocess.CalledProcessError) as error:
            async with run_stack([exiting_service(directory, 37)]):
                (directory / "release").touch()
                await asyncio.Future()
        assert error.value.returncode == 37
        assert asyncio.current_task().cancelling() == 0
        assert_reaped(directory)

    # The outer scope and its child tasks must be able to request shutdown
    # independently, even when the caller catches and retries a failed stack.
    async with asyncio.timeout(5), run_stack([]):
        await fail(tmp_path / "first")
        await fail(tmp_path / "second")
        await asyncio.gather(fail(tmp_path / "left"), fail(tmp_path / "right"))


def test_shutdown_signal_prevents_another_stack_starting(tmp_path):
    script = """
import asyncio, signal
from xr_ai_launcher import Process, run_stack, run_with_signal_shutdown

async def main():
    try:
        signal.raise_signal(signal.SIGTERM)
        await asyncio.Future()
    except asyncio.CancelledError:
        async with run_stack([Process("new", "/missing-service")]):
            raise AssertionError("shutdown must prevent another stack from starting")

run_with_signal_shutdown(main())
"""
    subprocess.run([sys.executable, "-I", "-c", script], cwd=tmp_path, check=True, timeout=10)


@pytest.mark.parametrize("failed_scope", ["inner", "outer"])
async def test_nested_stacks_preserve_failure_and_ownership(tmp_path, failed_scope):
    outer = tmp_path / "outer"
    inner = tmp_path / "inner"
    outer.mkdir()
    inner.mkdir()
    victim = tmp_path / failed_scope

    async def nested():
        async with run_stack([service(inner)]):
            os.kill(int((victim / "pid").read_text()), signal.SIGKILL)
            await asyncio.Future()

    async with asyncio.timeout(5):
        if failed_scope == "inner":
            async with run_stack([service(outer)]):
                with pytest.raises(subprocess.CalledProcessError) as error:
                    await nested()
                assert_reaped(inner)
                os.kill(int((outer / "pid").read_text()), 0)
                assert not (outer / "stopping").exists()
        else:
            with pytest.raises(subprocess.CalledProcessError) as error:
                async with run_stack([service(outer)]):
                    await nested()
            assert (inner / "stopped").exists()
    assert error.value.returncode == -signal.SIGKILL
    assert str(victim) in error.value.cmd
    assert_reaped(outer)
    assert_reaped(inner)
    assert asyncio.current_task().cancelling() == 0


async def test_supervisor_releases_timer_and_task_context_on_app_error(tmp_path, monkeypatch):
    from xr_ai_launcher import _shutdown

    references = []
    timers = []
    close = _stack._Supervisor.close

    async def observe(supervisor):
        references.append(weakref.ref(supervisor))
        timers.append(supervisor.timer)
        await close(supervisor)

    monkeypatch.setattr(_stack._Supervisor, "close", observe)

    async def independent():
        async with run_stack([service(tmp_path)]):
            assert _shutdown._current.get() is not outer
            raise LookupError("application failure")

    async with run_stack([]):
        outer = _shutdown._current.get()
        with pytest.raises(LookupError, match="application failure"):
            await asyncio.create_task(independent())
        assert _shutdown._current.get() is outer
        assert asyncio.current_task().cancelling() == 0
        assert_reaped(tmp_path)

    assert _shutdown._current.get() is None
    assert outer.owner is None
    assert timers[0].cancelled()
    # Let asyncio release the completed task and its traceback.
    await asyncio.sleep(0)
    gc.collect()
    assert all(ref() is None for ref in references)
