# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Contract tests for shared voice-worker lifecycle primitives."""
from __future__ import annotations

import asyncio
import gc
import os
import signal
import sys

import pytest
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineWorker
from xr_ai_voice import VadConfig
from xr_ai_voice import _session as session_module
from xr_ai_voice._session import _VoiceSession as VoiceSession
from xr_ai_voicegate import VoiceGateConfig


class _Endpoint:
    def __init__(self) -> None:
        self.statuses: list[str] = []
        self.republish_calls = 0

    def on_data(self, callback) -> None:
        self.callback = callback

    async def set_status(self, status: str) -> None:
        self.statuses.append(status)

    async def mark_ready(self) -> None:
        await self.set_status("ready")

    async def republish_statuses(self) -> None:
        self.republish_calls += 1


class _Transport:
    def __init__(self) -> None:
        self.endpoint = _Endpoint()
        self.target_participant = ""
        self.shutdown_called = False
        self.started = asyncio.Event()

    async def wait_until_started(self) -> None:
        await self.started.wait()

    def set_target_participant(self, participant_id: str) -> None:
        self.target_participant = participant_id

    def shutdown(self) -> None:
        self.shutdown_called = True


class _HandlerProcessor:
    def __init__(self) -> None:
        self.replies: list[tuple[str, object, str, int | None]] = []
        self.updates: list[tuple[str, str, bool, str | None, int | None]] = []
        self.withdrawn: list[tuple[str, str]] = []

    async def enqueue_reply(
        self,
        participant_id: str,
        response: object,
        *,
        request_id: str,
        pts_us: int | None = None,
    ) -> None:
        self.replies.append((participant_id, response, request_id, pts_us))

    async def enqueue_update(
        self,
        participant_id: str,
        text: str,
        *,
        source: str,
        urgent: bool = False,
        pts_us: int | None = None,
    ) -> None:
        self.updates.append((participant_id, text, urgent, source, pts_us))

    async def withdraw_updates(self, participant_id: str, *, source: str) -> None:
        self.withdrawn.append((participant_id, source))


class _Service:
    def __init__(self) -> None:
        self.closed = 0

    async def health(self) -> bool:
        return True

    async def close(self) -> None:
        self.closed += 1


class _PipelineTask:
    def __init__(self, on_cancel=None) -> None:
        self.cancel_calls = 0
        self._on_cancel = on_cancel

    async def cancel(self) -> None:
        self.cancel_calls += 1
        if self._on_cancel is not None:
            self._on_cancel()


async def _ignore_query(_query) -> None:
    pass


async def test_voice_session_queues_external_responses_through_active_processor() -> None:
    service = _Service()
    session = VoiceSession(
        stt=service,  # type: ignore[arg-type]
        tts=service,  # type: ignore[arg-type]
        vad=VadConfig(),
        voice_gate=VoiceGateConfig(),
    )
    processor = _HandlerProcessor()
    session._io_processor = processor  # type: ignore[assignment]  # noqa: SLF001

    await session.enqueue_reply("alice", "Done.", request_id="r1", pts_us=11)
    await session.enqueue_update("alice", "Careful.", urgent=True, source="guide", pts_us=12)
    await session.withdraw_updates("alice", source="guide")

    assert processor.replies == [("alice", "Done.", "r1", 11)]
    assert processor.updates == [("alice", "Careful.", True, "guide", 12)]
    assert processor.withdrawn == [("alice", "guide")]


async def test_voice_session_owns_readiness_ready_file_and_cleanup(
    monkeypatch,
    tmp_path,
) -> None:
    runner_started = asyncio.Event()
    runner_finished = asyncio.Event()

    class _Worker:
        async def cancel(self) -> None:
            runner_finished.set()

    class _Runner:
        async def run(self, _worker) -> None:
            runner_started.set()
            await runner_finished.wait()

    monkeypatch.setattr(
        session_module,
        "_build_voice_pipeline",
        lambda **_kwargs: (object(), _Worker()),
    )
    monkeypatch.setattr(session_module, "PipelineRunner", lambda **_kwargs: _Runner())

    stt = _Service()
    tts = _Service()
    extra = _Service()
    transport = _Transport()
    ready_file = tmp_path / "ready"
    session = VoiceSession(
        stt=stt,  # type: ignore[arg-type]
        tts=tts,  # type: ignore[arg-type]
        vad=VadConfig(),
        voice_gate=VoiceGateConfig(),
        probes={"extra": extra.health},
        ready_file=ready_file,
        closeables=(extra, extra),
        transport=transport,  # type: ignore[arg-type]
    )

    async def input_sink(_query) -> None:
        pass

    async with session:
        assert not ready_file.exists()
        run_task = asyncio.create_task(session.run(input_sink))
        await runner_started.wait()
        await asyncio.sleep(0)
        assert not ready_file.exists()

        transport.started.set()
        while not ready_file.exists():
            await asyncio.sleep(0)

        assert ready_file.exists()
        assert transport.endpoint.statuses == ["ready"]

        runner_finished.set()
        assert await run_task is None

    assert transport.shutdown_called
    assert stt.closed == 1
    assert tts.closed == 1
    assert extra.closed == 1


async def test_voice_session_reannounces_current_status(monkeypatch) -> None:
    runner_started = asyncio.Event()
    runner_finished = asyncio.Event()

    class _Runner:
        async def run(self, _worker) -> None:
            runner_started.set()
            await runner_finished.wait()

    worker = _PipelineTask(on_cancel=runner_finished.set)
    monkeypatch.setattr(
        session_module,
        "_build_voice_pipeline",
        lambda **_kwargs: (object(), worker),
    )
    monkeypatch.setattr(session_module, "PipelineRunner", lambda **_kwargs: _Runner())
    monkeypatch.setattr(session_module, "_STATUS_REANNOUNCE_INTERVAL_S", 0.01)

    service = _Service()
    transport = _Transport()
    session = VoiceSession(
        stt=service,  # type: ignore[arg-type]
        tts=service,  # type: ignore[arg-type]
        vad=VadConfig(),
        voice_gate=VoiceGateConfig(),
        transport=transport,  # type: ignore[arg-type]
    )

    async with session:
        run_task = asyncio.create_task(session.run(_ignore_query))
        await runner_started.wait()
        transport.started.set()
        for _ in range(20):
            if transport.endpoint.republish_calls:
                break
            await asyncio.sleep(0.01)

        assert transport.endpoint.statuses == ["ready"]
        assert transport.endpoint.republish_calls > 0

        runner_finished.set()
        assert await run_task is None


async def test_voice_session_allows_early_clean_pipeline_exit(monkeypatch) -> None:
    class _Runner:
        async def run(self, _worker) -> None:
            return

    worker = _PipelineTask()
    monkeypatch.setattr(
        session_module,
        "_build_voice_pipeline",
        lambda **_kwargs: (object(), worker),
    )
    monkeypatch.setattr(session_module, "PipelineRunner", lambda **_kwargs: _Runner())

    service = _Service()
    transport = _Transport()
    session = VoiceSession(
        stt=service,  # type: ignore[arg-type]
        tts=service,  # type: ignore[arg-type]
        vad=VadConfig(),
        voice_gate=VoiceGateConfig(),
        transport=transport,  # type: ignore[arg-type]
    )

    async with session:
        assert await session.run(_ignore_query) is None

    assert worker.cancel_calls == 0
    assert transport.endpoint.statuses == []


async def test_voice_session_propagates_pipeline_runner_error(monkeypatch) -> None:
    class _Runner:
        async def run(self, _worker) -> None:
            raise ValueError("runner failure")

    worker = _PipelineTask()
    monkeypatch.setattr(
        session_module,
        "_build_voice_pipeline",
        lambda **_kwargs: (object(), worker),
    )
    monkeypatch.setattr(session_module, "PipelineRunner", lambda **_kwargs: _Runner())

    service = _Service()
    session = VoiceSession(
        stt=service,  # type: ignore[arg-type]
        tts=service,  # type: ignore[arg-type]
        vad=VadConfig(),
        voice_gate=VoiceGateConfig(),
        transport=_Transport(),  # type: ignore[arg-type]
    )

    async with session:
        with pytest.raises(ValueError, match="runner failure"):
            await session.run(_ignore_query)

    assert worker.cancel_calls == 0


async def test_voice_session_cancels_pipeline_when_ready_file_touch_fails(
    monkeypatch,
) -> None:
    runner_started = asyncio.Event()
    runner_finished = asyncio.Event()

    class _Runner:
        async def run(self, _worker) -> None:
            runner_started.set()
            await runner_finished.wait()

    class _FailingReadyFile:
        def touch(self) -> None:
            raise OSError("ready file unavailable")

    worker = _PipelineTask(on_cancel=runner_finished.set)
    monkeypatch.setattr(
        session_module,
        "_build_voice_pipeline",
        lambda **_kwargs: (object(), worker),
    )
    monkeypatch.setattr(session_module, "PipelineRunner", lambda **_kwargs: _Runner())

    service = _Service()
    transport = _Transport()
    session = VoiceSession(
        stt=service,  # type: ignore[arg-type]
        tts=service,  # type: ignore[arg-type]
        vad=VadConfig(),
        voice_gate=VoiceGateConfig(),
        ready_file=_FailingReadyFile(),  # type: ignore[arg-type]
        transport=transport,  # type: ignore[arg-type]
    )

    async with session:
        run_task = asyncio.create_task(session.run(_ignore_query))
        await runner_started.wait()
        transport.started.set()
        with pytest.raises(OSError, match="ready file unavailable"):
            await run_task

    assert worker.cancel_calls == 1
    assert transport.endpoint.statuses == []


async def test_voice_session_defers_default_transport_until_explicit_probes_complete(
    monkeypatch,
) -> None:
    transports: list[_Transport] = []

    class ProbeService(_Service):
        async def health(self) -> bool:
            assert transports == []
            return True

    def make_transport() -> _Transport:
        transport = _Transport()
        transports.append(transport)
        return transport

    monkeypatch.setattr(session_module, "HubVoiceTransport", make_transport)
    session = VoiceSession(
        stt=_Service(),  # type: ignore[arg-type]
        tts=_Service(),  # type: ignore[arg-type]
        vad=VadConfig(),
        voice_gate=VoiceGateConfig(),
        probes={"warmup": ProbeService().health},
    )

    assert transports == []
    with pytest.raises(RuntimeError, match="not ready"):
        _ = session.endpoint
    async with session:
        assert session.transport is transports[0]

    assert transports[0].shutdown_called


async def test_voice_session_cleans_up_when_readiness_fails(monkeypatch) -> None:
    class FailingService(_Service):
        async def health(self) -> bool:
            raise RuntimeError("unavailable")

    transports: list[_Transport] = []
    monkeypatch.setattr(
        session_module,
        "HubVoiceTransport",
        lambda: transports.append(_Transport()),
    )
    stt = FailingService()
    tts = _Service()
    session = VoiceSession(
        stt=stt,  # type: ignore[arg-type]
        tts=tts,  # type: ignore[arg-type]
        vad=VadConfig(),
        voice_gate=VoiceGateConfig(),
        probes={"capability": stt.health},
    )

    with pytest.raises(RuntimeError, match="unavailable"):
        async with session:
            pass
    await session.close()

    assert transports == []
    assert stt.closed == 1
    assert tts.closed == 1


async def test_voice_session_starts_without_checking_model_health() -> None:
    class UnavailableService(_Service):
        async def health(self) -> bool:
            raise AssertionError("model health must not gate worker startup")

    transport = _Transport()
    async with VoiceSession(
        stt=UnavailableService(),
        tts=UnavailableService(),
        vad=VadConfig(),
        voice_gate=VoiceGateConfig(),
        transport=transport,
    ) as session:
        assert session.transport is transport
    assert transport.shutdown_called


def _stoppable_pipeline(monkeypatch):
    stopped = asyncio.Event()
    task = _PipelineTask(on_cancel=stopped.set)

    class _Runner:
        async def run(self, _worker) -> None:
            await stopped.wait()

    monkeypatch.setattr(
        session_module, "_build_voice_pipeline", lambda **_kwargs: (object(), task)
    )
    monkeypatch.setattr(session_module, "PipelineRunner", lambda **_kwargs: _Runner())
    return task


def _session(**kwargs) -> VoiceSession:
    transport = _Transport()
    transport.started.set()
    return VoiceSession(
        stt=_Service(),  # type: ignore[arg-type]
        tts=_Service(),  # type: ignore[arg-type]
        vad=VadConfig(),
        voice_gate=VoiceGateConfig(),
        transport=transport,  # type: ignore[arg-type]
        **kwargs,
    )


async def _until_running(session: VoiceSession) -> None:
    async def running() -> None:
        while not session.is_running:
            await asyncio.sleep(0)
    await asyncio.wait_for(running(), timeout=5)


def _record_signal_handlers(monkeypatch) -> list[tuple[str, object]]:
    loop = asyncio.get_running_loop()
    calls: list[tuple[str, object]] = []
    monkeypatch.setattr(
        loop, "add_signal_handler", lambda sig, *_a: calls.append(("add", sig))
    )
    monkeypatch.setattr(
        loop, "remove_signal_handler", lambda sig: calls.append(("remove", sig))
    )
    return calls


async def test_voice_session_installs_signal_handlers_by_default(monkeypatch) -> None:
    task = _stoppable_pipeline(monkeypatch)
    calls = _record_signal_handlers(monkeypatch)
    async with _session() as session:
        run_task = asyncio.create_task(session.run(_ignore_query))
        await _until_running(session)
        session.request_stop()
        await run_task
    assert {s for kind, s in calls if kind == "add"} == {
        session_module.signal.SIGINT,
        session_module.signal.SIGTERM,
    }
    assert task.cancel_calls == 1


async def test_voice_session_leaves_signal_handlers_alone_when_disabled(
    monkeypatch,
) -> None:
    task = _stoppable_pipeline(monkeypatch)
    calls = _record_signal_handlers(monkeypatch)
    async with _session(install_signal_handlers=False) as session:
        run_task = asyncio.create_task(session.run(_ignore_query))
        await _until_running(session)
        session.request_stop()
        session.request_stop()
        await run_task
    assert calls == []
    assert task.cancel_calls == 1


@pytest.mark.skipif(sys.platform == "win32", reason="requires POSIX signal handlers")
@pytest.mark.parametrize("signum", [signal.SIGINT, signal.SIGTERM])
@pytest.mark.parametrize("install_signal_handlers", [False, True])
async def test_voice_session_honors_signal_ownership_with_real_runner(
    monkeypatch,
    signum: signal.Signals,
    install_signal_handlers: bool,
) -> None:
    started = asyncio.Event()
    application_stopped = asyncio.Event()
    pipeline = Pipeline([])
    worker = PipelineWorker(pipeline, idle_timeout_secs=None)

    @worker.event_handler("on_pipeline_started")
    async def on_pipeline_started(_worker, _frame) -> None:
        started.set()

    monkeypatch.setattr(
        session_module, "_build_voice_pipeline", lambda **_kwargs: (pipeline, worker)
    )
    loop = asyncio.get_running_loop()
    async with _session(install_signal_handlers=install_signal_handlers) as session:

        def stop_from_application() -> None:
            application_stopped.set()
            session.request_stop()

        loop.add_signal_handler(signum, stop_from_application)
        run_task = asyncio.create_task(session.run(_ignore_query))
        try:
            await asyncio.wait_for(started.wait(), timeout=5)
            os.kill(os.getpid(), signum)
            await asyncio.wait_for(asyncio.shield(run_task), timeout=5)
            assert application_stopped.is_set() is not install_signal_handlers
        finally:
            try:
                session.request_stop()
                await asyncio.wait_for(run_task, timeout=5)
            finally:
                loop.remove_signal_handler(signum)


async def test_voice_session_stop_before_run_skips_the_pipeline(monkeypatch) -> None:
    monkeypatch.setattr(session_module, "_build_voice_pipeline",
                        lambda **_kwargs: pytest.fail("pipeline built after stop"))
    async with _session(install_signal_handlers=False) as session:
        session.request_stop()
        await asyncio.wait_for(session.run(_ignore_query), timeout=5)
        assert not session.is_running


@pytest.mark.parametrize("waiting_on", ["probes", "speaker ASR"])
async def test_voice_session_stop_ends_startup_waits_promptly(monkeypatch, waiting_on) -> None:
    waiting = asyncio.Event()

    async def never_ready() -> bool:
        waiting.set()
        return False

    async def speaker_never_ready(*_args) -> None:
        waiting.set()
        await asyncio.Event().wait()

    monkeypatch.setattr(session_module, "_wait_for_speaker_asr", speaker_never_ready)
    monkeypatch.setattr(session_module, "_build_voice_pipeline",
                        lambda **_kwargs: pytest.fail("pipeline built after stop"))
    transport = _Transport()
    if waiting_on == "probes":
        session = VoiceSession(stt=_Service(), tts=_Service(), vad=VadConfig(), voice_gate=VoiceGateConfig(),
                               probes={"model": never_ready}, transport=transport)  # type: ignore[arg-type]
    else:
        session = VoiceSession(stt=None, speaker_base_url="http://127.0.0.1:8102", tts=_Service(),
                               vad=VadConfig(), voice_gate=VoiceGateConfig(),
                               transport=transport)  # type: ignore[arg-type]
    entering = asyncio.create_task(session.__aenter__())
    try:
        await asyncio.wait_for(waiting.wait(), timeout=5)
        session.request_stop()
        await asyncio.wait_for(entering, timeout=1)
        await asyncio.wait_for(session.run(_ignore_query), timeout=1)
        assert not session.is_running
    finally:
        entering.cancel()
        await asyncio.gather(entering, return_exceptions=True)
        await session.close()


async def test_voice_session_owns_cancel_task_until_done(monkeypatch) -> None:
    release = asyncio.Event()
    stopped = asyncio.Event()

    class _SlowTask(_PipelineTask):
        async def cancel(self) -> None:
            await release.wait()
            stopped.set()

    class _Runner:
        async def run(self, _worker) -> None:
            await stopped.wait()

    monkeypatch.setattr(
        session_module, "_build_voice_pipeline", lambda **_kw: (object(), _SlowTask())
    )
    monkeypatch.setattr(session_module, "PipelineRunner", lambda **_kwargs: _Runner())
    async with _session(install_signal_handlers=False) as session:
        run_task = asyncio.create_task(session.run(_ignore_query))
        await _until_running(session)
        session.request_stop()
        # The session holds the only reference to the pending cancellation.
        gc.collect()
        await asyncio.sleep(0)
        assert not run_task.done()
        release.set()
        await asyncio.wait_for(run_task, timeout=5)
    assert stopped.is_set()


async def test_voice_session_request_stop_after_close_is_a_no_op(monkeypatch) -> None:
    task = _stoppable_pipeline(monkeypatch)
    session = _session(install_signal_handlers=False)
    async with session:
        run_task = asyncio.create_task(session.run(_ignore_query))
        await _until_running(session)
        session.request_stop()
        await asyncio.wait_for(run_task, timeout=5)
    session.request_stop()
    await asyncio.sleep(0)
    assert task.cancel_calls == 1
    with pytest.raises(RuntimeError, match="closed"):
        await session.__aenter__()
