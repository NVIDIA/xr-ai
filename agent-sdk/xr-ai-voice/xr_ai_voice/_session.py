# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Media lifecycle for the runtime voice agent."""
from __future__ import annotations

import asyncio
import contextlib
import signal
from collections.abc import Awaitable, Callable, Coroutine, Iterable, Mapping
from pathlib import Path
from typing import Any

from loguru import logger
from pipecat.pipeline.runner import PipelineRunner
from xr_ai_hub import ProcessorEndpoint
from xr_ai_models import STTService, TTSService
from xr_ai_voicegate import VoiceGateConfig

from ._pipeline import _build_voice_pipeline
from ._processors.io import _VoiceIOProcessor
from ._processors.vad_stt import VadConfig
from ._readiness import ProbeFn, wait_for_services
from ._speaker_client import _wait_for_speaker_asr
from ._transport import HubVoiceTransport
from ._types import UpdateCombiner, VoiceInputSink, VoiceResponse

_STATUS_REANNOUNCE_INTERVAL_S = 2.0


async def _reannounce_status(transport: HubVoiceTransport) -> None:
    """Periodically re-send the endpoint's current agent state to clients."""
    while True:
        await asyncio.sleep(_STATUS_REANNOUNCE_INTERVAL_S)
        try:
            await transport.endpoint.republish_statuses()
        except Exception:
            logger.opt(exception=True).warning("agent-status reannouncement failed")


class _VoiceSession:
    """Private media engine owned by :class:`VoiceAgent`."""

    def __init__(
        self,
        *,
        stt: STTService | None,
        tts: TTSService,
        vad: VadConfig,
        voice_gate: VoiceGateConfig,
        probes: Mapping[str, ProbeFn] | None = None,
        ready_file: Path | None = None,
        closeables: Iterable[Any] = (),
        text_topic: str = "agent.response",
        idle_timeout_secs: float | None = None,
        transport: HubVoiceTransport | None = None,
        install_signal_handlers: bool = True,
        speaker_base_url: str | None = None,
    ) -> None:
        if (stt is None) == (speaker_base_url is None):
            raise ValueError("voice input needs exactly one of stt (batch STT) or speaker_base_url (speaker ASR)")
        self.stt = stt
        self.speaker_base_url = speaker_base_url
        self.tts = tts
        self.vad = vad
        self.voice_gate = voice_gate
        self.probes = dict(probes or {})
        self.ready_file = ready_file
        self.closeables = tuple(closeables)
        self.text_topic = text_topic
        self.idle_timeout_secs = idle_timeout_secs
        self._transport = transport
        self.install_signal_handlers = install_signal_handlers
        self._request_stop: Callable[[], None] | None = None
        self._stop_requested = False
        self._stop_event = asyncio.Event()
        self._cancel_tasks: set[asyncio.Task[None]] = set()
        self._io_processor: _VoiceIOProcessor | None = None
        self._closed = False
        self._speaker_ready = False

    @property
    def transport(self) -> HubVoiceTransport:
        """Return the transport, constructing the default only when needed."""
        if self._transport is None:
            self._transport = HubVoiceTransport()
        return self._transport

    @property
    def endpoint(self) -> ProcessorEndpoint:
        """Return the hub endpoint after readiness has initialized the transport."""

        if self._transport is None:
            raise RuntimeError("voice session endpoint is not ready")
        return self._transport.endpoint

    @property
    def is_running(self) -> bool:
        """Whether the session currently accepts voice or text queries."""
        return self._io_processor is not None

    async def __aenter__(self) -> "_VoiceSession":
        if self._closed:
            raise RuntimeError("voice session is closed")
        try:
            # A stop request ends the startup waits at once; run() then returns.
            if await self._unless_stopped(wait_for_services(self.probes)):
                await self._unless_stopped(self._wait_for_speaker_asr())
            _ = self.transport
        except BaseException:
            await self.close()
            raise
        return self

    async def _unless_stopped(self, wait: Coroutine[Any, Any, None]) -> bool:
        """Await a startup wait; return False when a stop request ends it first."""
        wait_task = asyncio.create_task(wait)
        stop_task = asyncio.create_task(self._stop_event.wait())
        try:
            await asyncio.wait((wait_task, stop_task), return_when=asyncio.FIRST_COMPLETED)
        finally:
            for task in (wait_task, stop_task):
                task.cancel()
            await asyncio.gather(wait_task, stop_task, return_exceptions=True)
        if wait_task.cancelled():
            return False
        wait_task.result()
        return True

    async def _wait_for_speaker_asr(self) -> None:
        if self.speaker_base_url is not None and not self._speaker_ready:
            await _wait_for_speaker_asr(self.speaker_base_url, self.voice_gate._speaker.timeout_s)
            self._speaker_ready = True

    async def run(
        self,
        input_sink: VoiceInputSink,
        *,
        on_transcript: Callable[[str, str, int], Awaitable[None]] | None = None,
        on_participant_joined: Callable[[str], Awaitable[None] | None] | None = None,
        on_participant_left: Callable[[str], Awaitable[None] | None] | None = None,
        on_interrupted: Callable[[str | None], Awaitable[None] | None] | None = None,
        interrupt_on_supersede: bool = False,
        combiner: UpdateCombiner | None = None,
    ) -> None:
        """Run media input/output until the pipeline exits."""
        if self._io_processor is not None:
            raise RuntimeError("voice session is already running")
        if not await self._unless_stopped(self._wait_for_speaker_asr()) or self._stop_requested:
            return
        logger.info("speech backend={} conversation_controls={}",
                    "diarization" if self.speaker_base_url else "ordinary STT (no speaker filtering)",
                    self.voice_gate._conversation is not None)
        io_processor = _VoiceIOProcessor(
            input_sink,
            transport=self.transport,
            on_participant_joined=on_participant_joined,
            on_participant_left=on_participant_left,
            on_interrupted=on_interrupted,
            interrupt_on_supersede=interrupt_on_supersede,
            combiner=combiner,
        )
        _, task = _build_voice_pipeline(
            transport=self.transport,
            stt=self.stt,
            tts=self.tts,
            io_processor=io_processor,
            vad_cfg=self.vad,
            voice_gate_cfg=self.voice_gate,
            on_final_transcript=on_transcript,
            text_topic=self.text_topic,
            idle_timeout_secs=self.idle_timeout_secs,
            speaker_base_url=self.speaker_base_url,
        )
        self._io_processor = io_processor
        loop = asyncio.get_running_loop()
        cancel_requested = False

        def request_cancel() -> None:
            nonlocal cancel_requested
            if cancel_requested:
                return
            cancel_task = asyncio.create_task(task.cancel())
            cancel_requested = True
            self._cancel_tasks.add(cancel_task)
            cancel_task.add_done_callback(self._cancel_tasks.discard)

        self._request_stop = request_cancel
        installed: list[signal.Signals] = []
        for sig in (signal.SIGINT, signal.SIGTERM) if self.install_signal_handlers else ():
            try:
                loop.add_signal_handler(sig, request_cancel)
            except NotImplementedError:
                continue
            installed.append(sig)
        # The session owns signal registration. Pipecat's default SIGINT
        # handler would otherwise replace the session's or the application's.
        runner_task = asyncio.create_task(
            PipelineRunner(handle_sigint=False, handle_sigterm=False).run(task),
            name="voice-session-pipeline",
        )
        started_task = asyncio.create_task(
            self.transport.wait_until_started(),
            name="voice-session-input-start",
        )
        status_task: asyncio.Task | None = None
        try:
            done, _ = await asyncio.wait(
                (runner_task, started_task),
                return_when=asyncio.FIRST_COMPLETED,
            )
            if runner_task in done:
                _ = await runner_task
                return
            _ = await started_task
            if self.ready_file:
                self.ready_file.touch()
            await self.transport.endpoint.mark_ready()
            status_task = asyncio.create_task(
                _reannounce_status(self.transport),
                name="voice-session-status",
            )
            _ = await runner_task
        except BaseException:
            if not runner_task.done():
                await task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    _ = await runner_task
            raise
        finally:
            if status_task is not None:
                status_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    _ = await status_task
            if not started_task.done():
                started_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                _ = await started_task
            self._io_processor = None
            self._request_stop = None
            for sig in installed:
                loop.remove_signal_handler(sig)

    def request_stop(self) -> None:
        """Ask the session to stop; call on the event loop thread.

        A stop during startup ends the probe and speaker-ASR waits at once, and
        ``run`` then returns without starting the pipeline. After the session
        closed it has no effect.
        """
        if self._closed:
            return
        self._stop_requested = True
        self._stop_event.set()
        if self._request_stop is not None:
            self._request_stop()

    async def enqueue_query(
        self,
        participant_id: str,
        text: str,
        *,
        pts_us: int | None = None,
    ) -> None:
        """Submit typed text through the active participant-aware voice path."""
        if self._io_processor is None:
            raise RuntimeError("voice session is not running")
        await self._io_processor.enqueue_query(
            participant_id,
            text,
            pts_us=pts_us,
        )

    async def enqueue_reply(
        self,
        participant_id: str,
        response: VoiceResponse,
        *,
        request_id: str,
        pts_us: int | None = None,
    ) -> None:
        """Queue a finite or incremental reply on the active participant voice path."""

        if self._io_processor is None:
            raise RuntimeError("voice session is not running")
        await self._io_processor.enqueue_reply(
            participant_id,
            response,
            request_id=request_id,
            pts_us=pts_us,
        )

    async def enqueue_update(
        self,
        participant_id: str,
        text: str,
        *,
        source: str,
        urgent: bool = False,
        pts_us: int | None = None,
    ) -> None:
        """Queue unprompted output on the active participant voice path."""

        if self._io_processor is None:
            raise RuntimeError("voice session is not running")
        await self._io_processor.enqueue_update(
            participant_id,
            text,
            urgent=urgent,
            source=source,
            pts_us=pts_us,
        )

    async def replace_pending_update(self, participant_id: str, text: str, *, source: str) -> None:
        """Revise one producer's queued nonurgent notice without replaying heard output."""
        if self._io_processor is None:
            raise RuntimeError("voice session is not running")
        await self._io_processor.replace_pending_update(participant_id, text, source=source)

    async def withdraw_updates(self, participant_id: str, *, source: str) -> None:
        """Drop one producer's queued updates that have not started playing."""

        if self._io_processor is None:
            raise RuntimeError("voice session is not running")
        await self._io_processor.withdraw_updates(participant_id, source=source)

    async def __aexit__(self, *_exc: Any) -> None:
        await self.close()

    async def close(self) -> None:
        """Release transport and model clients; safe to call without a context manager."""
        if self._closed:
            return
        self._closed = True
        if self._transport is not None:
            self._transport.shutdown()
        seen: set[int] = set()
        for service in (self.stt, self.tts, *self.closeables):
            if id(service) in seen:
                continue
            seen.add(id(service))
            close = getattr(service, "close", None)
            if close is None:
                continue
            try:
                await close()
            except Exception:
                logger.opt(exception=True).warning("service close failed")
