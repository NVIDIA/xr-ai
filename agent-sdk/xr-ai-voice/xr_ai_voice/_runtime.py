# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Bidirectional agent-runtime boundary for participant-aware voice."""

from __future__ import annotations

import asyncio
from builtins import BaseExceptionGroup
from collections.abc import AsyncIterator, Awaitable, Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import nemo_relay
from loguru import logger
from pydantic import BaseModel, ConfigDict, Field
from xr_ai_hub import DataMessage
from xr_ai_hub._capture import CAPTURE_STT_TOPIC
from xr_ai_interaction import Interrupted, ParticipantJoined, ParticipantLeft, ResponseOutput, UserQuery
from xr_ai_models import ModelsConfig, STTService, TTSService, make_stt
from xr_ai_models._config import KIND_SPEAKER_STREAM
from xr_ai_runtime import Agent, AgentRuntime, RuntimeContext, Topic, subscribe
from xr_ai_voicegate import VoiceGateConfig

from ._processors import VadConfig
from ._session import _VoiceSession
from ._transport import HubVoiceTransport
from ._types import VoiceQuery

_OPEN_STREAM_CAPACITY = 1024
_CLOSED_STREAM_CAPACITY = 1024
_TRANSCRIPT_CAPACITY = 32


class VoiceStreamClosedError(ValueError):
    """Raised when output targets a voice stream the consumer already closed."""


class VoiceTranscript(BaseModel):
    """One final STT result emitted before voice-gate filtering."""

    model_config = ConfigDict(extra="forbid")

    text: str = Field(min_length=1)
    """Final text returned by STT before voice-gate filtering."""

    timestamp_us: int = Field(ge=0)
    """Speech presentation time as Unix microseconds."""


VOICE_TRANSCRIPT_TOPIC = Topic("voice.transcript", VoiceTranscript)
"""Non-empty final STT results queued for publication before gate filtering.

Delivery is best effort: the bounded queue drops its oldest pending item on
overflow, and shutdown discards queued items that have not been published.
"""

VOICE_OUTPUT_TOPIC = Topic("voice.output", ResponseOutput, telemetry="none")
"""Finite or incremental responses consumed by :class:`VoiceAgent`."""


@dataclass(slots=True)
class _ResponseTrace:
    participant_id: str
    source: str
    response_id: str
    correlation_id: str
    timestamp_us: int
    started_at: datetime = field(default_factory=lambda: datetime.now(UTC))
    fragments: list[str] = field(default_factory=list)


class _ResponseStream(AsyncIterator[str]):
    def __init__(
        self,
        capacity: int,
        on_close: Callable[[_ResponseStream], None],
        idle_timeout_s: float,
    ) -> None:
        self.queue: asyncio.Queue[str] = asyncio.Queue(maxsize=capacity)
        self.closed = asyncio.Event()
        self._on_close = on_close
        self._idle_timeout_s = idle_timeout_s

    async def send(self, text: str) -> None:
        if not text or self.closed.is_set():
            return
        queued = asyncio.create_task(self.queue.put(text))
        closed = asyncio.create_task(self.closed.wait())
        try:
            done, _ = await asyncio.wait(
                (queued, closed),
                return_when=asyncio.FIRST_COMPLETED,
            )
            if closed in done and not queued.done():
                queued.cancel()
        finally:
            if not queued.done():
                queued.cancel()
            if not closed.done():
                closed.cancel()
            await asyncio.gather(queued, closed, return_exceptions=True)

    def __aiter__(self) -> AsyncIterator[str]:
        return self

    async def __anext__(self) -> str:
        if not self.queue.empty():
            return self.queue.get_nowait()
        if self.closed.is_set():
            raise StopAsyncIteration
        queued = asyncio.create_task(self.queue.get())
        closed = asyncio.create_task(self.closed.wait())
        try:
            done, _ = await asyncio.wait(
                (queued, closed),
                timeout=self._idle_timeout_s,
                return_when=asyncio.FIRST_COMPLETED,
            )
            if queued in done:
                return queued.result()
            if not done:
                # A stalled producer must not hold the participant's floor.
                logger.warning("voice response stream idle for {}s; closing it", self._idle_timeout_s)
                await self.aclose()
            raise StopAsyncIteration
        except asyncio.CancelledError:
            await self.aclose()
            raise
        finally:
            if not queued.done():
                queued.cancel()
            if not closed.done():
                closed.cancel()
            await asyncio.gather(queued, closed, return_exceptions=True)

    async def aclose(self) -> None:
        """Release blocked producers and evict the stream from its owner."""

        if self.closed.is_set():
            return
        self.closed.set()
        self._on_close(self)


def _speaker_base_url(models: ModelsConfig) -> str | None:
    """Return the speaker ASR address when the profile selects speaker ASR."""
    entries = models.entries
    if ("speaker_stt" in entries) == ("stt" in entries):
        state = "both" if "stt" in entries else "neither"
        raise ValueError(
            f"models config has {state} of 'speaker_stt' and 'stt'; keep exactly one speech-input entry: "
            "'speaker_stt' selects speaker ASR, 'stt' selects batch STT"
        )
    if "speaker_stt" not in entries:
        return None
    spec = models.stt("speaker_stt")
    if spec.kind != KIND_SPEAKER_STREAM:
        raise ValueError("models entry 'speaker_stt' must use the speaker_stt preset or kind speaker_stream")
    return spec.base_url


class VoiceAgent(Agent):
    """Own voice media lifecycle and bridge runtime input and output topics.

    Startup waits for explicitly supplied ``probes``, such as an inference
    warmup or an application capability dependency, and speaker ASR.
    Batch STT and TTS health are not polled automatically. Readiness reports
    initialized application transport after those startup requirements, not
    availability of every model endpoint.

    Speech input is either a batch ``stt`` client or speaker ASR at
    ``speaker_base_url``, the HTTP origin of the speaker-conditioned streaming
    service; pass exactly one, or :class:`ValueError` is raised before VoiceAgent
    allocates media. Startup waits for the speaker ASR service. ``voice_gate``
    tunes speaker ASR through its ``speaker`` settings but does not select it.
    An injected transport is already allocated by its caller, who retains
    cleanup responsibility if construction fails.

    :meth:`from_models` selects speech input from an already-loaded model
    profile. The normal constructor accepts explicitly owned clients.

    By default :meth:`run` installs SIGINT and SIGTERM handlers that stop the
    pipeline. Pass ``install_signal_handlers=False`` when the application owns
    signals and call :meth:`request_stop` to stop the agent instead.

    ``vad.silence_duration`` owns utterance finalization for either ASR backend,
    overriding any ``speaker.silence_duration`` in ``voice_gate`` for this agent.
    Each agent copies its effective speaker settings; the shared voice-gate
    configuration is unchanged. Other ``VadConfig`` fields tune batch STT only.

    Accepted queries also return participant-routed UTF-8 display text on
    ``voice.user-query``. Speaker ASR includes its session-local speaker label;
    ordinary STT and typed input use ``User``. This display does not change
    :class:`UserQuery` or require an application subscriber. Delivery uses the
    existing hub transport and retains its backpressure and best-effort semantics.

    Each participant has one voice floor. A reply answers one request and
    supersedes speech for any other request, which is dropped; it waits for a
    playing update. An urgent update cuts current speech and plays next. Other
    updates wait until neither the bot nor the participant is speaking and are
    spoken as one utterance, joined with spaces or rewritten by
    ``combiner``, an async callable from the pending update texts to the spoken
    text; a failing combiner falls back to the join. A new user query or a
    barge-in cancels replies but keeps pending updates; speech that was cut is
    never replayed. A streamed reply that receives
    no fragment for ``stream_idle_timeout_s`` is closed so it cannot hold the floor.
    """

    def __init__(
        self,
        *,
        query_topic: Topic[UserQuery],
        stt: STTService | None = None,
        tts: TTSService,
        vad: VadConfig,
        voice_gate: VoiceGateConfig,
        probes: Mapping[str, Callable[[], Awaitable[bool]]] | None = None,
        ready_file: Path | None = None,
        closeables: Iterable[Any] = (),
        text_topic: str = "agent.response",
        idle_timeout_secs: float | None = None,
        transport: HubVoiceTransport | None = None,
        response_capacity: int = 32,
        text_input: bool = True,
        participant_joined_topic: Topic[ParticipantJoined] | None = None,
        participant_left_topic: Topic[ParticipantLeft] | None = None,
        interrupted_topic: Topic[Interrupted] | None = None,
        interrupt_on_supersede: bool = False,
        combiner: Callable[[Sequence[str]], Awaitable[str]] | None = None,
        stream_idle_timeout_s: float = 15.0,
        install_signal_handlers: bool = True,
        speaker_base_url: str | None = None,
    ) -> None:
        if response_capacity <= 0:
            raise ValueError("voice response capacity must be positive")
        if stream_idle_timeout_s <= 0:
            raise ValueError("voice stream idle timeout must be positive")
        super().__init__()
        self._session = _VoiceSession(
            stt=stt,
            tts=tts,
            vad=vad,
            voice_gate=voice_gate,
            probes=probes,
            ready_file=ready_file,
            closeables=closeables,
            text_topic=text_topic,
            idle_timeout_secs=idle_timeout_secs,
            transport=transport,
            install_signal_handlers=install_signal_handlers,
            speaker_base_url=speaker_base_url,
        )
        self.query_topic = query_topic
        self.response_capacity = response_capacity
        self.text_input = text_input
        self.participant_joined_topic = participant_joined_topic
        self.participant_left_topic = participant_left_topic
        self.interrupted_topic = interrupted_topic
        self.interrupt_on_supersede = interrupt_on_supersede
        self.combiner = combiner
        self.stream_idle_timeout_s = stream_idle_timeout_s
        self._runtime: AgentRuntime | None = None
        self._source = "voice"
        self._output_lock = asyncio.Lock()
        self._streams: dict[tuple[str, str, str], _ResponseStream] = {}
        self._response_traces: dict[tuple[str, str, str], _ResponseTrace] = {}
        self._closed_streams: dict[tuple[str, str, str], bool] = {}
        self._lifecycle_tasks: set[asyncio.Task[None]] = set()
        self._participant_lifecycle_tails: dict[str, asyncio.Task[None]] = {}
        self._transcript_queue: asyncio.Queue[
            tuple[str, VoiceTranscript]
        ] | None = None
        self._transcript_task: asyncio.Task[None] | None = None

    @classmethod
    def from_models(
        cls,
        *,
        models: ModelsConfig,
        query_topic: Topic[UserQuery],
        tts: TTSService,
        vad: VadConfig,
        voice_gate: VoiceGateConfig,
        probes: Mapping[str, Callable[[], Awaitable[bool]]] | None = None,
        ready_file: Path | None = None,
        closeables: Iterable[Any] = (),
        text_topic: str = "agent.response",
        idle_timeout_secs: float | None = None,
        transport: HubVoiceTransport | None = None,
        response_capacity: int = 32,
        text_input: bool = True,
        participant_joined_topic: Topic[ParticipantJoined] | None = None,
        participant_left_topic: Topic[ParticipantLeft] | None = None,
        interrupted_topic: Topic[Interrupted] | None = None,
        interrupt_on_supersede: bool = False,
        combiner: Callable[[Sequence[str]], Awaitable[str]] | None = None,
        stream_idle_timeout_s: float = 15.0,
        install_signal_handlers: bool = True,
    ) -> VoiceAgent:
        """Construct voice input from loaded models and voice-gate settings.

        The model profile selects speech input. A ``speaker_stt`` entry
        (``speaker_stream`` kind, for example the ``speaker_stt`` preset)
        selects speaker ASR at its ``base_url`` without constructing a batch
        client. An ``stt`` entry selects batch STT through :func:`make_stt`.
        Other arguments and resource ownership match the normal constructor.

        Raises :class:`ValueError` when the profile has both entries or
        neither, when ``speaker_stt`` is not a ``speaker_stream`` entry, for an
        unsupported adapter, non-positive response capacity, or non-positive
        stream idle timeout; and :class:`TypeError` when either name is another
        model role. Caller-created clients and transports remain caller-owned
        when construction fails.
        """

        # Reject invalid limits before allocating the factory-owned batch client.
        if response_capacity <= 0:
            raise ValueError("voice response capacity must be positive")
        if stream_idle_timeout_s <= 0:
            raise ValueError("voice stream idle timeout must be positive")
        speaker_base_url = _speaker_base_url(models)
        stt = None if speaker_base_url is not None else make_stt(models, "stt")
        return cls(
            query_topic=query_topic,
            stt=stt,
            speaker_base_url=speaker_base_url,
            tts=tts,
            vad=vad,
            voice_gate=voice_gate,
            probes=probes,
            ready_file=ready_file,
            closeables=closeables,
            text_topic=text_topic,
            idle_timeout_secs=idle_timeout_secs,
            transport=transport,
            response_capacity=response_capacity,
            text_input=text_input,
            participant_joined_topic=participant_joined_topic,
            participant_left_topic=participant_left_topic,
            interrupted_topic=interrupted_topic,
            interrupt_on_supersede=interrupt_on_supersede,
            combiner=combiner,
            stream_idle_timeout_s=stream_idle_timeout_s,
            install_signal_handlers=install_signal_handlers,
        )

    def request_stop(self) -> None:
        """Ask the voice session to stop and clean up.

        A request during startup ends the probe and speaker-ASR waits at once
        and :meth:`run` returns without starting the pipeline; a later request
        stops the running pipeline. Requests after the session closes have no
        effect. Use this with ``install_signal_handlers=False`` when the
        application owns SIGINT and SIGTERM and decides when the voice agent
        stops. Call it on the event loop thread; from another thread, use
        ``loop.call_soon_threadsafe(voice.request_stop)``.
        """
        self._session.request_stop()

    async def run(self, runtime: AgentRuntime, *, source: str = "voice") -> None:
        """Run the owned voice session and bridge it to a running runtime."""

        if self._runtime is not None:
            raise RuntimeError("voice agent is already running")
        if not runtime.running:
            raise RuntimeError("agent runtime must be running")
        if not source.strip():
            raise ValueError("voice agent source must not be empty")
        self._runtime = runtime
        self._source = source
        unsubscribe_data: Callable[[], None] | None = None
        try:
            await self._session.__aenter__()
            self._transcript_queue = asyncio.Queue(maxsize=_TRANSCRIPT_CAPACITY)
            self._transcript_task = asyncio.create_task(
                self._deliver_transcripts(runtime),
                name="voice-transcript-delivery",
            )
            try:
                if self.text_input:
                    unsubscribe_data = self._session.endpoint.on_data(self._on_data)
                await self._session.run(
                    self._publish_input,
                    on_transcript=self._publish_transcript,
                    on_participant_joined=self._participant_joined,
                    on_participant_left=self._participant_left,
                    on_interrupted=(
                        self._publish_interrupted
                        if self.interrupted_topic is not None
                        else None
                    ),
                    interrupt_on_supersede=self.interrupt_on_supersede,
                    combiner=self.combiner,
                )
            finally:
                if unsubscribe_data is not None:
                    unsubscribe_data()
                await self._stop_transcript_delivery()
                tasks = tuple(self._lifecycle_tasks)
                for task in tasks:
                    task.cancel()
                if tasks:
                    await asyncio.gather(*tasks, return_exceptions=True)
                self._participant_lifecycle_tails.clear()
                await asyncio.gather(
                    *(stream.aclose() for stream in tuple(self._streams.values()))
                )
                self._closed_streams.clear()
                await self._session.close()
        finally:
            self._runtime = None
            self._source = "voice"

    @subscribe(VOICE_OUTPUT_TOPIC)
    async def output(self, output: ResponseOutput, ctx: RuntimeContext) -> None:
        """Send one voice message using participant and producer metadata."""

        metadata = ctx.metadata
        participant_id = metadata.participant_id
        if participant_id is None:
            raise ValueError("voice output requires a participant")
        timestamp_us = (
            output.timestamp_us
            if output.timestamp_us is not None
            else metadata.timestamp_us
        )
        if output.kind == "withdraw":
            async with self._output_lock:
                with self._response_scope(
                    participant_id=participant_id,
                    source=metadata.source,
                    response_id=None,
                    correlation_id=metadata.correlation_id,
                    text="",
                    fragment_count=0,
                    kind=output.kind,
                    urgent=False,
                    timestamp_us=timestamp_us,
                    streaming=False,
                    status="completed",
                ):
                    await self._session.withdraw_updates(participant_id, source=metadata.source)
            return
        if output.kind == "update":
            async with self._output_lock:
                with self._response_scope(
                    participant_id=participant_id,
                    source=metadata.source,
                    response_id=None,
                    correlation_id=metadata.correlation_id,
                    text=output.text,
                    fragment_count=1,
                    kind=output.kind,
                    urgent=output.urgent,
                    timestamp_us=timestamp_us,
                    streaming=False,
                    status="completed",
                ):
                    if output.replace_pending:
                        await self._session.replace_pending_update(
                            participant_id, output.text, source=metadata.source,
                        )
                        return
                    await self._session.enqueue_update(
                        participant_id,
                        output.text,
                        urgent=output.urgent,
                        source=metadata.source,
                        pts_us=timestamp_us,
                    )
            return

        request_id = output.request_id
        if request_id is None:
            raise ValueError("voice reply requires a request_id")
        if output.response_id is None:
            async with self._output_lock:
                with self._response_scope(
                    participant_id=participant_id,
                    source=metadata.source,
                    response_id=None,
                    correlation_id=metadata.correlation_id,
                    text=output.text,
                    fragment_count=1,
                    kind=output.kind,
                    urgent=False,
                    timestamp_us=timestamp_us,
                    streaming=False,
                    status="completed",
                ):
                    await self._session.enqueue_reply(
                        participant_id,
                        output.text,
                        request_id=request_id,
                        pts_us=timestamp_us,
                    )
            return

        key = (participant_id, metadata.source, output.response_id)
        stream: _ResponseStream
        async with self._output_lock:
            if key in self._closed_streams:
                if output.final and not output.text:
                    # A producer's terminator for a stream the floor already
                    # closed, as after every barge-in; nothing is lost.
                    logger.debug(
                        "voice terminator for closed response pid={!r} source={!r} response_id={!r}",
                        participant_id,
                        metadata.source,
                        output.response_id,
                    )
                elif not self._closed_streams[key]:
                    logger.warning(
                        "ignored voice output for closed response pid={!r} source={!r} "
                        "response_id={!r}; use a new response_id",
                        participant_id,
                        metadata.source,
                        output.response_id,
                    )
                    self._closed_streams[key] = True
                return
            existing = self._streams.get(key)
            if existing is None:
                if output.final:
                    if not output.text.strip():
                        raise VoiceStreamClosedError("voice stream terminator has no open response")
                    with self._response_scope(
                        participant_id=participant_id,
                        source=metadata.source,
                        response_id=output.response_id,
                        correlation_id=metadata.correlation_id,
                        text=output.text,
                        fragment_count=1,
                        kind=output.kind,
                        urgent=False,
                        timestamp_us=timestamp_us,
                        streaming=False,
                        status="completed",
                    ):
                        await self._session.enqueue_reply(
                            participant_id,
                            output.text,
                            request_id=request_id,
                            pts_us=timestamp_us,
                        )
                    self._remember_closed_stream(key)
                    return
                if len(self._streams) >= _OPEN_STREAM_CAPACITY:
                    oldest_key = next(iter(self._streams))
                    await self._streams[oldest_key].aclose()
                stream = _ResponseStream(
                    self.response_capacity,
                    lambda closed: self._discard_stream(key, closed),
                    self.stream_idle_timeout_s,
                )
                trace = _ResponseTrace(
                    participant_id=participant_id,
                    source=metadata.source,
                    response_id=output.response_id,
                    correlation_id=metadata.correlation_id,
                    timestamp_us=timestamp_us,
                )
                await self._session.enqueue_reply(
                    participant_id,
                    stream,
                    request_id=request_id,
                    pts_us=timestamp_us,
                )
                if stream.closed.is_set():
                    self._remember_closed_stream(key)
                    return
                self._streams[key] = stream
                self._response_traces[key] = trace
            else:
                stream = existing

            self._response_traces[key].fragments.append(output.text)

        await stream.send(output.text)
        if output.final:
            async with self._output_lock:
                if self._streams.get(key) is stream:
                    self._finish_response_trace(key, status="completed")
                    await stream.aclose()

    async def _publish_input(self, query: VoiceQuery) -> None:
        runtime = self._running_runtime()
        if query.interrupted_output and self.interrupted_topic is not None:
            await runtime.publish(
                self.interrupted_topic,
                Interrupted(),
                participant_id=query.participant_id,
                source=self._source,
            )
        await runtime.publish(
            self.query_topic,
            UserQuery(text=query.text, timestamp_us=query.timestamp_us),
            participant_id=query.participant_id,
            source=self._source,
        )

    async def _publish_transcript(
        self,
        participant_id: str,
        text: str,
        timestamp_us: int,
    ) -> None:
        """Queue one final STT result without waiting for runtime subscribers."""

        queue = self._transcript_queue
        if queue is None:
            return
        if queue.full():
            try:
                queue.get_nowait()
            except asyncio.QueueEmpty:
                pass
            else:
                queue.task_done()
                logger.warning(
                    "voice transcript queue full; dropped oldest transcript"
                )
        queue.put_nowait(
            (
                participant_id,
                VoiceTranscript(text=text, timestamp_us=timestamp_us),
            )
        )

    async def _deliver_transcripts(self, runtime: AgentRuntime) -> None:
        queue = self._transcript_queue
        assert queue is not None
        while True:
            participant_id, transcript = await queue.get()
            try:
                sender = getattr(self._session.transport, "send_return_data", None)
                if sender is not None:
                    try:
                        await sender(DataMessage(
                            participant_id=participant_id,
                            topic=CAPTURE_STT_TOPIC,
                            pts_us=transcript.timestamp_us,
                            data=transcript.text.encode(),
                        ))
                    except asyncio.CancelledError:
                        raise
                    except Exception:
                        logger.opt(exception=True).debug(
                            "capture STT caption failed pid={!r}", participant_id,
                        )
                await runtime.publish(
                    VOICE_TRANSCRIPT_TOPIC,
                    transcript,
                    participant_id=participant_id,
                    source=self._source,
                )
            except asyncio.CancelledError:
                raise
            except BaseExceptionGroup as error:
                if runtime.running:
                    logger.error(
                        "voice transcript publication failed pid={!r}: {}",
                        participant_id,
                        error,
                    )
            except Exception as error:
                if runtime.running:
                    logger.error(
                        "voice transcript publication failed pid={!r}: {}",
                        participant_id,
                        error,
                    )
            finally:
                queue.task_done()

    async def _stop_transcript_delivery(self) -> None:
        task = self._transcript_task
        self._transcript_task = None
        if task is not None:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        queue = self._transcript_queue
        self._transcript_queue = None
        if queue is None:
            return
        while True:
            try:
                queue.get_nowait()
            except asyncio.QueueEmpty:
                return
            queue.task_done()

    async def _participant_joined(self, participant_id: str) -> None:
        topic = self.participant_joined_topic
        if topic is None:
            return
        runtime = self._running_runtime()
        self._start_participant_lifecycle_task(
            participant_id,
            lambda: runtime.publish(
                topic,
                ParticipantJoined(),
                participant_id=participant_id,
                source=self._source,
            ),
            name=f"voice-participant-joined:{participant_id}",
        )

    async def _participant_left(self, participant_id: str) -> None:
        topic = self.participant_left_topic
        if topic is None:
            return
        runtime = self._running_runtime()
        self._start_participant_lifecycle_task(
            participant_id,
            lambda: runtime.publish(
                topic,
                ParticipantLeft(),
                participant_id=participant_id,
                source=self._source,
            ),
            name=f"voice-participant-left:{participant_id}",
        )

    def _publish_interrupted(self, participant_id: str | None) -> None:
        runtime = self._running_runtime()
        topic = self.interrupted_topic
        assert topic is not None
        self._start_lifecycle_task(
            runtime.publish(
                topic,
                Interrupted(),
                participant_id=participant_id,
                source=self._source,
            ),
            name=f"voice-interrupted:{participant_id or 'all'}",
        )

    def _start_lifecycle_task(
        self,
        operation: Awaitable[None],
        *,
        name: str,
    ) -> None:
        task = asyncio.create_task(operation, name=name)
        self._lifecycle_tasks.add(task)
        task.add_done_callback(self._lifecycle_done)

    def _start_participant_lifecycle_task(
        self,
        participant_id: str,
        operation: Callable[[], Awaitable[None]],
        *,
        name: str,
    ) -> None:
        previous = self._participant_lifecycle_tails.get(participant_id)

        async def run_in_order() -> None:
            if previous is not None:
                await asyncio.gather(previous, return_exceptions=True)
            await operation()

        task = asyncio.create_task(run_in_order(), name=name)
        self._participant_lifecycle_tails[participant_id] = task
        self._lifecycle_tasks.add(task)
        task.add_done_callback(
            lambda completed: self._participant_lifecycle_done(
                participant_id,
                completed,
            )
        )

    def _participant_lifecycle_done(
        self,
        participant_id: str,
        task: asyncio.Task[None],
    ) -> None:
        if self._participant_lifecycle_tails.get(participant_id) is task:
            self._participant_lifecycle_tails.pop(participant_id, None)
        self._lifecycle_done(task)

    def _lifecycle_done(self, task: asyncio.Task[None]) -> None:
        self._lifecycle_tasks.discard(task)
        if task.cancelled():
            return
        if error := task.exception():
            logger.error("voice lifecycle publication failed: {}", error)

    def _running_runtime(self) -> AgentRuntime:
        if self._runtime is None:
            raise RuntimeError("voice agent is not running")
        return self._runtime

    def _discard_stream(
        self,
        key: tuple[str, str, str],
        stream: _ResponseStream,
    ) -> None:
        self._remember_closed_stream(key)
        if self._streams.get(key) is stream:
            self._streams.pop(key, None)
        self._finish_response_trace(key, status="closed")

    def _remember_closed_stream(self, key: tuple[str, str, str]) -> None:
        self._closed_streams.pop(key, None)
        self._closed_streams[key] = False
        if len(self._closed_streams) > _CLOSED_STREAM_CAPACITY:
            oldest = next(iter(self._closed_streams))
            self._closed_streams.pop(oldest, None)

    def _finish_response_trace(
        self,
        key: tuple[str, str, str],
        *,
        status: str,
    ) -> None:
        trace = self._response_traces.pop(key, None)
        if trace is None:
            return
        with self._response_scope(
            participant_id=trace.participant_id,
            source=trace.source,
            response_id=trace.response_id,
            correlation_id=trace.correlation_id,
            text="".join(trace.fragments),
            fragment_count=len(trace.fragments),
            kind="reply",
            urgent=False,
            timestamp_us=trace.timestamp_us,
            streaming=True,
            status=status,
            started_at=trace.started_at,
        ):
            pass

    @staticmethod
    def _response_scope(
        *,
        participant_id: str,
        source: str,
        response_id: str | None,
        correlation_id: str,
        text: str,
        fragment_count: int,
        kind: str,
        urgent: bool,
        timestamp_us: int,
        streaming: bool,
        status: str,
        started_at: datetime | None = None,
    ):
        return nemo_relay.scope.scope(
            "voice.response",
            nemo_relay.ScopeType.Agent,
            input={
                "text": text,
                "streaming": streaming,
                "fragment_count": fragment_count,
                "kind": kind,
                "urgent": urgent,
            },
            metadata={
                "participant_id": participant_id,
                "source": source,
                "response_id": response_id,
                "correlation_id": correlation_id,
                "timestamp_us": timestamp_us,
                "status": status,
            },
            timestamp=started_at,
            end_timestamp=datetime.now(UTC) if started_at is not None else None,
        )

    async def _on_data(self, message: DataMessage) -> None:
        if message.topic:
            return
        text = (message.data or b"").decode("utf-8", errors="replace").strip()
        if not text or not self._session.is_running:
            return
        if not self._session.transport.target_participant:
            self._session.transport.set_target_participant(message.participant_id)
        logger.info("text input pid={!r} {!r}", message.participant_id, text[:80])
        await self._session.enqueue_query(
            message.participant_id,
            text,
            pts_us=message.pts_us,
        )


__all__ = [
    "VOICE_OUTPUT_TOPIC",
    "VOICE_TRANSCRIPT_TOPIC",
    "VoiceAgent",
    "VoiceStreamClosedError",
    "VoiceTranscript",
]
