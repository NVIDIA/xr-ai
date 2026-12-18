# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Contract tests for the bidirectional voice runtime agent."""

from __future__ import annotations

import asyncio
import inspect
import sys
from builtins import ExceptionGroup
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from unittest.mock import patch

import nemo_relay
import pytest
from loguru import logger
from pydantic import ValidationError
from xr_ai_hub import DataMessage
from xr_ai_hub._capture import CAPTURE_STT_TOPIC
from xr_ai_interaction import Interrupted, ParticipantJoined, ParticipantLeft, ResponseOutput, UserQuery
from xr_ai_runtime import Agent, AgentRuntime, RuntimeContext, Topic, subscribe
from xr_ai_voice import VOICE_OUTPUT_TOPIC, VOICE_TRANSCRIPT_TOPIC, VoiceAgent, VoiceStreamClosedError, VoiceTranscript
from xr_ai_voice import _runtime as voice_runtime_module
from xr_ai_voice._types import VoiceQuery

QUERY_TOPIC = Topic("test.user-query", UserQuery)
PARTICIPANT_JOINED_TOPIC = Topic("test.participant-joined", ParticipantJoined)
PARTICIPANT_LEFT_TOPIC = Topic("test.participant-left", ParticipantLeft)
INTERRUPTED_TOPIC = Topic("test.interrupted", Interrupted)

class _Endpoint:
    def __init__(self) -> None:
        self.return_data: list[DataMessage] = []

    def on_audio(self, callback):
        self.audio_callback = callback

        def unsubscribe() -> None:
            self.audio_callback = None

        return unsubscribe

    def on_data(self, callback):
        self.data_callback = callback

        def unsubscribe() -> None:
            self.data_callback = None

        return unsubscribe

    async def send_return_data(self, message: DataMessage) -> None:
        self.return_data.append(message)


class _Transport:
    def __init__(self) -> None:
        self.endpoint = _Endpoint()
        self.target_participant = ""

    def set_target_participant(self, participant_id: str) -> None:
        self.target_participant = participant_id

    async def send_return_data(self, message: DataMessage) -> None:
        await self.endpoint.send_return_data(message)


class _Session:
    def __init__(self) -> None:
        self.transport = _Transport()
        self.text_topic = "agent.response"
        self.responses: list[tuple[str, str, bool, int | None]] = []
        self.response_tasks: list[asyncio.Task[None]] = []
        self.run_options = {}
        self.handler = None
        self.started = asyncio.Event()
        self.changed = asyncio.Event()
        self.closed = False
        self.queries: list[tuple[str, str, int | None]] = []
        self.update_sources: list[str | None] = []
        self.withdrawn: list[tuple[str, str]] = []
        self.replacements: list[tuple[str, str, str]] = []

    @property
    def is_running(self) -> bool:
        return self.handler is not None

    @property
    def endpoint(self):
        return self.transport.endpoint

    async def __aenter__(self):
        return self

    async def run(self, handler, **options) -> None:
        self.handler = handler
        self.run_options = options
        self.started.set()
        await asyncio.Event().wait()

    async def enqueue_reply(
        self,
        participant_id: str,
        response: str | AsyncIterator[str],
        *,
        request_id: str,
        pts_us: int | None = None,
    ) -> None:
        if isinstance(response, str):
            self.responses.append((participant_id, response, request_id, pts_us))
            self.changed.set()
            return

        async def consume() -> None:
            chunks = [chunk async for chunk in response]
            self.responses.append((participant_id, "".join(chunks), request_id, pts_us))
            self.changed.set()

        self.response_tasks.append(asyncio.create_task(consume()))

    async def enqueue_update(
        self,
        participant_id: str,
        text: str,
        *,
        source: str,
        urgent: bool = False,
        pts_us: int | None = None,
    ) -> None:
        self.responses.append((participant_id, text, "urgent" if urgent else "update", pts_us))
        self.update_sources.append(source)
        self.changed.set()

    async def replace_pending_update(self, participant_id: str, text: str, *, source: str) -> None:
        self.replacements.append((participant_id, source, text))

    async def withdraw_updates(self, participant_id: str, *, source: str) -> None:
        self.withdrawn.append((participant_id, source))

    async def enqueue_query(
        self,
        participant_id: str,
        text: str,
        *,
        pts_us: int | None = None,
    ) -> None:
        self.queries.append((participant_id, text, pts_us))

    async def wait_for(self, count: int) -> None:
        while len(self.responses) < count:
            self.changed.clear()
            await self.changed.wait()

    async def close(self) -> None:
        self.closed = True
        if self.response_tasks:
            await asyncio.gather(*self.response_tasks, return_exceptions=True)


class _InputRecorder(Agent):
    def __init__(self) -> None:
        super().__init__()
        self.messages: list[tuple[str | None, str, UserQuery]] = []
        self.changed = asyncio.Event()

    @subscribe(QUERY_TOPIC)
    async def record(self, query: UserQuery, ctx: RuntimeContext) -> None:
        self.messages.append((ctx.metadata.participant_id, ctx.metadata.source, query))
        self.changed.set()


class _TranscriptRecorder(Agent):
    def __init__(self) -> None:
        super().__init__()
        self.messages: list[tuple[str | None, str, VoiceTranscript]] = []
        self.changed = asyncio.Event()

    @subscribe(VOICE_TRANSCRIPT_TOPIC)
    async def record(self, transcript: VoiceTranscript, ctx: RuntimeContext) -> None:
        self.messages.append(
            (ctx.metadata.participant_id, ctx.metadata.source, transcript)
        )
        self.changed.set()


class _BlockingTranscript(Agent):
    def __init__(self) -> None:
        super().__init__()
        self.messages: list[str] = []
        self.started = asyncio.Event()
        self.release = asyncio.Event()
        self.changed = asyncio.Event()

    @subscribe(VOICE_TRANSCRIPT_TOPIC)
    async def record(
        self,
        transcript: VoiceTranscript,
        _ctx: RuntimeContext,
    ) -> None:
        self.messages.append(transcript.text)
        self.changed.set()
        if len(self.messages) == 1:
            self.started.set()
            await self.release.wait()


class _LifecycleRecorder(Agent):
    def __init__(self) -> None:
        super().__init__()
        self.events: list[tuple[str, str | None]] = []
        self.changed = asyncio.Event()

    @subscribe(PARTICIPANT_JOINED_TOPIC)
    async def participant_joined(
        self,
        _event: ParticipantJoined,
        ctx: RuntimeContext,
    ) -> None:
        self.events.append(("participant-joined", ctx.metadata.participant_id))
        self.changed.set()

    @subscribe(PARTICIPANT_LEFT_TOPIC)
    async def participant_left(
        self,
        _event: ParticipantLeft,
        ctx: RuntimeContext,
    ) -> None:
        self.events.append(("participant-left", ctx.metadata.participant_id))
        self.changed.set()

    @subscribe(INTERRUPTED_TOPIC)
    async def interrupted(
        self,
        _event: Interrupted,
        ctx: RuntimeContext,
    ) -> None:
        self.events.append(("interrupted", ctx.metadata.participant_id))
        self.changed.set()

    async def wait_for(self, count: int) -> None:
        while len(self.events) < count:
            self.changed.clear()
            await self.changed.wait()


class _BlockingParticipantLifecycle(Agent):
    def __init__(self) -> None:
        super().__init__()
        self.participants: set[str] = set()
        self.events: list[tuple[str, str]] = []
        self.first_join_started = asyncio.Event()
        self.release_first_join = asyncio.Event()
        self.changed = asyncio.Event()
        self._join_count = 0

    @subscribe(PARTICIPANT_JOINED_TOPIC)
    async def participant_joined(
        self,
        _event: ParticipantJoined,
        ctx: RuntimeContext,
    ) -> None:
        participant_id = ctx.metadata.participant_id
        assert participant_id is not None
        self._join_count += 1
        if self._join_count == 1:
            self.first_join_started.set()
            await self.release_first_join.wait()
        self.participants.add(participant_id)
        self.events.append(("joined", participant_id))
        self.changed.set()

    @subscribe(PARTICIPANT_LEFT_TOPIC)
    async def participant_left(
        self,
        _event: ParticipantLeft,
        ctx: RuntimeContext,
    ) -> None:
        participant_id = ctx.metadata.participant_id
        assert participant_id is not None
        self.participants.discard(participant_id)
        self.events.append(("left", participant_id))
        self.changed.set()

    async def wait_for(self, count: int) -> None:
        while len(self.events) < count:
            await self.changed.wait()
            self.changed.clear()


class _BlockingLifecycle(Agent):
    def __init__(self) -> None:
        super().__init__()
        self.started = asyncio.Event()
        self.release = asyncio.Event()

    @subscribe(INTERRUPTED_TOPIC)
    async def interrupted(
        self,
        _event: Interrupted,
        _ctx: RuntimeContext,
    ) -> None:
        self.started.set()
        await self.release.wait()


class _OrderedRecorder(Agent):
    def __init__(self) -> None:
        super().__init__()
        self.events: list[str] = []
        self.changed = asyncio.Event()

    @subscribe(INTERRUPTED_TOPIC)
    async def interrupted(
        self,
        _event: Interrupted,
        _ctx: RuntimeContext,
    ) -> None:
        self.events.append("interrupted")

    @subscribe(QUERY_TOPIC)
    async def query(self, _query: UserQuery, _ctx: RuntimeContext) -> None:
        self.events.append("query")
        self.changed.set()


@asynccontextmanager
async def _running_voice(
    runtime: AgentRuntime,
    voice: VoiceAgent,
    session: _Session,
) -> AsyncIterator[None]:
    async with runtime:
        task = asyncio.create_task(voice.run(runtime))
        await asyncio.wait_for(session.started.wait(), 1.0)
        try:
            yield
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)


def _voice_agent(session: _Session, **kwargs) -> VoiceAgent:
    with patch.object(voice_runtime_module, "_VoiceSession", return_value=session):
        return VoiceAgent(
            query_topic=kwargs.pop("query_topic", QUERY_TOPIC),
            stt=object(),
            tts=object(),
            vad=object(),
            voice_gate=object(),
            **kwargs,
        )  # type: ignore[arg-type]


async def test_voice_agent_publishes_to_configured_query_topic() -> None:
    session = _Session()
    recorder = _InputRecorder()
    runtime = AgentRuntime()
    runtime.register("recorder", recorder)
    voice = _voice_agent(
        session,
        query_topic=QUERY_TOPIC,
        text_input=False,
    )
    runtime.register("voice", voice)

    async with _running_voice(runtime, voice, session):
        assert "query_topic" not in session.run_options
        assert session.handler is not None
        assert await session.handler(
            VoiceQuery(
                participant_id="alice",
                text="start monitoring",
                timestamp_us=7,
            )
        ) is None
        await asyncio.wait_for(recorder.changed.wait(), 1.0)

    assert recorder.messages == [
        (
            "alice",
            "voice",
            UserQuery(text="start monitoring", timestamp_us=7),
        )
    ]
    assert session.closed is True


async def test_voice_agent_publishes_final_transcript_before_query_gating() -> None:
    session = _Session()
    transcripts = _TranscriptRecorder()
    queries = _InputRecorder()
    runtime = AgentRuntime()
    runtime.register("transcripts", transcripts)
    runtime.register("queries", queries)
    voice = _voice_agent(
        session,
        query_topic=QUERY_TOPIC,
        text_input=False,
    )
    runtime.register("voice", voice)

    async with _running_voice(runtime, voice, session):
        await session.run_options["on_transcript"](
            "alice",
            "background conversation",
            123,
        )
        await asyncio.wait_for(transcripts.changed.wait(), 1.0)
        assert voice._transcript_queue is not None  # noqa: SLF001
        await asyncio.wait_for(voice._transcript_queue.join(), 1.0)  # noqa: SLF001

    assert transcripts.messages == [
        (
            "alice",
            "voice",
            VoiceTranscript(text="background conversation", timestamp_us=123),
        )
    ]
    assert queries.messages == []
    assert session.endpoint.return_data == [
        DataMessage("alice", CAPTURE_STT_TOPIC, 123, b"background conversation")
    ]
    assert VOICE_TRANSCRIPT_TOPIC.telemetry == "full"


async def test_transcript_subscriber_failure_does_not_block_accepted_query() -> None:
    class FailingTranscriptAgent(Agent):
        @subscribe(VOICE_TRANSCRIPT_TOPIC)
        async def fail(
            self,
            _transcript: VoiceTranscript,
            _ctx: RuntimeContext,
        ) -> None:
            raise RuntimeError("subscriber failed")

    session = _Session()
    transcripts = _TranscriptRecorder()
    queries = _InputRecorder()
    runtime = AgentRuntime()
    runtime.register("failing-transcript", FailingTranscriptAgent())
    runtime.register("transcripts", transcripts)
    runtime.register("queries", queries)
    voice = _voice_agent(
        session,
        query_topic=QUERY_TOPIC,
        text_input=False,
    )
    runtime.register("voice", voice)

    async with _running_voice(runtime, voice, session):
        await session.run_options["on_transcript"]("alice", "hey assistant listen", 7)
        assert session.handler is not None
        await session.handler(
            VoiceQuery(
                participant_id="alice",
                text="listen",
                timestamp_us=7,
            )
        )
        await session.run_options["on_transcript"]("alice", "second utterance", 8)
        await asyncio.wait_for(queries.changed.wait(), 1.0)
        for _ in range(20):
            if len(transcripts.messages) == 2:
                break
            await asyncio.sleep(0.05)

    assert [query.text for _pid, _source, query in queries.messages] == ["listen"]
    assert [message.text for _pid, _source, message in transcripts.messages] == [
        "hey assistant listen",
        "second utterance",
    ]
    assert session.endpoint.return_data == [
        DataMessage("alice", CAPTURE_STT_TOPIC, 7, b"hey assistant listen"),
        DataMessage("alice", CAPTURE_STT_TOPIC, 8, b"second utterance"),
    ]


async def test_blocked_transcript_subscriber_does_not_block_accepted_query() -> None:
    session = _Session()
    blocker = _BlockingTranscript()
    queries = _InputRecorder()
    runtime = AgentRuntime()
    runtime.register("blocked-transcript", blocker)
    runtime.register("queries", queries)
    voice = _voice_agent(session, text_input=False)
    runtime.register("voice", voice)

    async with _running_voice(runtime, voice, session):
        await asyncio.wait_for(
            session.run_options["on_transcript"]("alice", "hey assistant listen", 7),
            0.1,
        )
        await asyncio.wait_for(blocker.started.wait(), 1.0)
        assert session.endpoint.return_data == [
            DataMessage("alice", CAPTURE_STT_TOPIC, 7, b"hey assistant listen")
        ]
        assert session.handler is not None
        await asyncio.wait_for(
            session.handler(
                VoiceQuery(
                    participant_id="alice",
                    text="listen",
                    timestamp_us=7,
                )
            ),
            0.1,
        )
        await asyncio.wait_for(queries.changed.wait(), 1.0)

    assert [query.text for _pid, _source, query in queries.messages] == ["listen"]
    assert voice._transcript_task is None  # noqa: SLF001
    assert voice._transcript_queue is None  # noqa: SLF001


async def test_transcript_queue_is_bounded_ordered_and_drops_oldest(
    monkeypatch,
) -> None:
    monkeypatch.setattr(voice_runtime_module, "_TRANSCRIPT_CAPACITY", 2)
    session = _Session()
    blocker = _BlockingTranscript()
    runtime = AgentRuntime()
    runtime.register("blocked-transcript", blocker)
    voice = _voice_agent(session, text_input=False)
    runtime.register("voice", voice)

    async with _running_voice(runtime, voice, session):
        publish = session.run_options["on_transcript"]
        await publish("alice", "first", 1)
        await asyncio.wait_for(blocker.started.wait(), 1.0)
        await publish("alice", "second", 2)
        await publish("alice", "third", 3)
        await publish("alice", "fourth", 4)
        assert voice._transcript_queue is not None  # noqa: SLF001
        assert voice._transcript_queue.qsize() == 2  # noqa: SLF001
        blocker.release.set()
        while len(blocker.messages) < 3:
            blocker.changed.clear()
            await asyncio.wait_for(blocker.changed.wait(), 1.0)

    assert blocker.messages == ["first", "third", "fourth"]


async def test_voice_agent_publishes_configured_lifecycle_topics() -> None:
    session = _Session()
    recorder = _LifecycleRecorder()
    runtime = AgentRuntime()
    runtime.register("recorder", recorder)
    voice = _voice_agent(
        session,
        query_topic=QUERY_TOPIC,
        participant_joined_topic=PARTICIPANT_JOINED_TOPIC,
        participant_left_topic=PARTICIPANT_LEFT_TOPIC,
        interrupted_topic=INTERRUPTED_TOPIC,
        text_input=False,
    )
    runtime.register("voice", voice)

    async with _running_voice(runtime, voice, session):
        await session.run_options["on_participant_joined"]("alice")
        await session.run_options["on_participant_left"]("alice")
        assert session.run_options["on_interrupted"](None) is None
        await asyncio.wait_for(recorder.wait_for(3), 1.0)

    assert [event for event in recorder.events if event[0] != "interrupted"] == [
        ("participant-joined", "alice"),
        ("participant-left", "alice"),
    ]
    assert ("interrupted", None) in recorder.events


async def test_voice_lifecycle_publication_does_not_block_media_callback() -> None:
    session = _Session()
    blocker = _BlockingLifecycle()
    runtime = AgentRuntime()
    runtime.register("blocker", blocker)
    voice = _voice_agent(
        session,
        query_topic=QUERY_TOPIC,
        interrupted_topic=INTERRUPTED_TOPIC,
        text_input=False,
    )
    runtime.register("voice", voice)

    async with _running_voice(runtime, voice, session):
        assert session.run_options["on_interrupted"]("alice") is None
        await asyncio.wait_for(blocker.started.wait(), 1.0)
        assert voice._lifecycle_tasks  # noqa: SLF001
        blocker.release.set()


async def test_participant_lifecycle_publications_preserve_order() -> None:
    session = _Session()
    recorder = _BlockingParticipantLifecycle()
    runtime = AgentRuntime()
    runtime.register("recorder", recorder)
    voice = _voice_agent(
        session,
        query_topic=QUERY_TOPIC,
        participant_joined_topic=PARTICIPANT_JOINED_TOPIC,
        participant_left_topic=PARTICIPANT_LEFT_TOPIC,
        text_input=False,
    )
    runtime.register("voice", voice)

    async with _running_voice(runtime, voice, session):
        joined = session.run_options["on_participant_joined"]
        left = session.run_options["on_participant_left"]

        await asyncio.wait_for(joined("alice"), 1.0)
        await asyncio.wait_for(recorder.first_join_started.wait(), 1.0)
        await asyncio.wait_for(left("alice"), 1.0)
        await asyncio.wait_for(joined("alice"), 1.0)
        await asyncio.sleep(0)
        assert recorder.events == []

        recorder.release_first_join.set()
        await asyncio.wait_for(recorder.wait_for(3), 1.0)

    assert recorder.events == [
        ("joined", "alice"),
        ("left", "alice"),
        ("joined", "alice"),
    ]
    assert recorder.participants == {"alice"}


async def test_replacement_query_publishes_interruption_before_query() -> None:
    session = _Session()
    recorder = _OrderedRecorder()
    runtime = AgentRuntime()
    runtime.register("recorder", recorder)
    voice = _voice_agent(
        session,
        query_topic=QUERY_TOPIC,
        interrupted_topic=INTERRUPTED_TOPIC,
        text_input=False,
    )
    runtime.register("voice", voice)

    async with _running_voice(runtime, voice, session):
        assert session.handler is not None
        await session.handler(
            VoiceQuery(
                participant_id="alice",
                text="replacement",
                timestamp_us=7,
                interrupted_output=True,
            )
        )
        await asyncio.wait_for(recorder.changed.wait(), 1.0)

    assert recorder.events == ["interrupted", "query"]


async def test_voice_agent_accepts_output_from_multiple_publishers() -> None:
    session = _Session()
    runtime = AgentRuntime()
    voice = _voice_agent(
        session,
        query_topic=QUERY_TOPIC,
        text_input=False,
    )
    runtime.register("voice", voice)

    async with _running_voice(runtime, voice, session):
        await runtime.publish(
            VOICE_OUTPUT_TOPIC,
            ResponseOutput(kind="update", text="Careful.", urgent=True),
            participant_id="alice",
            source="safety-monitor",
        )
        await runtime.publish(
            VOICE_OUTPUT_TOPIC,
            ResponseOutput(kind="update", text="The timer is done."),
            participant_id="alice",
            source="tea-timer",
        )

    assert [(pid, text, tag) for pid, text, tag, _ in session.responses] == [
        ("alice", "Careful.", "urgent"),
        ("alice", "The timer is done.", "update"),
    ]


async def test_voice_agent_records_one_summary_for_finite_and_streamed_output() -> None:
    session = _Session()
    runtime = AgentRuntime()
    voice = _voice_agent(
        session,
        query_topic=QUERY_TOPIC,
        text_input=False,
    )
    runtime.register("voice", voice)
    events = []
    subscriber = "xr-ai-voice-response-summary"
    nemo_relay.subscribers.register(subscriber, events.append)
    try:
        async with _running_voice(runtime, voice, session):
            await runtime.publish(
                VOICE_OUTPUT_TOPIC,
                ResponseOutput(kind="reply", request_id="r1", text="Finite answer."),
                participant_id="alice",
                source="finite-agent",
            )
            await runtime.publish(
                VOICE_OUTPUT_TOPIC,
                ResponseOutput(kind="reply", request_id="r1", text="Streamed ", response_id="turn-1", final=False),
                participant_id="alice",
                source="stream-agent",
            )
            await runtime.publish(
                VOICE_OUTPUT_TOPIC,
                ResponseOutput(kind="reply", request_id="r1", text="answer.", response_id="turn-1"),
                participant_id="alice",
                source="stream-agent",
            )
            await asyncio.wait_for(session.wait_for(2), 1.0)
        await nemo_relay.subscribers.flush_async()
    finally:
        nemo_relay.subscribers.deregister(subscriber)

    starts = [
        event.to_dict()
        for event in events
        if event.name == "voice.response"
        and event.to_dict().get("scope_category") == "start"
    ]
    assert len(starts) == 2
    by_text = {event["data"]["text"]: event for event in starts}
    assert by_text["Finite answer."]["data"] | {
        "streaming": False,
        "fragment_count": 1,
    } == by_text["Finite answer."]["data"]
    assert by_text["Streamed answer."]["data"] | {
        "streaming": True,
        "fragment_count": 2,
    } == by_text["Streamed answer."]["data"]
    assert by_text["Streamed answer."]["metadata"] | {
        "participant_id": "alice",
        "source": "stream-agent",
        "response_id": "turn-1",
        "status": "completed",
    } == by_text["Streamed answer."]["metadata"]
    assert by_text["Finite answer."]["metadata"]["correlation_id"]
    assert by_text["Streamed answer."]["metadata"]["correlation_id"]
    assert "publish:voice.output" not in {event.name for event in events}
    assert "agent:voice" not in {event.name for event in events}


async def test_voice_agent_routes_typed_input() -> None:
    session = _Session()
    runtime = AgentRuntime()
    voice = _voice_agent(session)
    runtime.register("voice", voice)

    async with _running_voice(runtime, voice, session):
        await session.transport.endpoint.data_callback(
            DataMessage(
                participant_id="alice",
                topic="control",
                pts_us=1,
                data=b"ignored",
            )
        )
        await session.transport.endpoint.data_callback(
            DataMessage(
                participant_id="alice",
                topic="",
                pts_us=2,
                data=b"hello",
            )
        )

    assert session.transport.target_participant == "alice"
    assert session.queries == [("alice", "hello", 2)]


async def test_voice_agent_drops_inactive_non_client_and_empty_text() -> None:
    session = _Session()
    runtime = AgentRuntime()
    voice = _voice_agent(session)
    runtime.register("voice", voice)
    message = DataMessage(
        participant_id="alice",
        topic="request",
        pts_us=3,
        data=b"   ",
    )

    await voice._on_data(message)  # noqa: SLF001
    async with _running_voice(runtime, voice, session):
        await session.transport.endpoint.data_callback(
            DataMessage(
                participant_id="alice",
                topic="agent.control",
                pts_us=4,
                data=b"ignored",
            )
        )
        await session.transport.endpoint.data_callback(message)

    assert session.queries == []


async def test_untopiced_hub_data_bypasses_speech_gate_as_typed_queries(
    hub,
    make_connector,
    make_processor,
) -> None:
    endpoint = make_processor()
    session = _Session()
    session.transport.endpoint = endpoint
    runtime = AgentRuntime()
    voice = _voice_agent(session)
    runtime.register("voice", voice)
    connector = make_connector(connector_id="voice-text-client")

    async with _running_voice(runtime, voice, session):
        await connector.register()
        await asyncio.sleep(0.05)
        await connector.notify_participant_joined("alice", pts_us=1)
        for _ in range(20):
            if "alice" in endpoint.subscribed_participants:
                break
            await asyncio.sleep(0.05)
        assert "alice" in endpoint.subscribed_participants

        typed_queries = (
            (2, b"describe the room"),
            (3, b"hey assistant describe the room"),
            (4, b"start talking to me"),
        )
        for pts_us, data in typed_queries:
            await connector.push_data(DataMessage("alice", "", pts_us, data))
        for _ in range(20):
            if len(session.queries) == len(typed_queries):
                break
            await asyncio.sleep(0.05)
        await connector.push_data(
            DataMessage("alice", "agent.control", 5, b"ignored")
        )
        await asyncio.sleep(0.1)

    assert session.queries == [
        ("alice", "describe the room", 2),
        ("alice", "hey assistant describe the room", 3),
        ("alice", "start talking to me", 4),
    ]


async def test_voice_agent_unregisters_typed_input_callback() -> None:
    session = _Session()
    runtime = AgentRuntime()
    voice = _voice_agent(session)
    runtime.register("voice", voice)

    async with _running_voice(runtime, voice, session):
        assert session.transport.endpoint.data_callback is not None

    assert session.transport.endpoint.data_callback is None


async def test_incremental_responses_are_isolated_by_participant_and_source() -> None:
    session = _Session()
    runtime = AgentRuntime()
    voice = _voice_agent(
        session,
        query_topic=QUERY_TOPIC,
        text_input=False,
    )
    runtime.register("voice", voice)

    async with _running_voice(runtime, voice, session):
        for source, text in (("observer-a", "alpha "), ("observer-b", "beta ")):
            await runtime.publish(
                VOICE_OUTPUT_TOPIC,
                ResponseOutput(kind="reply", request_id="r1", text=text, response_id="shared", final=False),
                participant_id="alice",
                source=source,
            )
        for source, text in (("observer-b", "two"), ("observer-a", "one")):
            await runtime.publish(
                VOICE_OUTPUT_TOPIC,
                ResponseOutput(kind="reply", request_id="r1", text=text, response_id="shared"),
                participant_id="alice",
                source=source,
            )
        await asyncio.wait_for(session.wait_for(2), 1.0)

    assert sorted(text for _pid, text, _tag, _pts in session.responses) == [
        "alpha one",
        "beta two",
    ]


async def test_cancelled_response_stream_releases_blocked_publishers() -> None:
    session = _Session()
    runtime = AgentRuntime()
    agent = _voice_agent(
        session,
        query_topic=QUERY_TOPIC,
        response_capacity=1,
        text_input=False,
    )
    runtime.register("voice", agent)
    messages: list[str] = []
    handler_id = logger.add(messages.append, format="{message}", level="WARNING")

    try:
        async with _running_voice(runtime, agent, session):
            await runtime.publish(
                VOICE_OUTPUT_TOPIC,
                ResponseOutput(kind="reply", request_id="r1", text="one", response_id="turn", final=False),
                participant_id="alice",
                source="observer",
            )
            await asyncio.sleep(0)
            assert session.response_tasks
            session.response_tasks[0].cancel()
            await asyncio.gather(*session.response_tasks, return_exceptions=True)
            await asyncio.wait_for(
                runtime.publish(
                    VOICE_OUTPUT_TOPIC,
                    ResponseOutput(kind="reply", request_id="r1", text="two", response_id="turn", final=False),
                    participant_id="alice",
                    source="observer",
                ),
                1.0,
            )
            await runtime.publish(
                VOICE_OUTPUT_TOPIC,
                ResponseOutput(kind="reply", request_id="r1", response_id="turn"),
                participant_id="alice",
                source="observer",
            )
            assert len(session.response_tasks) == 1

            assert agent._closed_streams  # noqa: SLF001
    finally:
        logger.remove(handler_id)
    assert agent._streams == {}  # noqa: SLF001
    assert sum(
        "ignored voice output for closed response" in message for message in messages
    ) == 1


async def test_terminator_for_a_stream_the_floor_closed_is_not_warned() -> None:
    session = _Session()
    runtime = AgentRuntime()
    agent = _voice_agent(session, text_input=False)
    runtime.register("voice", agent)
    messages: list[str] = []
    handler_id = logger.add(messages.append, format="{message}", level="WARNING")

    try:
        async with _running_voice(runtime, agent, session):
            await runtime.publish(
                VOICE_OUTPUT_TOPIC,
                ResponseOutput(kind="reply", request_id="r1", text="one", response_id="turn", final=False),
                participant_id="alice",
                source="observer",
            )
            await asyncio.sleep(0)
            # A barge-in cancels the stream before the producer's terminator.
            session.response_tasks[0].cancel()
            await asyncio.gather(*session.response_tasks, return_exceptions=True)
            await runtime.publish(
                VOICE_OUTPUT_TOPIC,
                ResponseOutput(kind="reply", request_id="r1", response_id="turn"),
                participant_id="alice",
                source="observer",
            )
    finally:
        logger.remove(handler_id)
    assert messages == []


async def test_reused_finalized_response_id_is_ignored_and_warned_once() -> None:
    session = _Session()
    runtime = AgentRuntime()
    voice = _voice_agent(session, text_input=False)
    runtime.register("voice", voice)
    messages: list[str] = []
    handler_id = logger.add(messages.append, format="{message}", level="WARNING")

    try:
        async with _running_voice(runtime, voice, session):
            await runtime.publish(
                VOICE_OUTPUT_TOPIC,
                ResponseOutput(kind="reply", request_id="r1", text="first response", response_id="turn"),
                participant_id="alice",
                source="observer",
            )
            await asyncio.wait_for(session.wait_for(1), 1.0)
            for text in ("second", "third"):
                await runtime.publish(
                    VOICE_OUTPUT_TOPIC,
                    ResponseOutput(kind="reply", request_id="r1", text=text, response_id="turn"),
                    participant_id="alice",
                    source="observer",
                )
    finally:
        logger.remove(handler_id)

    assert [text for _pid, text, _tag, _pts in session.responses] == [
        "first response"
    ]
    assert sum(
        "ignored voice output for closed response" in message for message in messages
    ) == 1


async def test_reused_streamed_response_id_is_ignored_and_warned_once() -> None:
    session = _Session()
    runtime = AgentRuntime()
    voice = _voice_agent(session, text_input=False)
    runtime.register("voice", voice)
    messages: list[str] = []
    handler_id = logger.add(messages.append, format="{message}", level="WARNING")

    try:
        async with _running_voice(runtime, voice, session):
            for text, final in (("first ", False), ("response", True)):
                await runtime.publish(
                    VOICE_OUTPUT_TOPIC,
                    ResponseOutput(kind="reply", request_id="r1", text=text, response_id="turn", final=final),
                    participant_id="alice",
                    source="observer",
                )
            await asyncio.wait_for(session.wait_for(1), 1.0)
            for text in ("second", "third"):
                await runtime.publish(
                    VOICE_OUTPUT_TOPIC,
                    ResponseOutput(kind="reply", request_id="r1", text=text, response_id="turn"),
                    participant_id="alice",
                    source="observer",
                )
    finally:
        logger.remove(handler_id)

    assert [text for _pid, text, _tag, _pts in session.responses] == [
        "first response"
    ]
    assert sum(
        "ignored voice output for closed response" in message for message in messages
    ) == 1


async def test_closed_response_keys_are_evicted_in_insertion_order(monkeypatch) -> None:
    monkeypatch.setattr(voice_runtime_module, "_CLOSED_STREAM_CAPACITY", 2)
    session = _Session()
    runtime = AgentRuntime()
    voice = _voice_agent(session, text_input=False)
    runtime.register("voice", voice)
    messages: list[str] = []
    handler_id = logger.add(messages.append, format="{message}", level="WARNING")

    try:
        async with _running_voice(runtime, voice, session):
            for response_id in ("first", "second", "third"):
                await runtime.publish(
                    VOICE_OUTPUT_TOPIC,
                    ResponseOutput(kind="reply", request_id="r1", text=response_id, response_id=response_id),
                    participant_id="alice",
                    source="observer",
                )
            await runtime.publish(
                VOICE_OUTPUT_TOPIC,
                ResponseOutput(kind="reply", request_id="r1", text="first again", response_id="first"),
                participant_id="alice",
                source="observer",
            )
            await runtime.publish(
                VOICE_OUTPUT_TOPIC,
                ResponseOutput(kind="reply", request_id="r1", text="third again", response_id="third"),
                participant_id="alice",
                source="observer",
            )
    finally:
        logger.remove(handler_id)

    assert [text for _pid, text, _tag, _pts in session.responses] == [
        "first",
        "second",
        "third",
        "first again",
    ]
    assert sum(
        "ignored voice output for closed response" in message for message in messages
    ) == 1


async def test_voice_output_preserves_originating_query_timestamp() -> None:
    session = _Session()
    runtime = AgentRuntime()
    voice = _voice_agent(
        session,
        query_topic=QUERY_TOPIC,
        text_input=False,
    )
    runtime.register("voice", voice)

    async with _running_voice(runtime, voice, session):
        await runtime.publish(
            VOICE_OUTPUT_TOPIC,
            ResponseOutput(kind="reply", request_id="r1", text="answer", timestamp_us=123),
            participant_id="alice",
            source="observer",
        )

    assert session.responses == [("alice", "answer", "r1", 123)]


async def test_blocked_stream_does_not_block_unrelated_output() -> None:
    class HeldSession(_Session):
        def __init__(self) -> None:
            super().__init__()
            self.held: list[AsyncIterator[str]] = []

        async def enqueue_reply(
            self,
            participant_id: str,
            response: str | AsyncIterator[str],
            *,
            request_id: str,
            pts_us: int | None = None,
        ) -> None:
            if isinstance(response, str):
                await super().enqueue_reply(
                    participant_id,
                    response,
                    request_id=request_id,
                    pts_us=pts_us,
                )
            else:
                self.held.append(response)

    session = HeldSession()
    runtime = AgentRuntime()
    voice = _voice_agent(
        session,
        query_topic=QUERY_TOPIC,
        response_capacity=1,
        text_input=False,
    )
    runtime.register("voice", voice)

    async with _running_voice(runtime, voice, session):
        await runtime.publish(
            VOICE_OUTPUT_TOPIC,
            ResponseOutput(kind="reply", request_id="r1", text="one", response_id="held", final=False),
            participant_id="alice",
            source="observer",
        )
        blocked = asyncio.create_task(
            runtime.publish(
                VOICE_OUTPUT_TOPIC,
                ResponseOutput(kind="reply", request_id="r1", text="two", response_id="held", final=False),
                participant_id="alice",
                source="observer",
            )
        )
        await asyncio.sleep(0)
        assert not blocked.done()
        await asyncio.wait_for(
            runtime.publish(
                VOICE_OUTPUT_TOPIC,
                ResponseOutput(kind="reply", request_id="r1", text="independent"),
                participant_id="bob",
                source="other",
            ),
            1.0,
        )
        await session.held[0].aclose()  # type: ignore[attr-defined]
        await asyncio.wait_for(blocked, 1.0)

    assert [(pid, text, tag) for pid, text, tag, _ in session.responses] == [
        ("bob", "independent", "r1")
    ]


async def test_open_response_streams_are_bounded(monkeypatch) -> None:
    class HeldSession(_Session):
        def __init__(self) -> None:
            super().__init__()
            self.held: list[AsyncIterator[str]] = []

        async def enqueue_reply(self, _participant_id, response, **_kwargs) -> None:
            self.held.append(response)

    monkeypatch.setattr(voice_runtime_module, "_OPEN_STREAM_CAPACITY", 1)
    session = HeldSession()
    runtime = AgentRuntime()
    voice = _voice_agent(session, text_input=False)
    runtime.register("voice", voice)

    async with _running_voice(runtime, voice, session):
        for response_id in ("first", "second"):
            await runtime.publish(
                VOICE_OUTPUT_TOPIC,
                ResponseOutput(kind="reply", request_id="r1", text=response_id, response_id=response_id, final=False),
                participant_id="alice",
                source="observer",
            )

        assert len(voice._streams) == 1  # noqa: SLF001
        assert ("alice", "observer", "second") in voice._streams  # noqa: SLF001
        assert session.held[0].closed.is_set()  # type: ignore[attr-defined]


async def test_failed_stream_enqueue_does_not_register_response() -> None:
    class FailingSession(_Session):
        async def enqueue_reply(self, *_args, **_kwargs) -> None:
            raise RuntimeError("session stopped")

    session = FailingSession()
    runtime = AgentRuntime()
    voice = _voice_agent(session, text_input=False)
    runtime.register("voice", voice)

    async with _running_voice(runtime, voice, session):
        with pytest.raises(ExceptionGroup, match="event publication"):
            await runtime.publish(
                VOICE_OUTPUT_TOPIC,
                ResponseOutput(kind="reply", request_id="r1", text="first", response_id="turn", final=False),
                participant_id="alice",
                source="observer",
            )

    assert voice._streams == {}  # noqa: SLF001
    assert voice._response_traces == {}  # noqa: SLF001


async def test_voice_agent_maps_updates_and_replies_to_the_session() -> None:
    session = _Session()
    runtime = AgentRuntime()
    voice = _voice_agent(session, text_input=False)
    runtime.register("voice", voice)

    async with _running_voice(runtime, voice, session):
        for output in (
            ResponseOutput(kind="update", text="Timer.", timestamp_us=3),
            ResponseOutput(kind="update", text="Alarm.", urgent=True, timestamp_us=4),
            ResponseOutput(kind="reply", text="Answer.", request_id="r7", timestamp_us=5),
            ResponseOutput(kind="reply", text="Streamed.", request_id="r8", response_id="s", final=False),
            ResponseOutput(kind="reply", request_id="r8", response_id="s"),
        ):
            await runtime.publish(
                VOICE_OUTPUT_TOPIC,
                output,
                participant_id="alice",
                source="observer",
            )
        await asyncio.gather(*session.response_tasks)

    assert session.responses == [
        ("alice", "Timer.", "update", 3),
        ("alice", "Alarm.", "urgent", 4),
        ("alice", "Answer.", "r7", 5),
        ("alice", "Streamed.", "r8", session.responses[3][3]),
    ]


async def test_voice_agent_maps_withdraw_to_the_producers_updates() -> None:
    session = _Session()
    runtime = AgentRuntime()
    voice = _voice_agent(session, text_input=False)
    runtime.register("voice", voice)

    async with _running_voice(runtime, voice, session):
        await runtime.publish(
            VOICE_OUTPUT_TOPIC,
            ResponseOutput(kind="update", text="Timer."),
            participant_id="alice",
            source="guide",
        )
        await runtime.publish(
            VOICE_OUTPUT_TOPIC,
            ResponseOutput(kind="withdraw"),
            participant_id="alice",
            source="guide",
        )

    assert session.update_sources == ["guide"]
    assert session.withdrawn == [("alice", "guide")]


async def test_voice_agent_passes_combiner_to_the_session() -> None:
    async def combiner(texts):
        return " ".join(texts)

    session = _Session()
    runtime = AgentRuntime()
    voice = _voice_agent(session, text_input=False, combiner=combiner)
    runtime.register("voice", voice)

    async with _running_voice(runtime, voice, session):
        assert session.run_options["combiner"] is combiner


@pytest.mark.parametrize("timeout", [0, -1.0])
def test_voice_agent_rejects_non_positive_stream_idle_timeout(timeout: float) -> None:
    with pytest.raises(ValueError, match="stream idle timeout"):
        _voice_agent(_Session(), stream_idle_timeout_s=timeout)


async def test_unknown_empty_stream_terminator_is_rejected() -> None:
    session = _Session()
    runtime = AgentRuntime()
    voice = _voice_agent(
        session,
        query_topic=QUERY_TOPIC,
        text_input=False,
    )
    runtime.register("voice", voice)

    async with _running_voice(runtime, voice, session):
        with pytest.raises(ExceptionGroup, match="event publication") as raised:
            await runtime.publish(
                VOICE_OUTPUT_TOPIC,
                ResponseOutput(kind="reply", request_id="r1", response_id="missing"),
                participant_id="alice",
                source="observer",
            )

    assert len(raised.value.exceptions) == 1
    assert isinstance(raised.value.exceptions[0], VoiceStreamClosedError)
    assert "no open response" in str(raised.value.exceptions[0])


def test_voice_session_is_not_part_of_the_public_api() -> None:
    voice_module = sys.modules["xr_ai_voice"]
    assert "VoiceSession" not in voice_module.__all__
    assert not hasattr(voice_module, "VoiceSession")


def test_raw_audio_is_not_part_of_the_voice_runtime_api() -> None:
    voice_module = sys.modules["xr_ai_voice"]
    assert "VOICE_AUDIO_TOPIC" not in voice_module.__all__
    assert "VoiceAudio" not in voice_module.__all__
    assert not hasattr(voice_module, "VOICE_AUDIO_TOPIC")
    assert not hasattr(voice_module, "VoiceAudio")


def test_voice_agent_does_not_expose_owned_media_internals() -> None:
    assert not hasattr(VoiceAgent, "endpoint")
    assert not hasattr(VoiceAgent, "transport")
    assert not hasattr(VoiceAgent, "close")
    parameters = inspect.signature(VoiceAgent).parameters
    assert "_session" not in parameters
    assert "text_transform" not in parameters
    assert "text_ignore_topics" not in parameters


def test_query_schema_has_no_display_only_speaker_metadata():
    from dataclasses import fields
    query = UserQuery(text="look around", timestamp_us=123)
    assert not hasattr(query, "_speaker_id")
    assert query.model_dump() == {"text": "look around", "timestamp_us": 123}
    assert set(UserQuery.model_json_schema()["properties"]) == {"text", "timestamp_us"}
    assert [field.name for field in fields(VoiceQuery)] == [
        "participant_id", "text", "timestamp_us", "interrupted_output",
    ]
    with pytest.raises(ValidationError):
        UserQuery(text="look around", timestamp_us=123, speaker_id=7)


@pytest.mark.parametrize("speaker_id", [None, 0, 7])
@pytest.mark.parametrize("display_state", ["ok", "fails", "zmq_fails", "unexpected", "blocked"])
async def test_voice_owns_query_display_without_sample_adapter(speaker_id, display_state):
    from loguru import logger
    from pipecat.frames.frames import CancelFrame
    from pipecat.processors.frame_processor import FrameDirection
    from xr_ai_voice._frames import GatedQueryFrame, _SpeakerGatedQueryFrame
    from xr_ai_voice._processors.io import _VoiceIOProcessor
    from zmq import ZMQError

    session, recorder, runtime = _Session(), _InputRecorder(), AgentRuntime()
    runtime.register("recorder", recorder)
    voice = _voice_agent(session, text_input=False)
    runtime.register("voice", voice)
    messages = []
    errors = []
    log_id = logger.add(errors.append, level="ERROR")
    blocked, cancelled = asyncio.Event(), asyncio.Event()

    async def send(message):
        messages.append(message)
        if display_state == "fails":
            raise OSError("display unavailable")
        if display_state == "zmq_fails":
            raise ZMQError("display unavailable")
        if display_state == "unexpected":
            raise RuntimeError("display implementation bug")
        if display_state == "blocked":
            blocked.set()
            try:
                await asyncio.Event().wait()
            finally:
                cancelled.set()

    session.transport.send_return_data = send
    async with _running_voice(runtime, voice, session):
        output = _VoiceIOProcessor(
            session.handler, transport=session.transport,
        )
        # Drive the actual I/O boundary and runtime publication directly; the
        # gate-to-I/O normalization and authorization paths have separate coverage.
        output.push_frame = _discard_frame
        try:
            for pid in ("alice", "bob"):
                frame_type = GatedQueryFrame if speaker_id is None else _SpeakerGatedQueryFrame
                extra = {} if speaker_id is None else {"speaker_id": speaker_id}
                frame = frame_type(participant_id=pid, text="normalized query", pts_us=123, fresh_match=False, **extra)
                recorder.changed.clear()
                await output.process_frame(frame, FrameDirection.DOWNSTREAM)
                await asyncio.wait_for(recorder.changed.wait(), 1)
            assert [entry[0] for entry in recorder.messages] == ["alice", "bob"]
            assert all(entry[2].text == "normalized query" for entry in recorder.messages)
            if display_state == "blocked":
                await asyncio.wait_for(blocked.wait(), 1)
                assert output._input_tasks  # Pending display retains backpressure, not query authorization.
            else:
                await asyncio.gather(*output._input_tasks)
            if display_state == "unexpected":
                assert len(errors) == 2
                assert all("display implementation bug" in str(error) for error in errors)
            label = "User" if speaker_id is None else f"Speaker {speaker_id}"
            assert [(m.participant_id, m.topic, m.pts_us, m.data.decode()) for m in messages] == [
                (pid, "voice.user-query", 123, f"{label}: normalized query") for pid in ("alice", "bob")
            ]
            await output.process_frame(CancelFrame(), FrameDirection.DOWNSTREAM)
            assert not output._input_tasks
            if display_state == "blocked":
                assert cancelled.is_set()
        finally:
            await output._shutdown()
            await output.cleanup()
            logger.remove(log_id)


async def _discard_frame(*_args):
    pass


@pytest.mark.parametrize("cancelled_delivery", ["input", "display"])
async def test_query_delivery_child_cancellation_preserves_owned_task_cancellation(cancelled_delivery):
    from types import SimpleNamespace

    from pipecat.processors.frame_processor import FrameDirection
    from xr_ai_voice._frames import GatedQueryFrame
    from xr_ai_voice._processors.io import _VoiceIOProcessor

    started = []

    async def deliver(name):
        started.append(name)
        if name == cancelled_delivery:
            raise asyncio.CancelledError()

    async def sink(_query):
        await deliver("input")

    async def display(_message):
        await deliver("display")

    output = _VoiceIOProcessor(sink, transport=SimpleNamespace(send_return_data=display))
    output.push_frame = _discard_frame
    try:
        await output.process_frame(GatedQueryFrame(
            participant_id="alice", text="look around", pts_us=123, fresh_match=False,
        ), FrameDirection.DOWNSTREAM)
        task, = output._input_tasks
        with pytest.raises(asyncio.CancelledError):
            await task
        assert task.cancelled() and set(started) == {"input", "display"}
        assert not output._input_tasks
    finally:
        await output._shutdown()
        await output.cleanup()


async def test_voice_agent_routes_pending_replacement_without_creating_a_new_update():
    session = _Session()
    runtime = AgentRuntime()
    voice = _voice_agent(session, text_input=False)
    runtime.register("voice", voice)
    async with _running_voice(runtime, voice, session):
        await runtime.publish(
            VOICE_OUTPUT_TOPIC,
            ResponseOutput(kind="update", text="Video is slow.", replace_pending=True),
            participant_id="alice", source="quality",
        )
    assert session.replacements == [("alice", "quality", "Video is slow.")]
    assert not session.responses


@pytest.mark.parametrize("install_signal_handlers", [None, False, True])
def test_voice_agent_forwards_signal_option_and_external_stop(install_signal_handlers) -> None:
    from xr_ai_models import load_models_config_from_dict

    options = {} if install_signal_handlers is None else {"install_signal_handlers": install_signal_handlers}
    models = load_models_config_from_dict({"speaker_stt": {
        "adapter": {"preset": "speaker_stt"}, "endpoint": {"base_url": "http://127.0.0.1:8102"},
    }})
    for construct in (
        lambda: VoiceAgent(query_topic=QUERY_TOPIC, stt=object(), tts=object(), vad=object(),
                           voice_gate=object(), **options),  # type: ignore[arg-type]
        lambda: VoiceAgent.from_models(models=models, query_topic=QUERY_TOPIC, tts=object(), vad=object(),
                                       voice_gate=object(), **options),  # type: ignore[arg-type]
    ):
        stops: list[bool] = []
        session = _Session()
        session.request_stop = lambda stops=stops: stops.append(True)  # type: ignore[attr-defined]
        with patch.object(voice_runtime_module, "_VoiceSession", return_value=session) as session_class:
            agent = construct()
        expected = True if install_signal_handlers is None else install_signal_handlers
        assert session_class.call_args.kwargs["install_signal_handlers"] is expected
        agent.request_stop()
        assert stops == [True]
