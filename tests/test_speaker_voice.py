# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Synthetic voice routing and streaming tests without downloaded models or recorded audio."""

from __future__ import annotations

import asyncio
import json
import socket
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import httpx
import pytest
import uvicorn
import yaml
from pipecat.frames.frames import (
    CancelFrame,
    InputAudioRawFrame,
    InterruptionFrame,
    TextFrame,
    TranscriptionFrame,
    UserStoppedSpeakingFrame,
)
from pipecat.processors.frame_processor import FrameDirection
from speaker_stt.__main__ import _build_app, _Server
from speaker_stt._selection import _Selection
from websockets.asyncio.server import serve
from xr_ai_models._speaker_stream import _speaker_available, _SpeakerStream
from xr_ai_voice import _speaker_client as speaker_client_module
from xr_ai_voice._frames import (
    GatedQueryFrame,
    ParticipantJoinedFrame,
    ParticipantLeftFrame,
    _SpeakerEnrollmentFrame,
    _SpeakerTranscriptionFrame,
)
from xr_ai_voice._pipeline import _build_voice_pipeline
from xr_ai_voice._processors.io import _VoiceIOProcessor
from xr_ai_voice._processors.speaker_stt import _SpeakerSttProcessor
from xr_ai_voice._processors.vad_stt import VadConfig, VadSttProcessor
from xr_ai_voice._processors.voice_gate import _STOP_ACK_TEXT, VoiceGateProcessor
from xr_ai_voice._speaker_client import _SpeakerClient, _wait_for_speaker_asr
from xr_ai_voice._transport import HubVoiceTransport
from xr_ai_voicegate import load_voice_gate_config
from xr_ai_voicegate._speaker import _SpeakerConfig

_SPEAKER_URL = "http://127.0.0.1:8102"


@pytest.mark.asyncio
async def test_empty_speaker_utterance_invalidates_control_without_dropping_next_query(tmp_path):
    cfg = _voice_cfg(tmp_path)
    selection = _Selection(cfg._speaker)
    processor = _SpeakerSttProcessor(base_url=_SPEAKER_URL, cfg=cfg._speaker)
    gate = VoiceGateProcessor(cfg=cfg, tts=SimpleNamespace(), use_speaker_asr=True)
    gate.push_frame = AsyncMock()

    async def to_gate(frame, *_args):
        await gate.process_frame(frame, FrameDirection.DOWNSTREAM)

    processor.push_frame = to_gate

    async def utterance(text, pts_us):
        if selection.owner is None:
            events = selection._enroll_completed([(7, text, pts_us, False)])
        else:
            selection._activity({7}, 0.2, pts_us)
            events = selection._finish(text)
        for event in events:
            await processor._event("wearer", event)

    try:
        await utterance(cfg._speaker.start_phrase, 0)
        gate.push_frame.reset_mock()
        await utterance("stop talking to", 1_000_000)
        await utterance("", 2_000_000)
        await utterance("me", 3_000_000)
        queries = [c.args[0] for c in gate.push_frame.call_args_list if isinstance(c.args[0], GatedQueryFrame)]
        assert [q.text for q in queries] == ["me"]
        assert selection.owner == 7 and "wearer" in gate._conversation_active
    finally:
        await processor.cleanup()
        await gate.cleanup()


@pytest.mark.asyncio
async def test_overlapping_start_phrase_enrolls_its_speaker_and_routes_only_owner_queries(tmp_path):
    cfg = _voice_cfg(tmp_path)
    selection = _Selection(cfg._speaker)
    processor = _SpeakerSttProcessor(base_url=_SPEAKER_URL, cfg=cfg._speaker)
    gate = VoiceGateProcessor(cfg=cfg, tts=SimpleNamespace(), use_speaker_asr=True)
    gate._use_speaker_asr = True
    gate.push_frame = AsyncMock()

    async def to_gate(frame, *_args):
        await gate.process_frame(frame, FrameDirection.DOWNSTREAM)

    processor.push_frame = to_gate

    async def deliver(events):
        for event in events:
            await processor._event("wearer", event)

    try:
        # A's ongoing ordinary speech cannot reserve enrollment. The service
        # recognizes B's phrase in B's own conditioned stream during overlap.
        selection._activity({1}, 0.2, 0)
        selection._activity({1, 7}, 0.2, 200_000)
        await deliver(selection._enroll_completed([
            (1, "what time is it", 0, False),
            (7, cfg._speaker.start_phrase, 200_000, False),
        ]))
        assert selection.owner == 7
        assert "wearer" in processor._enrolled and "wearer" in gate._conversation_active

        # Later phrases cannot take ownership away from the enrolled speaker.
        assert not selection._enroll_completed([(1, cfg._speaker.start_phrase, 800_000, False)])
        assert selection.owner == 7
        gate.push_frame.reset_mock()
        selected, events, _ = selection._activity({1}, 0.2, 1_000_000)
        assert selected is None
        await deliver(events)
        assert not gate.push_frame.called

        selected, events, _ = selection._activity({1, 7}, 0.2, 1_200_000)
        assert selected == 7
        await deliver(events)
        await deliver(selection._finish("look around"))
        queries = [c.args[0] for c in gate.push_frame.call_args_list if isinstance(c.args[0], GatedQueryFrame)]
        assert len(queries) == 1
        assert queries[0].text == "look around" and queries[0].participant_id == "wearer"
        assert queries[0].pts_us == 1_200_000
    finally:
        await processor.cleanup()
        await gate.cleanup()


@pytest.mark.asyncio
@pytest.mark.parametrize("speakers", [(1, 7), (7, 1)])
async def test_same_step_start_phrase_tie_does_not_enable_voice_gate(tmp_path, speakers):
    cfg = _voice_cfg(tmp_path)
    selection = _Selection(cfg._speaker)
    processor = _SpeakerSttProcessor(base_url=_SPEAKER_URL, cfg=cfg._speaker)
    processor.push_frame = AsyncMock()
    try:
        events = selection._enroll_completed([
            (speaker, cfg._speaker.start_phrase, 0, False) for speaker in speakers
        ])
        for event in events:
            await processor._event("wearer", event)
        assert selection.owner is None and not processor._enrolled
        await processor._event("wearer", {
            "kind": "transcript", "text": "look around", "pts_us": 1_000_000, "speaker_id": 1,
        })
        assert not processor.push_frame.called
    finally:
        await processor.cleanup()


@pytest.mark.asyncio
@pytest.mark.parametrize("tie", [False, True])
async def test_candidate_decoding_arbitration_and_voice_gate_with_synthetic_models(
    tmp_path, _streaming_models, monkeypatch, tie,
):
    from speaker_stt._inference import _Session

    cfg = _voice_cfg(tmp_path, silence_duration=0.3)
    models, activity, calls, _masks, _allocations, text = _streaming_models
    session = _Session(models, cfg._speaker, audio_origin_us=0)
    processor = _SpeakerSttProcessor(base_url=_SPEAKER_URL, cfg=cfg._speaker)
    gate = VoiceGateProcessor(cfg=cfg, tts=SimpleNamespace(), use_speaker_asr=True)
    gate._use_speaker_asr = True
    gate.push_frame = AsyncMock()
    recognized = {1: cfg._speaker.start_phrase if tie else "ordinary unrelated speech", 7: cfg._speaker.start_phrase}
    original_decode = session._step_native

    def decode(*args):
        # Synthetic model text is label-specific; retain the real server's
        # feature conditioning, cache handling, and candidate finalization.
        text[0] = recognized[args[3]]
        return original_decode(*args)

    monkeypatch.setattr(session, "_step_native", decode)

    async def to_gate(frame, *_args):
        await gate.process_frame(frame, FrameDirection.DOWNSTREAM)

    processor.push_frame = to_gate

    async def feed(speakers):
        activity[:] = speakers
        events = session._feed(bytes(5120))
        for event in events:
            await processor._event("wearer", event)
        return events

    try:
        await feed([1])
        await feed([1, 7])
        assert len(calls) >= 3  # Both conditioned streams actually decoded.
        if tie:
            await feed([])
            await feed([])
            assert session.selection.owner is None and not processor._enrolled
            assert "wearer" not in gate._conversation_active
            return

        # A stays acoustically active while B's complete start phrase ends.
        await feed([1])
        await feed([1])
        assert session.selection.owner == 7
        assert "wearer" in processor._enrolled and "wearer" in gate._conversation_active
        assert not [c for c in gate.push_frame.call_args_list if isinstance(c.args[0], GatedQueryFrame)]
        recognized[1] = cfg._speaker.start_phrase
        await feed([1])
        assert session.selection.owner == 7

        recognized[7] = "look around"
        gate.push_frame.reset_mock()
        await feed([1, 7])
        await feed([1])
        await feed([1])
        queries = [c.args[0] for c in gate.push_frame.call_args_list if isinstance(c.args[0], GatedQueryFrame)]
        assert len(queries) == 1
        assert queries[0].text == "look around" and queries[0].participant_id == "wearer"
    finally:
        await processor.cleanup()
        await gate.cleanup()


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel_op", ["open", "audio"])
async def test_cancelled_request_closes_connection_and_releases_session(cancel_op):
    allocated, release_reply = asyncio.Event(), asyncio.Event()
    released = asyncio.Event()
    sessions = set()

    async def handler(socket):
        await socket.recv()
        sessions.add(socket)
        try:
            if cancel_op == "open":
                allocated.set()
                await release_reply.wait()
            await socket.send(json.dumps({"service": "xr-ai-speaker-stt", "protocol": 5}))
            await socket.recv()
            if cancel_op == "audio":
                allocated.set()
                await release_reply.wait()
            await socket.send(json.dumps({"events": []}))
            await socket.wait_closed()
        finally:
            sessions.discard(socket)
            released.set()

    async with serve(handler, "127.0.0.1", 0) as server:
        port = server.sockets[0].getsockname()[1]
        client = _SpeakerClient(_SpeakerConfig(timeout_s=1), f"http://127.0.0.1:{port}")
        feed = asyncio.create_task(client._feed("wearer", bytes(640), 1))
        try:
            await asyncio.wait_for(allocated.wait(), timeout=1)
            assert len(sessions) == 1
            feed.cancel()
            await asyncio.gather(feed, return_exceptions=True)
            release_reply.set()
            await client._close()
            await asyncio.wait_for(released.wait(), timeout=1)
            assert not sessions and not client._sessions
        finally:
            release_reply.set()
            feed.cancel()
            await asyncio.gather(feed, return_exceptions=True)


@pytest.mark.asyncio
async def test_cancelled_stream_close_still_disconnects_the_transport():
    closing = asyncio.Event()

    async def delayed_close():
        closing.set()
        await asyncio.Future()

    transport = SimpleNamespace(abort=Mock())
    stream = _SpeakerStream("http://127.0.0.1:8102", 1)
    stream._socket = SimpleNamespace(close=delayed_close, transport=transport)
    task = asyncio.create_task(stream._close())
    await closing.wait()
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)
    assert stream._socket is None
    transport.abort.assert_called_once()


def _voice_cfg(tmp_path, **overrides):
    import yaml
    controls = {k: v for k, v in overrides.items() if k in {"start_phrase", "stop_phrase", "require_wake_phrase",
                                                             "phrase_window_s"}}
    path = tmp_path / "voice.yaml"
    path.write_text(yaml.safe_dump({
        "mode": "conversation", "magic_phrases": ["hey assistant"], "listening_chime": False,
        "conversation": controls,
        "speaker": {k: v for k, v in overrides.items() if k not in controls},
    }))
    return load_voice_gate_config(path)


@pytest.mark.asyncio
@pytest.mark.parametrize("require_wake", [False, True])
async def test_enrollment_interacts_with_wake_gate_and_preserves_typed_input(tmp_path, require_wake):
    cfg = _voice_cfg(tmp_path, require_wake_phrase=require_wake)
    gate = VoiceGateProcessor(cfg=cfg, tts=SimpleNamespace(), use_speaker_asr=True)
    gate._use_speaker_asr = True
    gate.push_frame = AsyncMock()
    async def speech(pid, text):
        frame = _SpeakerTranscriptionFrame(text=text, user_id=pid, timestamp="now", speaker_id=7)
        frame.transport_source = pid
        frame.pts = 123000
        await gate.process_frame(frame, FrameDirection.DOWNSTREAM)
    await speech("a", "hey assistant look around")
    assert not gate.push_frame.called
    await gate.process_frame(_SpeakerEnrollmentFrame("a", "enrolled"), FrameDirection.DOWNSTREAM)
    gate.push_frame.reset_mock()
    await speech("b", "hey assistant look around")
    assert not gate.push_frame.called
    await speech("a", "look around")
    queries = [c.args[0] for c in gate.push_frame.call_args_list if isinstance(c.args[0], GatedQueryFrame)]
    assert bool(queries) is (not require_wake)
    gate.push_frame.reset_mock()
    await speech("a", "hey assistant look around")
    queries = [c.args[0] for c in gate.push_frame.call_args_list if isinstance(c.args[0], GatedQueryFrame)]
    expected = "look around" if require_wake else "hey assistant look around"
    assert len(queries) == 1 and queries[0].text == expected
    assert queries[0].pts_us == 123
    assert queries[0].speaker_id == 7
    await gate.process_frame(_SpeakerEnrollmentFrame("a", "released"), FrameDirection.DOWNSTREAM)
    gate.push_frame.reset_mock()
    await speech("a", "hey assistant look around")
    assert not gate.push_frame.called
    typed = TranscriptionFrame(text="hey assistant typed query", user_id="a", timestamp="now")
    await gate.process_frame(typed, FrameDirection.DOWNSTREAM)
    assert any(isinstance(c.args[0], GatedQueryFrame) for c in gate.push_frame.call_args_list)
    assert gate._feeding_speaker_id is None
    assert not hasattr(gate.push_frame.call_args.args[0], "speaker_id")


@pytest.mark.asyncio
async def test_early_stop_never_runs_for_unenrolled_voice_or_control_prefix():
    processor = _SpeakerSttProcessor(
        base_url=_SPEAKER_URL, cfg=_SpeakerConfig(), on_partial_transcript=AsyncMock(return_value=True),
    )
    processor.push_frame = AsyncMock()
    await processor._event("a", {"kind": "partial", "text": "stop"})
    assert not processor.push_frame.called
    await processor._event("a", {"kind": "enrolled"})
    processor.push_frame.reset_mock()
    await processor._event("a", {"kind": "partial", "text": "Stop talking to"})
    assert not processor.push_frame.called
    processor._on_partial.assert_not_awaited()
    await processor._event("a", {"kind": "partial", "text": "stop"})
    assert isinstance(processor.push_frame.call_args.args[0], InterruptionFrame)
    assert processor._enrolled == {"a"}
    processor.push_frame.reset_mock()
    await processor._event("a", {"kind": "partial", "text": "stop"})
    assert not processor.push_frame.called


@pytest.mark.asyncio
@pytest.mark.parametrize("end", ["released", "reset", "local_reset"])
async def test_enrollment_ending_mid_utterance_stops_the_utterance(end):
    """Speech events are dropped once enrollment ends, so the processor closes
    the open utterance itself; otherwise the participant stays speaking downstream."""
    processor = _SpeakerSttProcessor(base_url=_SPEAKER_URL, cfg=_SpeakerConfig())
    processor.push_frame = AsyncMock()
    await processor._event("a", {"kind": "enrolled"})
    await processor._event("a", {"kind": "speech_start"})
    processor.push_frame.reset_mock()

    if end == "local_reset":
        await processor._reset("a")
    else:
        await processor._event("a", {"kind": end})
    await processor._event("a", {"kind": "speech_stop"})

    stops = [
        call.args[0] for call in processor.push_frame.call_args_list
        if isinstance(call.args[0], UserStoppedSpeakingFrame)
    ]
    assert len(stops) == 1
    assert stops[0].transport_source == "a"


@pytest.mark.asyncio
async def test_model_failure_revokes_enrollment_without_batch_stt_fallback():
    processor = _SpeakerSttProcessor(base_url=_SPEAKER_URL, cfg=_SpeakerConfig())
    processor._client = SimpleNamespace(_feed=AsyncMock(side_effect=TimeoutError()), _forget=AsyncMock())
    processor.push_frame = AsyncMock()
    processor._enrolled.add("a")
    await processor.process_frame(ParticipantJoinedFrame("a"), FrameDirection.DOWNSTREAM)
    audio = InputAudioRawFrame(audio=bytes(640), sample_rate=16000, num_channels=1)
    audio.transport_source = "a"
    await processor.process_frame(audio, FrameDirection.DOWNSTREAM)
    await processor._tasks["a"]
    assert not processor._enrolled
    assert isinstance(processor.push_frame.call_args.args[0], _SpeakerEnrollmentFrame)
    await processor.process_frame(audio, FrameDirection.DOWNSTREAM)
    processor._client._feed.assert_awaited_once()
    processor.push_frame.reset_mock()
    await processor.process_frame(ParticipantLeftFrame("a"), FrameDirection.DOWNSTREAM)
    processor._client._forget.assert_awaited_once_with("a")


@pytest.mark.asyncio
@pytest.mark.parametrize("shutdown", ["cancel", "cleanup"])
async def test_slow_inference_does_not_block_other_participants_and_overload_keeps_enrollment(shutdown):
    processor = _SpeakerSttProcessor(base_url=_SPEAKER_URL, cfg=_SpeakerConfig())
    slow = asyncio.Event()
    other = asyncio.Event()

    async def feed(pid, audio, pts_us):
        if pid == "slow":
            slow.set()
            await asyncio.Future()
        other.set()
        return [{"kind": "enrolled"}]

    processor._client = SimpleNamespace(_feed=AsyncMock(side_effect=feed), _forget=AsyncMock(), _close=AsyncMock())
    processor.push_frame = AsyncMock()
    for pid in ("slow", "other"):
        await processor.process_frame(ParticipantJoinedFrame(pid), FrameDirection.DOWNSTREAM)
    processor._enrolled.add("slow")
    def audio(pid):
        frame = InputAudioRawFrame(audio=bytes(32000), sample_rate=16000, num_channels=1)
        frame.transport_source = pid
        return frame
    await processor.process_frame(audio("slow"), FrameDirection.DOWNSTREAM)
    await asyncio.wait_for(slow.wait(), timeout=1)
    await processor.process_frame(audio("other"), FrameDirection.DOWNSTREAM)
    await asyncio.wait_for(other.wait(), timeout=1)
    for _ in range(3):
        await processor.process_frame(audio("slow"), FrameDirection.DOWNSTREAM)
    # The third second overflows: the backlog becomes one skip marker for all
    # three seconds, and the stalled session keeps its enrollment.
    assert "slow" in processor._enrolled and "slow" in processor._tasks
    assert processor._queues["slow"].get_nowait() == (None, 96000)
    assert processor._queued_bytes["slow"] == 0 and processor._queued_frames["slow"] == 0
    assert not [c for c in processor.push_frame.call_args_list
                if isinstance(c.args[0], _SpeakerEnrollmentFrame) and c.args[0].participant_id == "slow"]
    assert processor._client._feed.await_count == 2
    if shutdown == "cancel":
        await processor.process_frame(CancelFrame(), FrameDirection.DOWNSTREAM)
    else:
        await processor.cleanup()
    assert not processor._tasks and not processor._queues
    processor._client._forget.assert_any_await("slow")
    processor._client._forget.assert_any_await("other")
    await processor.process_frame(audio("other"), FrameDirection.DOWNSTREAM)
    assert not processor._tasks


@pytest.mark.asyncio
async def test_stream_isolates_participants_and_reconnects_with_new_origin():
    sessions = {}
    closed = asyncio.Queue()

    async def handler(socket):
        opening = json.loads(await socket.recv())
        assert socket.request.path == "/v1/audio/transcriptions/stream"
        sessions[socket] = opening["audio_origin_us"]
        await socket.send(json.dumps({"service": "xr-ai-speaker-stt", "protocol": 5}))
        count, samples = 0, 0
        try:
            async for audio in socket:
                assert isinstance(audio, bytes) and audio == bytes(640)
                count += 1
                pts_us = opening["audio_origin_us"] + samples * 1_000_000 // 16000
                samples += len(audio) // 2
                events = [{"kind": "transcript", "text": str(count), "pts_us": pts_us}]
                await socket.send(json.dumps({"events": events}))
        finally:
            sessions.pop(socket)
            closed.put_nowait(True)

    async with serve(handler, "127.0.0.1", 0) as server:
        port = server.sockets[0].getsockname()[1]
        client = _SpeakerClient(_SpeakerConfig(timeout_s=1), f"http://127.0.0.1:{port}")
        try:
            assert (await client._feed("a", bytes(640), 1))[0]["text"] == "1"
            assert (await client._feed("b", bytes(640), 2))[0]["text"] == "1"
            event = (await client._feed("a", bytes(640), 20_001))[0]
            assert event["text"] == "2" and event["pts_us"] == 20_001
            assert len(sessions) == 2
            await client._forget("a")
            await asyncio.wait_for(closed.get(), timeout=1)
            assert len(sessions) == 1
            event = (await client._feed("a", bytes(640), 1_000_000))[0]
            assert event["text"] == "1" and event["pts_us"] == 1_000_000
        finally:
            await client._close()
            while sessions:
                await asyncio.wait_for(closed.get(), timeout=1)
        assert not client._sessions


@pytest.mark.asyncio
async def test_skip_to_an_endpoint_without_it_fails_like_any_service_error():
    async def handler(socket):
        await socket.recv()
        await socket.send(json.dumps({"service": "xr-ai-speaker-stt", "protocol": 5}))
        async for message in socket:
            if isinstance(message, str):
                # An earlier service rejects every text frame after opening.
                await socket.send(json.dumps({"error": "speaker audio frames must be binary PCM"}))
                await socket.close(code=1008)
                return
            await socket.send(json.dumps({"events": []}))

    async with serve(handler, "127.0.0.1", 0) as server:
        port = server.sockets[0].getsockname()[1]
        client = _SpeakerClient(_SpeakerConfig(timeout_s=1), f"http://127.0.0.1:{port}")
        try:
            assert await client._feed("wearer", bytes(640), 1) == []
            with pytest.raises(RuntimeError, match="binary PCM"):
                await client._skip("wearer", 1600)
        finally:
            await client._close()


@pytest.mark.asyncio
async def test_voice_client_uses_actual_service_health_and_stream_contract():
    closed = asyncio.Queue()

    class Server(_Server):
        def _close(self, session_id):
            super()._close(session_id)
            closed.put_nowait(True)

    class Session:
        def __init__(self, audio_origin_us):
            self.origin = audio_origin_us
            self.samples = 0

        def _feed(self, audio):
            pts_us = self.origin + self.samples * 1_000_000 // 16000
            self.samples += len(audio) // 2
            return [{"kind": "transcript", "text": str(self.samples), "pts_us": pts_us}]

        def _skip(self, samples):
            self.samples += samples
            return [{"kind": "speech_stop"}]

    models = SimpleNamespace(_session=lambda cfg, *, audio_origin_us: Session(audio_origin_us))
    service = Server(models)
    cfg = {"host": "127.0.0.1", "port": 8102, "asr_model": "asr", "diar_model": "diar"}
    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    port = listener.getsockname()[1]
    http = uvicorn.Server(uvicorn.Config(_build_app(service, cfg), log_level="error", ws="websockets-sansio"))
    task = asyncio.create_task(http.serve(sockets=[listener]))
    client = _SpeakerClient(_SpeakerConfig(timeout_s=1), f"http://127.0.0.1:{port}")
    try:
        async with asyncio.timeout(2):
            while not http.started:
                await asyncio.sleep(0)
        assert await _speaker_available(f"http://127.0.0.1:{port}", 1)
        assert (await client._feed("wearer", bytes(640), 1_000_000))[0]["pts_us"] == 1_000_000
        assert (await client._feed("wearer", bytes(640), 1_020_000))[0]["pts_us"] == 1_020_000
        # Dropped audio keeps the session and advances its media clock.
        assert await client._skip("wearer", 1600) == [{"kind": "speech_stop"}]
        assert (await client._feed("wearer", bytes(640), 1_140_000))[0]["pts_us"] == 1_140_000
        assert len(service.sessions) == 1
        assert await client._skip("absent", 1600) == []
        await client._forget("wearer")
        await asyncio.wait_for(closed.get(), timeout=1)
        assert not service.sessions
        assert (await client._feed("wearer", bytes(640), 5_000_000))[0]["pts_us"] == 5_000_000
    finally:
        await client._close()
        http.should_exit = True
        await asyncio.wait_for(task, timeout=2)
        listener.close()


@pytest.mark.asyncio
async def test_queued_audio_coalesces_after_slow_inference_without_resetting_enrollment():
    processor = _SpeakerSttProcessor(base_url=_SPEAKER_URL, cfg=_SpeakerConfig())
    received = asyncio.Queue()
    release = asyncio.Event()

    async def feed(pid, audio, pts_us):
        await received.put((audio, pts_us))
        await release.wait()
        return []

    processor._client = SimpleNamespace(_feed=feed, _forget=AsyncMock(), _close=AsyncMock())
    processor.push_frame = AsyncMock()

    async def submit(data, pts_us):
        frame = InputAudioRawFrame(audio=data, sample_rate=16000, num_channels=1)
        frame.transport_source, frame.pts = "wearer", pts_us * 1000
        await processor.process_frame(frame, FrameDirection.DOWNSTREAM)

    try:
        await processor.process_frame(ParticipantJoinedFrame("wearer"), FrameDirection.DOWNSTREAM)
        processor._enrolled.add("wearer")
        await submit(bytes(320), 1_000_000)
        # A lone frame is sent without waiting to fill a batch.
        assert await asyncio.wait_for(received.get(), 1) == (bytes(320), 1_000_000)
        packets = [bytes([i]) * 320 for i in range(1, 13)]
        for i, packet in enumerate(packets):
            await submit(packet, 1_010_000 + i * 10_000)
        release.set()
        assert await asyncio.wait_for(received.get(), 1) == (b"".join(packets), 1_010_000)
        assert processor._queued_bytes["wearer"] == 0
        assert processor._queued_frames["wearer"] == 0
        assert "wearer" in processor._enrolled
        processor._client._forget.assert_not_awaited()
        assert not [c for c in processor.push_frame.await_args_list
                    if isinstance(c.args[0], _SpeakerEnrollmentFrame)]
    finally:
        await processor.cleanup()


@pytest.mark.asyncio
async def test_audio_coalescing_retains_next_frame_in_order_and_in_backlog():
    processor = _SpeakerSttProcessor(base_url=_SPEAKER_URL, cfg=_SpeakerConfig())
    received, permits = asyncio.Queue(), asyncio.Queue()

    async def feed(pid, audio, pts_us):
        await received.put((audio, pts_us))
        await permits.get()
        return []

    processor._client = SimpleNamespace(_feed=feed, _forget=AsyncMock(), _close=AsyncMock())
    processor.push_frame = AsyncMock()

    async def submit(data, pts_us):
        frame = InputAudioRawFrame(audio=data, sample_rate=16000, num_channels=1)
        frame.transport_source, frame.pts = "wearer", pts_us * 1000
        await processor.process_frame(frame, FrameDirection.DOWNSTREAM)

    packets = [(b"a" * 320, 1_010_000), (b"b" * 32000, 1_020_000),
               (b"c" * 320, 2_020_000), (b"d" * 4800, 2_030_000),
               (b"e" * 640, 2_180_000), (b"f" * 4800, 2_200_000),
               (b"g" * 320, 2_350_000)]
    expected = [(packets[0], 42880, 6), (packets[1], 10880, 5),
                ((packets[2][0] + packets[3][0], 2_020_000), 5760, 3),
                (packets[4], 5120, 2),
                ((packets[5][0] + packets[6][0], 2_200_000), 0, 0)]
    try:
        await processor.process_frame(ParticipantJoinedFrame("wearer"), FrameDirection.DOWNSTREAM)
        processor._enrolled.add("wearer")
        await submit(bytes(320), 1_000_000)
        await asyncio.wait_for(received.get(), 1)
        for packet, pts_us in packets:
            await submit(packet, pts_us)
        for request, queued_bytes, queued_frames in expected:
            permits.put_nowait(None)
            assert await asyncio.wait_for(received.get(), 1) == request
            assert processor._queued_bytes["wearer"] == queued_bytes
            assert processor._queued_frames["wearer"] == queued_frames
        assert "wearer" in processor._enrolled
        processor._client._forget.assert_not_awaited()
    finally:
        await processor.cleanup()


@pytest.mark.asyncio
@pytest.mark.parametrize("skip_fails", [False, True])
async def test_overload_frame_limit_includes_frame_retained_for_next_batch(monkeypatch, skip_fails):
    processor = _SpeakerSttProcessor(base_url=_SPEAKER_URL, cfg=_SpeakerConfig())
    received, permits = asyncio.Queue(), asyncio.Queue()
    stopped = asyncio.Event()

    async def feed(pid, audio, pts_us):
        await received.put(audio)
        await permits.get()
        return []

    async def skip(pid, samples):
        await received.put(("skip", samples))
        await permits.get()
        if skip_fails:
            raise RuntimeError("speaker audio frames must be binary PCM")
        return [{"kind": "speech_stop"}]

    def pushed(frame, *_args):
        if isinstance(frame, UserStoppedSpeakingFrame):
            stopped.set()

    processor._client = SimpleNamespace(_feed=feed, _skip=skip, _forget=AsyncMock(), _close=AsyncMock())
    processor.push_frame = AsyncMock(side_effect=pushed)

    async def submit(size):
        frame = InputAudioRawFrame(audio=bytes(size), sample_rate=16000, num_channels=1)
        frame.transport_source = "wearer"
        await processor.process_frame(frame, FrameDirection.DOWNSTREAM)

    try:
        await processor.process_frame(ParticipantJoinedFrame("wearer"), FrameDirection.DOWNSTREAM)
        processor._enrolled.add("wearer")
        processor._utterances.add("wearer")
        await submit(320)
        worker = processor._tasks["wearer"]
        await asyncio.wait_for(received.get(), 1)
        await submit(320)
        await submit(5120)
        permits.put_nowait(None)
        assert await asyncio.wait_for(received.get(), 1) == bytes(320)
        # The next 160 ms frame was removed from the queue, but is still pending.
        for _ in range(199):
            await submit(2)
        assert processor._queues["wearer"].qsize() == 199
        assert processor._queued_frames["wearer"] == 200
        assert processor._queued_bytes["wearer"] == 5518
        assert "wearer" in processor._enrolled
        await submit(2)
        # The retained frame predates the dropped backlog and is still sent
        # first; the service then learns that 200 samples are missing.
        assert "wearer" in processor._enrolled
        assert processor._queues["wearer"].qsize() == 1
        assert processor._queued_frames["wearer"] == 1
        assert processor._queued_bytes["wearer"] == 5120
        permits.put_nowait(None)
        assert await asyncio.wait_for(received.get(), 1) == bytes(5120)
        permits.put_nowait(None)
        assert await asyncio.wait_for(received.get(), 1) == ("skip", 200)
        assert processor._queued_frames["wearer"] == 0 and processor._queued_bytes["wearer"] == 0
        processor._client._forget.assert_not_awaited()
        permits.put_nowait(None)
        await asyncio.wait_for(stopped.wait(), 1)
        assert "wearer" not in processor._utterances
        if skip_fails:
            await asyncio.wait_for(worker, 1)
            resets = [c.args[0] for c in processor.push_frame.call_args_list
                      if isinstance(c.args[0], _SpeakerEnrollmentFrame)]
            assert [(frame.participant_id, frame.state) for frame in resets] == [("wearer", "reset")]
            assert "wearer" not in processor._enrolled
            assert "wearer" not in processor._tasks and "wearer" not in processor._queues
            processor._client._forget.assert_awaited_once_with("wearer")
            # Advance only this processor's existing retry clock; do not wait
            # in real time or change the event loop's monotonic clock.
            import time

            deadline = processor._retry_after["wearer"]
            now = deadline - 1
            monkeypatch.setattr("xr_ai_voice._processors.speaker_stt.time", SimpleNamespace(
                monotonic=lambda: now, time_ns=time.time_ns,
            ))
            await submit(320)
            assert "wearer" not in processor._tasks and received.empty()
            now = deadline
            await submit(320)
            assert await asyncio.wait_for(received.get(), 1) == bytes(320)
            assert processor._tasks["wearer"] is not worker
        else:
            assert "wearer" in processor._enrolled
            assert not [c for c in processor.push_frame.call_args_list
                        if isinstance(c.args[0], _SpeakerEnrollmentFrame)]
            processor._client._forget.assert_not_awaited()
    finally:
        await processor.cleanup()


@pytest.mark.asyncio
async def test_web_audio_queue_allows_two_seconds_before_dropping_it():
    processor = _SpeakerSttProcessor(base_url=_SPEAKER_URL, cfg=_SpeakerConfig())
    started = asyncio.Event()
    async def feed(*_args):
        started.set()
        await asyncio.Future()
    processor._client = SimpleNamespace(_feed=feed, _forget=AsyncMock(), _close=AsyncMock())
    processor.push_frame = AsyncMock()
    await processor.process_frame(ParticipantJoinedFrame("web-client"), FrameDirection.DOWNSTREAM)
    processor._enrolled.add("web-client")
    def audio():
        frame = InputAudioRawFrame(audio=bytes(320), sample_rate=16000, num_channels=1)
        frame.transport_source = "web-client"
        return frame
    try:
        await processor.process_frame(audio(), FrameDirection.DOWNSTREAM)
        await asyncio.wait_for(started.wait(), timeout=1)
        for _ in range(200):
            await processor.process_frame(audio(), FrameDirection.DOWNSTREAM)
        assert processor._queued_bytes["web-client"] == 64000
        assert "web-client" in processor._enrolled
        await processor.process_frame(audio(), FrameDirection.DOWNSTREAM)
        assert "web-client" in processor._enrolled and "web-client" in processor._tasks
        assert processor._queues["web-client"].get_nowait() == (None, 64320)
        assert processor._queued_bytes["web-client"] == 0
        # Later audio queues behind the marker under the same two-second bound.
        await processor.process_frame(audio(), FrameDirection.DOWNSTREAM)
        assert processor._queued_frames["web-client"] == 1
    finally:
        await processor.cleanup()


def _config(tmp_path, *, require_wake=False, conversation=True, stop_enabled=True):
    path = tmp_path / "voice.yaml"
    path.write_text(yaml.safe_dump({
        "magic_phrases": ["hey assistant"], "listening_chime": False,
        "stop_commands_enabled": stop_enabled,
        "conversation": {"enabled": conversation, "require_wake_phrase": require_wake,
                         "start_phrase": "Start talking to me", "phrase_window_s": 6},
    }))
    return load_voice_gate_config(path)


@pytest.mark.parametrize("speech", [{}, {"stt": Mock(), "speaker_base_url": _SPEAKER_URL}])
def test_public_voice_needs_exactly_one_speech_input_before_media(tmp_path, monkeypatch, speech):
    from xr_ai_interaction import UserQuery
    from xr_ai_runtime import Topic
    from xr_ai_voice import VoiceAgent, _session

    monkeypatch.setattr(_session, "HubVoiceTransport", lambda: pytest.fail("media allocated"))
    with pytest.raises(ValueError, match="exactly one of stt"):
        VoiceAgent(query_topic=Topic("test.query", UserQuery), tts=Mock(), vad=VadConfig(),
                   voice_gate=_config(tmp_path), **speech)


async def test_speaker_asr_without_batch_waits_before_media(tmp_path, monkeypatch):
    from xr_ai_interaction import UserQuery
    from xr_ai_runtime import Topic
    from xr_ai_voice import VoiceAgent, _session

    waiting = asyncio.Event()
    ready = asyncio.Event()
    probes = []

    async def available(base_url, _timeout_s):
        probes.append(base_url)
        if len(probes) == 1:
            return False
        waiting.set()
        await ready.wait()
        return True

    monkeypatch.setattr(speaker_client_module, "_speaker_available", available)
    transport = Mock()
    create_transport = Mock(return_value=transport)
    monkeypatch.setattr(_session, "HubVoiceTransport", create_transport)
    voice = VoiceAgent(query_topic=Topic("test.query", UserQuery), speaker_base_url=_SPEAKER_URL,
                       tts=SimpleNamespace(close=AsyncMock()), vad=VadConfig(),
                       voice_gate=_config(tmp_path))
    task = asyncio.create_task(voice._session.__aenter__())
    try:
        await asyncio.wait_for(waiting.wait(), 1)
        assert not task.done()
        create_transport.assert_not_called()
        ready.set()
        await task
        assert voice._session._speaker_ready is True
        assert set(probes) == {_SPEAKER_URL}
        create_transport.assert_called_once()
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        await voice._session.close()


async def test_batch_session_and_private_vad_transcription(tmp_path, monkeypatch):
    from xr_ai_interaction import UserQuery
    from xr_ai_models import load_models_config_from_dict, make_stt
    from xr_ai_runtime import Topic
    from xr_ai_voice import VoiceAgent, _session

    real_client = httpx.AsyncClient
    calls = []

    def handle(request):
        calls.append(request)
        assert request.url.path == "/v1/audio/transcriptions"
        return httpx.Response(200, json={"text": "batch transcript"})

    monkeypatch.setattr(httpx, "AsyncClient", lambda **kwargs: real_client(
        transport=httpx.MockTransport(handle), **kwargs,
    ))
    profile = load_models_config_from_dict({"stt": {
        "adapter": {"preset": "parakeet_stt"}, "endpoint": {"base_url": "http://localhost:8103"},
    }})
    client = make_stt(profile, "stt")
    monkeypatch.setattr(_session, "HubVoiceTransport", Mock())
    probe = AsyncMock(side_effect=AssertionError("speaker backend queried"))
    monkeypatch.setattr(speaker_client_module, "_speaker_available", probe)
    voice = VoiceAgent(query_topic=Topic("test.query", UserQuery), stt=client,
                       tts=SimpleNamespace(close=AsyncMock()), vad=VadConfig(),
                       voice_gate=_config(tmp_path))
    try:
        await voice._session.__aenter__()
        probe.assert_not_awaited()
        assert voice._session.stt is client
        transport = HubVoiceTransport()
        pipeline, _worker = _build_voice_pipeline(
            transport=transport, stt=client, tts=SimpleNamespace(),
            io_processor=_VoiceIOProcessor(AsyncMock()), vad_cfg=VadConfig(),
            voice_gate_cfg=voice._session.voice_gate, speaker_base_url=None,
        )
        processor = pipeline.processors[2]
        assert isinstance(processor, VadSttProcessor)
        try:
            assert await processor._transcribe(bytes(320), sample_rate=16000,
                                                participant_id="test", mode="final") == "batch transcript"
            assert len(calls) == 1
        finally:
            await processor.cleanup()
            transport.shutdown()
    finally:
        await voice._session.close()


async def test_speaker_error_does_not_allocate_batch_or_media(tmp_path, monkeypatch):
    from xr_ai_interaction import UserQuery
    from xr_ai_runtime import Topic
    from xr_ai_voice import VoiceAgent, _session

    monkeypatch.setattr(_session, "HubVoiceTransport", lambda: pytest.fail("media allocated"))
    monkeypatch.setattr(speaker_client_module, "_speaker_available",
                        AsyncMock(side_effect=RuntimeError("incompatible service")))
    voice = VoiceAgent(query_topic=Topic("test.query", UserQuery), speaker_base_url=_SPEAKER_URL,
                       tts=SimpleNamespace(close=AsyncMock()), vad=VadConfig(),
                       voice_gate=_config(tmp_path))
    with pytest.raises(RuntimeError, match="incompatible service"):
        await voice._session.__aenter__()
    assert voice._session._closed


async def test_native_nim_factory_remains_explicit_ordinary_speech(tmp_path, monkeypatch):
    from pathlib import Path

    from xr_ai_interaction import UserQuery
    from xr_ai_models import load_models_config, make_stt
    from xr_ai_runtime import Topic
    from xr_ai_voice import VoiceAgent, _session

    profile = load_models_config(Path(__file__).resolve().parents[1] / "deployment/nim/models.yaml")
    client = make_stt(profile, "stt")
    probe = AsyncMock(side_effect=AssertionError("local speaker backend queried"))
    monkeypatch.setattr(speaker_client_module, "_speaker_available", probe)
    monkeypatch.setattr(_session, "HubVoiceTransport", Mock())
    voice = VoiceAgent(query_topic=Topic("test.query", UserQuery), stt=client,
                       tts=SimpleNamespace(close=AsyncMock()), vad=VadConfig(),
                       voice_gate=_config(tmp_path))
    try:
        await voice._session.__aenter__()
        assert voice._session.speaker_base_url is None
        assert profile.stt("stt").kind == "riva_grpc"
        probe.assert_not_awaited()
    finally:
        await voice._session.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("stop_enabled", [False, True])
@pytest.mark.parametrize("require_wake", [False, True])
@pytest.mark.parametrize("text", ["stop", "stop recording"])
async def test_speaker_pipeline_honors_stop_policy_for_partial_and_final_transcripts(
    tmp_path, stop_enabled, require_wake, text,
):
    cfg = _config(tmp_path, require_wake=require_wake, stop_enabled=stop_enabled)
    transcripts = AsyncMock()
    transport = HubVoiceTransport()
    pipeline, _worker = _build_voice_pipeline(
        transport=transport, stt=SimpleNamespace(), tts=SimpleNamespace(),
        io_processor=_VoiceIOProcessor(AsyncMock()), vad_cfg=VadConfig(),
        voice_gate_cfg=cfg, speaker_base_url=_SPEAKER_URL, on_final_transcript=transcripts,
    )
    processor, gate = pipeline.processors[2:4]
    emitted = []

    async def to_gate(frame, *_args):
        if isinstance(frame, InterruptionFrame):
            emitted.append(frame)
        else:
            await gate.process_frame(frame, FrameDirection.DOWNSTREAM)

    processor.push_frame = to_gate
    gate.push_frame = AsyncMock(side_effect=lambda frame, *_args: emitted.append(frame))
    final_text = f"hey assistant {text}" if require_wake else text
    try:
        await processor._event("wearer", {"kind": "enrolled"})
        emitted.clear()
        # A partial bare STOP can precede a scoped application command.
        await processor._event("wearer", {"kind": "partial", "text": "stop"})
        assert any(isinstance(f, InterruptionFrame) for f in emitted) == stop_enabled
        assert not any(isinstance(f, TextFrame) for f in emitted)
        transcripts.assert_not_awaited()
        emitted.clear()

        await processor._event("wearer", {
            "kind": "transcript", "text": final_text, "pts_us": 123, "speaker_id": 7,
        })
        final_stop = stop_enabled and text == "stop"
        assert any(isinstance(f, InterruptionFrame) for f in emitted) == final_stop
        assert [f.text for f in emitted if isinstance(f, TextFrame)] == (
            ["Okay, I will stop."] if final_stop else []
        )
        assert [f.text for f in emitted if isinstance(f, GatedQueryFrame)] == ([] if final_stop else [text])
        transcripts.assert_awaited_once_with("wearer", final_text, 123)
        assert "wearer" in gate._conversation_active
        await processor._event("wearer", {"kind": "released"})
        assert "wearer" not in gate._conversation_active
    finally:
        await processor.cleanup()
        await gate.cleanup()
        transport.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("use_speaker", [False, True])
@pytest.mark.parametrize("require_wake", [False, True])
async def test_same_conversation_workflow_through_both_asr_paths(tmp_path, monkeypatch, use_speaker, require_wake):
    cfg = _config(tmp_path, require_wake=require_wake)
    stt, captions, accepted = SimpleNamespace(transcribe=AsyncMock()), AsyncMock(), []
    display = AsyncMock()

    class Detector:
        def __init__(self, on_utterance, on_speech_start, **_kwargs):
            self.start, self.utterance = on_speech_start, on_utterance
        async def feed(self, pcm, rate):
            await self.start()
            await self.utterance(pcm, rate)
    monkeypatch.setattr("xr_ai_voice._processors.vad_stt.VadDetector", Detector)

    async def accept(query):
        accepted.append(query)
    transport = HubVoiceTransport()
    output = _VoiceIOProcessor(
        accept, transport=SimpleNamespace(send_return_data=display),
    )
    # This harness delivers frames directly instead of running Pipecat queues.
    output._enable_direct_mode = True
    output.push_frame = AsyncMock()
    pipeline, _worker = _build_voice_pipeline(
        transport=transport, stt=stt, tts=SimpleNamespace(), io_processor=output,
        vad_cfg=VadConfig(stop_probe_after_s=0), voice_gate_cfg=cfg,
        on_final_transcript=captions, speaker_base_url=_SPEAKER_URL if use_speaker else None,
    )
    audio, gate = pipeline.processors[2:4]
    assert isinstance(audio, _SpeakerSttProcessor if use_speaker else VadSttProcessor)

    async def to_gate(frame, *_args):
        await gate.process_frame(frame, FrameDirection.DOWNSTREAM)
    async def to_output(frame, *_args):
        await output.process_frame(frame, FrameDirection.DOWNSTREAM)
    audio.push_frame, gate.push_frame = to_gate, to_output
    selection = _Selection(cfg._speaker)
    now = 0

    async def speak(text):
        nonlocal now
        now += 1_000_000
        if use_speaker:
            if selection.owner is None:
                events = selection._enroll_completed([(7, text, now, False)])
            else:
                selection._activity({7}, 0.3, now)
                events = selection._finish(text)
            for event in events:
                await audio._event("a", event)
        else:
            stt.transcribe.return_value = text
            frame = InputAudioRawFrame(audio=bytes(640), sample_rate=16000, num_channels=1)
            frame.transport_source, frame.pts = "a", now * 1_000
            await audio.process_frame(frame, FrameDirection.DOWNSTREAM)
        if output._input_tasks:
            await asyncio.gather(*output._input_tasks)

    try:
        await speak("ambient conversation")
        assert not accepted and captions.await_count == 0
        output.push_frame.assert_not_awaited()
        assert not await gate.handle_partial_transcript("a", "stop")
        for part in ("start", "talking", "to me"):
            await speak(part)
        assert "a" in gate._conversation_active
        assert not accepted and captions.await_count == 0
        assert not await gate.handle_partial_transcript("a", "stop talking to")
        assert await gate.handle_partial_transcript("a", "stop")

        await speak("what is that")
        assert len(accepted) == (0 if require_wake else 1)
        # A control fragment split from an ordinary command leads the next transcript,
        # as if spoken unsplit. When wake phrases are required, a bare wake phrase
        # opens its follow-up window instead.
        query = "describe this" if require_wake else "start describe this"
        await speak("hey assistant" if require_wake else "start")
        await speak("describe this")
        assert accepted[-1].text == query
        count = len(accepted)
        if require_wake:
            await speak("hey assistant")
            gate.gate.forget("a")  # Its follow-up window elapses.
            await speak("describe this")
            assert len(accepted) == count
        for part in ("hey assistant" if require_wake else "start", "describe this"):
            await speak(part)
        assert len(accepted) == count + 1 and accepted[-1].text == query
        count += 1
        # Released words lead a query, but a STOP is judged on its own utterance.
        responses = []
        gate._emit_text_response = AsyncMock(side_effect=lambda pid, text: responses.append(text))
        await speak("Star.")
        await speak("stop")
        assert responses == [_STOP_ACK_TEXT] and len(accepted) == count
        await speak("stop talking to")
        await speak("me")
        assert "a" not in gate._conversation_active and len(accepted) == count
        await speak("do not send this")
        assert len(accepted) == count
        captioned = [call.args[1] for call in captions.await_args_list]
        wake = ["hey assistant"] if require_wake else []  # a bare wake phrase is its own final transcript
        assert captioned == ["what is that", *wake, query, *wake, *(["describe this"] if require_wake else []),
                             *wake, query, "stop"]
        messages = [call.args[0] for call in display.await_args_list]
        assert len(messages) == len(accepted)
        label = "Speaker 7" if use_speaker else "User"
        assert [message.data.decode() for message in messages] == [f"{label}: {query.text}" for query in accepted]
        assert all(message.topic == "voice.user-query" and message.participant_id == "a" for message in messages)
        assert [message.pts_us for message in messages] == [query.timestamp_us for query in accepted]
        if use_speaker:
            stt.transcribe.assert_not_awaited()
    finally:
        await audio.cleanup()
        await gate.cleanup()
        await output.cleanup()
        transport.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("available", [False, None, True])
async def test_speaker_asr_waits_only_while_not_ready(monkeypatch, available):
    waits = []
    async def wait(probes):
        waits.append(set(probes))
        assert await probes["speaker ASR"]()
    monkeypatch.setattr(speaker_client_module, "wait_for_services", wait)
    probe = AsyncMock(side_effect=[available, True])
    monkeypatch.setattr(speaker_client_module, "_speaker_available", probe)
    await _wait_for_speaker_asr(_SPEAKER_URL, 1.0)
    assert waits == ([] if available else [{"speaker ASR"}])
    assert probe.await_count == (1 if available else 2)


@pytest.mark.asyncio
async def test_missing_or_incompatible_speaker_endpoint(monkeypatch):
    get = AsyncMock(side_effect=httpx.ConnectError("absent"))
    monkeypatch.setattr(httpx.AsyncClient, "get", get)
    assert await _speaker_available(_SPEAKER_URL, 10.0) is False
    get.side_effect = None
    get.return_value = httpx.Response(200, json={"service": "unrelated", "protocol": 4}, request=httpx.Request("GET", "http://localhost/health"))
    with pytest.raises(RuntimeError, match="incompatible service"):
        await _speaker_available(_SPEAKER_URL, 10.0)
    get.side_effect = httpx.ReadTimeout("unresponsive")
    assert await _speaker_available(_SPEAKER_URL, 10.0) is None


@pytest.mark.parametrize("settings", [
    {"backend": "required"}, {"base_url": _SPEAKER_URL}, {"timeout_s": 0},
    {"timeout_s": True}, {"timeout_s": float("nan")},
])
def test_invalid_speaker_session_config_fails_early(settings):
    with pytest.raises(ValueError):
        _SpeakerConfig._from_mapping(settings)


def test_conversation_owns_controls_when_both_mappings_are_present(tmp_path):
    path = tmp_path / "voice.yaml"
    path.write_text(yaml.safe_dump({
        "magic_phrases": ["hey assistant"],
        "conversation": {"enabled": True, "start_phrase": "begin our session", "require_wake_phrase": True},
    }))
    cfg = load_voice_gate_config(path)
    assert cfg._speaker.start_phrase == cfg._conversation.start_phrase == "begin our session"
    assert cfg._speaker.require_wake_phrase


def test_conversation_can_use_ordinary_stt_or_preserve_legacy_wake_mode(tmp_path):
    cfg = _config(tmp_path)
    assert cfg._conversation is not None and cfg._speaker.mode == "conversation"
    assert not cfg._conversation.require_wake_phrase
    cfg = _config(tmp_path, conversation=False)
    assert cfg._conversation is None and cfg._speaker is not None
    assert cfg._speaker.mode == "wake_only"
    assert cfg.magic_phrases == ("hey assistant",)


@pytest.mark.asyncio
@pytest.mark.parametrize("diagnostics", [False, True])
@pytest.mark.parametrize("send_fails", [None, OSError, "zmq"])
async def test_diagnostics_only_reach_display_and_send_failure_preserves_queries(tmp_path, diagnostics, send_fails):
    from zmq import ZMQError

    cfg = _SpeakerConfig(diagnostics=diagnostics)
    partial, final, accepted = AsyncMock(), AsyncMock(), AsyncMock()
    error_type = ZMQError if send_fails == "zmq" else send_fails
    sender = AsyncMock(side_effect=error_type("display unavailable") if error_type else None)
    processor = _SpeakerSttProcessor(
        base_url=_SPEAKER_URL, cfg=cfg, on_partial_transcript=partial, on_final_transcript=final,
    )
    gate = VoiceGateProcessor(
        cfg=_voice_cfg(tmp_path, diagnostics=diagnostics), tts=SimpleNamespace(), use_speaker_asr=True,
    )
    output = _VoiceIOProcessor(
        accepted, transport=SimpleNamespace(send_return_data=sender),
    )
    output.push_frame = AsyncMock()

    async def to_gate(frame, *_args):
        await gate.process_frame(frame, FrameDirection.DOWNSTREAM)

    async def to_output(frame, *_args):
        await output.process_frame(frame, FrameDirection.DOWNSTREAM)

    processor.push_frame = to_gate
    gate.push_frame = to_output
    try:
        for enrolled in (False, True):
            if enrolled:
                await processor._event("wearer", {"kind": "enrolled"})
                output.push_frame.reset_mock()
            for text in ("", cfg.stop_phrase):
                await processor._event("wearer", {
                    "kind": "diagnostic", "speaker_id": 1, "status": "ignored", "pts_us": 42, "text": text,
                })
        assert sender.await_count == (4 if diagnostics else 0)
        if diagnostics:
            messages = [call.args[0] for call in sender.await_args_list]
            assert all(m.topic == "voice.speaker-diagnostic" and m.participant_id == "wearer" and m.pts_us == 42
                       for m in messages)
            assert messages[0].data.decode() == "Speaker 1 [ignored] detected"
            assert messages[1].data.decode() == f"Speaker 1 [ignored]: {cfg.stop_phrase}"
        accepted.assert_not_awaited()
        partial.assert_not_awaited()
        final.assert_not_awaited()
        output.push_frame.assert_not_awaited()
        assert not processor._interrupted and "wearer" in processor._enrolled
        await processor._event("wearer", {
            "kind": "transcript", "speaker_id": 0, "text": "look around", "pts_us": 123,
        })
        await asyncio.gather(*output._input_tasks)
        query = accepted.call_args.args[0]
        assert not hasattr(query, "speaker_id")
        assert query.text == "look around" and query.timestamp_us == 123
        message = sender.call_args.args[0]
        assert message.topic == "voice.user-query" and message.participant_id == "wearer"
        assert message.pts_us == 123 and message.data.decode() == "Speaker 0: look around"
        assert gate._feeding_speaker_id is None
    finally:
        await processor.cleanup()
        await gate.cleanup()
        await output.cleanup()


@pytest.mark.parametrize("value", ["true", 1, None])
def test_diagnostic_setting_requires_boolean(value):
    with pytest.raises(ValueError, match="diagnostics"):
        _SpeakerConfig._from_mapping({"diagnostics": value})


@pytest.mark.asyncio
@pytest.mark.parametrize("invalid", [
    {}, {"speaker_id": -1}, {"speaker_id": True}, {"pts_us": "123"},
    {"status": None}, {"status": ""}, {"text": None},
])
async def test_malformed_diagnostic_cannot_reset_worker_enrollment(invalid):
    from xr_ai_voice._frames import _SpeakerEnrollmentFrame, _SpeakerTranscriptionFrame

    processor = _SpeakerSttProcessor(base_url=_SPEAKER_URL, cfg=_SpeakerConfig(diagnostics=True))
    complete = {"kind": "diagnostic", "speaker_id": 1, "pts_us": 123, "status": "ignored", "text": "noise"}
    malformed = {"kind": "diagnostic"} if not invalid else {**complete, **invalid}
    processor._client = SimpleNamespace(
        _feed=AsyncMock(return_value=[
            {"kind": "enrolled"}, malformed,
            {"kind": "transcript", "speaker_id": 7, "pts_us": 321, "text": "owner query"},
        ]),
        _forget=AsyncMock(), _close=AsyncMock(),
    )
    frames, delivered = [], asyncio.Event()

    async def push(frame, *_args):
        frames.append(frame)
        if isinstance(frame, _SpeakerTranscriptionFrame):
            delivered.set()

    processor.push_frame = push
    try:
        await processor.process_frame(ParticipantJoinedFrame("wearer"), FrameDirection.DOWNSTREAM)
        audio = InputAudioRawFrame(audio=bytes(320), sample_rate=16000, num_channels=1)
        audio.transport_source, audio.pts = "wearer", 123000
        await processor.process_frame(audio, FrameDirection.DOWNSTREAM)
        await asyncio.wait_for(delivered.wait(), 1)
        assert "wearer" in processor._enrolled and "wearer" in processor._tasks
        assert [frame.state for frame in frames if isinstance(frame, _SpeakerEnrollmentFrame)] == ["enrolled"]
        assert [frame.text for frame in frames if isinstance(frame, _SpeakerTranscriptionFrame)] == ["owner query"]
        processor._client._forget.assert_not_awaited()
    finally:
        await processor.cleanup()
    assert not processor._tasks and not processor._queues


@pytest.mark.asyncio
async def test_pipeline_silence_reaches_speaker_stream_without_mutating_shared_config(tmp_path):
    openings = []

    async def handler(socket):
        opening = json.loads(await socket.recv())
        openings.append(opening["config"]["silence_duration"])
        await socket.send(json.dumps({"service": "xr-ai-speaker-stt", "protocol": 5}))
        async for _audio in socket:
            await socket.send(json.dumps({"events": []}))

    async with serve(handler, "127.0.0.1", 0) as server:
        port = server.sockets[0].getsockname()[1]
        url = f"http://127.0.0.1:{port}"
        cfg = _voice_cfg(tmp_path, silence_duration=1.4)
        pipelines = []
        standalone = _SpeakerClient(cfg._speaker, url)
        try:
            for silence in (0.24, 0.67):
                transport = HubVoiceTransport()
                pipeline, _worker = _build_voice_pipeline(
                    transport=transport, stt=None, tts=SimpleNamespace(),
                    io_processor=_VoiceIOProcessor(AsyncMock()),
                    vad_cfg=VadConfig(silence_duration=silence), voice_gate_cfg=cfg,
                    speaker_base_url=url,
                )
                audio, gate = pipeline.processors[2:4]
                pipelines.append((audio, gate, transport))
                await audio._client._feed("wearer", bytes(640), 0)
            await standalone._feed("direct-client", bytes(640), 0)
            assert openings == [0.24, 0.67, 1.4]
            assert cfg._speaker.silence_duration == 1.4
        finally:
            await standalone._close()
            for audio, gate, transport in pipelines:
                await audio.cleanup()
                await gate.cleanup()
                transport.shutdown()


@pytest.mark.asyncio
async def test_pipeline_silence_reaches_batch_vad(tmp_path, monkeypatch):
    detectors = []

    class Detector:
        def __init__(self, **kwargs):
            detectors.append(kwargs)
        async def feed(self, *_args):
            pass

    monkeypatch.setattr("xr_ai_voice._processors.vad_stt.VadDetector", Detector)
    transport = HubVoiceTransport()
    pipeline, _worker = _build_voice_pipeline(
        transport=transport, stt=SimpleNamespace(), tts=SimpleNamespace(),
        io_processor=_VoiceIOProcessor(AsyncMock()),
        vad_cfg=VadConfig(silence_duration=0.24), voice_gate_cfg=_voice_cfg(tmp_path),
        speaker_base_url=None,
    )
    audio, gate = pipeline.processors[2:4]
    try:
        frame = InputAudioRawFrame(audio=bytes(640), sample_rate=16000, num_channels=1)
        frame.transport_source = "wearer"
        await audio.process_frame(frame, FrameDirection.DOWNSTREAM)
        assert len(detectors) == 1 and detectors[0]["silence_duration"] == 0.24
    finally:
        await audio.cleanup()
        await gate.cleanup()
        transport.shutdown()


def test_pipeline_rejects_silence_exceeding_speaker_utterance_limit(tmp_path):
    cfg = _voice_cfg(tmp_path, max_utterance_s=1.0)
    transport = HubVoiceTransport()
    try:
        with pytest.raises(ValueError, match="max_utterance_s must exceed silence_duration"):
            _build_voice_pipeline(
                transport=transport, stt=None, tts=SimpleNamespace(),
                io_processor=_VoiceIOProcessor(AsyncMock()),
                vad_cfg=VadConfig(silence_duration=1.0), voice_gate_cfg=cfg,
                speaker_base_url=_SPEAKER_URL,
            )
    finally:
        transport.shutdown()
