# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Private speaker-enrolled alternative to the VAD and batch-STT processor."""

from __future__ import annotations

import asyncio
import time

from loguru import logger
from pipecat.frames.frames import (
    CancelFrame,
    EndFrame,
    Frame,
    InputAudioRawFrame,
    InterruptionFrame,
    UserStartedSpeakingFrame,
    UserStoppedSpeakingFrame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from xr_ai_voicegate._phrases import STOP_RE
from xr_ai_voicegate._speaker import _SpeakerConfig

from .._frames import (
    ParticipantJoinedFrame,
    ParticipantLeftFrame,
    _SpeakerDiagnosticFrame,
    _SpeakerEnrollmentFrame,
    _SpeakerTranscriptionFrame,
    _SpeakerTurnFrame,
    _UnrecognizedSpeechFrame,
)
from .._speaker_client import _SpeakerClient

# Two seconds at the hub's 10 ms cadence, including any retained frame.
_MAX_QUEUED_FRAMES = 200
# Cap coalescing at one default-model hop so its events do not wait for
# another hop: 160 ms of signed 16-bit mono PCM at 16 kHz.
_COALESCED_AUDIO_BYTES = 5120


class _SpeakerSttProcessor(FrameProcessor):
    def __init__(
        self, *, cfg: _SpeakerConfig, base_url: str, on_partial_transcript=None, on_final_transcript=None,
    ) -> None:
        super().__init__()
        self._cfg = cfg
        self._client = _SpeakerClient(cfg, base_url)
        self._on_partial = on_partial_transcript
        self._on_final = on_final_transcript
        self._enrolled: set[str] = set()
        self._interrupted: set[str] = set()
        # Participants with a started utterance the server has not stopped yet.
        self._utterances: set[str] = set()
        self._queues: dict[str, asyncio.Queue] = {}
        self._tasks: dict[str, asyncio.Task] = {}
        self._queued_bytes: dict[str, int] = {}
        # Counts include a dequeued frame retained for the next bounded batch.
        self._queued_frames: dict[str, int] = {}
        self._retry_after: dict[str, float] = {}
        self._closed = False
        self._participants: set[str] = set()
        self._lifecycles: dict[str, object] = {}
        self._tracks: dict[str, str] = {}

    async def cleanup(self) -> None:
        await self._shutdown()
        await super().cleanup()

    async def _shutdown(self) -> None:
        self._closed = True
        self._participants.clear()
        self._lifecycles.clear()
        for task in list(self._tasks.values()):
            task.cancel()
        await asyncio.gather(*list(self._tasks.values()), return_exceptions=True)
        await self._client._close()
        self._enrolled.clear()
        self._interrupted.clear()
        self._utterances.clear()
        self._retry_after.clear()
        self._tracks.clear()

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        if isinstance(frame, (EndFrame, CancelFrame)):
            await self._shutdown()
        elif isinstance(frame, ParticipantJoinedFrame):
            if self._closed:
                return
            pid = frame.participant_id
            replacing = pid in self._lifecycles
            self._lifecycles[pid] = object()
            if not await self._replace_worker(pid, reset=replacing):
                return
            self._retry_after.pop(pid, None)
            self._tracks.pop(pid, None)
        elif isinstance(frame, ParticipantLeftFrame):
            pid = frame.participant_id
            self._lifecycles.pop(pid, None)
            self._participants.discard(pid)
            await self._cancel_worker(pid)
            self._retry_after.pop(pid, None)
            self._enrolled.discard(pid)
            self._interrupted.discard(pid)
            self._utterances.discard(pid)
            self._tracks.pop(pid, None)
        elif isinstance(frame, InputAudioRawFrame):
            pid = frame.transport_source
            if not pid or self._closed or pid not in self._participants:
                return
            if frame.sample_rate != 16000 or frame.num_channels != 1:
                raise ValueError("speaker ASR requires 16 kHz mono PCM")
            if len(frame.audio) > 32000 or len(frame.audio) % 2:
                raise ValueError("speaker ASR expects at most one second of signed 16-bit PCM")
            track = getattr(frame, "track_id", "")
            if track and self._tracks.get(pid, track) != track:
                if not await self._replace_worker(pid):
                    return
            if track:
                self._tracks[pid] = track
            if time.monotonic() < self._retry_after.get(pid, 0):
                return
            pts_us = frame.pts // 1_000 if frame.pts is not None else time.time_ns() // 1_000
            queue = self._queues.get(pid)
            if queue is None:
                # Room for the backlog plus at most one merged skip marker.
                queue = asyncio.Queue(maxsize=_MAX_QUEUED_FRAMES + 1)
                self._queues[pid] = queue
                self._queued_bytes[pid] = 0
                self._queued_frames[pid] = 0
                self._tasks[pid] = asyncio.create_task(self._run(pid, queue), name=f"speaker-stt-{pid}")
            # Bound both frame count and duration. Delayed control phrases must
            # not be replayed after overload, so the backlog is dropped and the
            # service told how much audio is missing; enrollment survives.
            if (
                self._queued_frames[pid] >= _MAX_QUEUED_FRAMES
                or self._queued_bytes[pid] + len(frame.audio) > 64000
            ):
                logger.warning("speaker ASR overloaded; dropping queued audio pid={!r}", pid)
                self._drop_backlog(pid, queue, len(frame.audio))
                return
            self._queued_bytes[pid] += len(frame.audio)
            self._queued_frames[pid] += 1
            queue.put_nowait((frame.audio, pts_us))
            return
        await self.push_frame(frame, direction)

    def _drop_backlog(self, pid: str, queue: asyncio.Queue, skipped: int) -> None:
        """Replace queued audio with one marker for the dropped byte count."""
        while True:
            try:
                audio, value = queue.get_nowait()
            except asyncio.QueueEmpty:
                break
            if audio is None:
                skipped += value
            else:
                skipped += len(audio)
                self._queued_bytes[pid] -= len(audio)
                self._queued_frames[pid] -= 1
        queue.put_nowait((None, skipped))

    async def _run(self, pid: str, queue: asyncio.Queue) -> None:
        task = asyncio.current_task()
        # A retained frame stays in backlog counts and is discarded with its
        # owning queue when this worker is cancelled. It predates any backlog
        # dropped behind it, so it is still sent before the skip marker.
        pending = None
        try:
            while True:
                audio, value = pending if pending is not None else await queue.get()
                pending = None
                if audio is None:
                    # Skip markers carry dropped bytes, not a timestamp.
                    events = await self._client._skip(pid, value // 2)
                    if self._closed or pid not in self._participants or self._tasks.get(pid) is not task:
                        return
                    # The skipped utterance cannot grant a later query wake
                    # permission; this does not revoke speaker enrollment.
                    await self.push_frame(_UnrecognizedSpeechFrame(participant_id=pid))
                else:
                    parts = [audio]
                    size = len(audio)
                    while size < _COALESCED_AUDIO_BYTES:
                        try:
                            item = queue.get_nowait()
                        except asyncio.QueueEmpty:
                            break
                        if item[0] is None or size + len(item[0]) > _COALESCED_AUDIO_BYTES:
                            pending = item
                            break
                        parts.append(item[0])
                        size += len(item[0])
                    self._queued_bytes[pid] -= size
                    self._queued_frames[pid] -= len(parts)
                    events = await self._client._feed(pid, b"".join(parts), value)
                for event in events:
                    if self._closed or pid not in self._participants or self._tasks.get(pid) is not task:
                        return
                    await self._event(pid, event)
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("speaker ASR unavailable; enrollment reset pid={!r}", pid)
            if not self._closed and pid in self._participants and self._tasks.get(pid) is task:
                await self._reset(pid)
        finally:
            try:
                # Best-effort cleanup must not hold up disconnect or overload
                # handling when the inference service is unavailable.
                async with asyncio.timeout(min(0.25, self._cfg.timeout_s)):
                    await self._client._forget(pid)
            except Exception:
                logger.warning("speaker session cleanup failed pid={!r}", pid)
            finally:
                if self._tasks.get(pid) is task:
                    self._tasks.pop(pid, None)
                if self._queues.get(pid) is queue:
                    self._queues.pop(pid, None)
                    self._queued_bytes.pop(pid, None)
                    self._queued_frames.pop(pid, None)

    async def _cancel_worker(self, pid: str) -> None:
        task = self._tasks.get(pid)
        if task is not None:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    async def _replace_worker(self, pid: str, *, reset: bool = True) -> bool:
        """Revoke the old worker before draining; readmit only its current join."""
        lifecycle = self._lifecycles.get(pid)
        self._participants.discard(pid)
        self._enrolled.discard(pid)
        self._interrupted.discard(pid)
        await self._cancel_worker(pid)
        await self._end_utterance(pid)
        if self._closed or lifecycle is None or self._lifecycles.get(pid) is not lifecycle:
            return False
        if reset:
            await self._reset(pid, retry=False)
        if self._closed or self._lifecycles.get(pid) is not lifecycle:
            return False
        self._participants.add(pid)
        return True

    async def _reset(self, pid: str, *, retry: bool = True) -> None:
        if retry:
            self._retry_after[pid] = time.monotonic() + 2.0
        else:
            self._retry_after.pop(pid, None)
        self._enrolled.discard(pid)
        self._interrupted.discard(pid)
        await self._end_utterance(pid)
        await self.push_frame(_SpeakerEnrollmentFrame(pid, "reset"))

    async def _end_utterance(self, pid: str) -> None:
        """Stop an utterance whose stop event can no longer arrive.

        Speech events are dropped once enrollment ends, so without this the
        participant would stay speaking downstream and hold back voice updates.
        """

        if pid not in self._utterances:
            return
        self._utterances.discard(pid)
        frame = UserStoppedSpeakingFrame()
        frame.transport_source = pid
        await self.push_frame(frame)

    async def _event(self, pid: str, event: dict) -> None:
        kind = event["kind"]
        if kind in {"one_shot", "wake_ready"}:
            if self._cfg.mode not in {"always_on", "wake_only", "hybrid"} or pid in self._enrolled:
                raise ValueError("one-turn authorization is invalid for the current speaker state")
            speaker, pts = event.get("speaker_id"), event.get("pts_us")
            text = event.get("text") if kind == "one_shot" else ""
            fresh = event.get("fresh_match") if kind == "one_shot" else True
            if (
                type(speaker) is not int or speaker < 0 or type(pts) is not int or pts < 0
                or not isinstance(text, str) or (kind == "one_shot" and not text.strip())
                or not isinstance(fresh, bool)
            ):
                raise ValueError("malformed speaker one-turn authorization")
            if text and self._on_final is not None:
                await self._on_final(pid, text, pts)
            await self.push_frame(_SpeakerTurnFrame(pid, speaker, text, pts, fresh))
            return
        if kind == "diagnostic":
            if self._cfg.diagnostics:
                speaker, pts = event.get("speaker_id"), event.get("pts_us")
                status, text = event.get("status"), event.get("text")
                if (
                    type(speaker) is not int or speaker < 0 or type(pts) is not int or pts < 0
                    or not isinstance(status, str) or not status.strip() or not isinstance(text, str)
                ):
                    logger.warning("malformed speaker diagnostic discarded pid={!r}", pid)
                    return
                await self.push_frame(_SpeakerDiagnosticFrame(
                    participant_id=pid, speaker_id=speaker, status=status, text=text, pts_us=pts,
                ))
            return
        if kind in {"enrolled", "released", "reset"}:
            if kind == "enrolled":
                self._enrolled.add(pid)
            else:
                self._enrolled.discard(pid)
                await self._end_utterance(pid)
            self._interrupted.discard(pid)
            await self.push_frame(_SpeakerEnrollmentFrame(pid, kind))
            return
        if pid not in self._enrolled:
            return
        if kind == "speech_start":
            self._interrupted.discard(pid)
            self._utterances.add(pid)
            frame = UserStartedSpeakingFrame()
        elif kind == "speech_stop":
            self._utterances.discard(pid)
            frame = UserStoppedSpeakingFrame()
        elif kind == "partial":
            text = event["text"]
            if self._cfg._could_be_control(text):
                return
            # The assembled pipeline owns STOP policy, including its opt-out.
            # Only standalone processors fall back to default recognition.
            stop = (
                await self._on_partial(pid, text)
                if self._on_partial is not None else bool(STOP_RE.match(text))
            )
            if not stop or pid in self._interrupted:
                return
            self._interrupted.add(pid)
            frame = InterruptionFrame()
        elif kind in {"transcript", "control_pending"}:
            text = event["text"]
            pts_us = event["pts_us"]
            if kind == "transcript" and self._on_final is not None:
                await self._on_final(pid, text, pts_us)
            frame = _SpeakerTranscriptionFrame(
                text=text, user_id=pid, timestamp=str(pts_us), speaker_id=event.get("speaker_id"),
                _control_pending=kind == "control_pending", _released=event.get("released", ""),
            )
            frame.pts = pts_us * 1_000
        else:
            raise ValueError(f"unknown speaker event: {kind}")
        frame.transport_source = pid
        await self.push_frame(frame)
