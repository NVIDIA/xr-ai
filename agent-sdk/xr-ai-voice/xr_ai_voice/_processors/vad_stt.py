# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""``VadSttProcessor`` — turns mic audio into transcriptions.

Lives at the head of the voice pipeline. For each
``InputAudioRawFrame`` it feeds the per-participant ``VadDetector``;
when the detector emits an utterance the processor sends it through the
injected ``STTService`` and pushes a ``TranscriptionFrame`` downstream.

VAD start/stop edges are forwarded as pipecat's built-in
``UserStartedSpeakingFrame`` / ``UserStoppedSpeakingFrame`` so the assistant
can cancel in-flight work on the moment speech starts.

Also runs bounded early STT probes shortly after speech-start. A stop-like
partial interrupts without waiting for VAD finalization but does not commit the
user's intent; final STT still decides between a global stop and an application
query. An optional partial-transcript callback can apply configured wake-phrase
rules and acknowledge a wake phrase before the user finishes the command.
"""
from __future__ import annotations

import asyncio
import time

import numpy as np
from collections import deque
from dataclasses import dataclass, field
from typing import Awaitable, Callable

import nemo_relay
from loguru import logger
from pipecat.frames.frames import (
    CancelFrame,
    EndFrame,
    Frame,
    InputAudioRawFrame,
    InterruptionFrame,
    TranscriptionFrame,
    UserStartedSpeakingFrame,
    UserStoppedSpeakingFrame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor

from xr_ai_models import STTService
from xr_ai_vad import VadDetector
from xr_ai_voicegate._phrases import STOP_RE

from .._frames import ParticipantLeftFrame, _TrackedInputAudioFrame, _UnrecognizedSpeechFrame


# True means the gate matched STOP; False requests another bounded probe.
PartialTranscriptHandler = Callable[[str, str], Awaitable[bool]]
FinalTranscriptHandler = Callable[[str, str, int], Awaitable[None]]
_MAX_PARTIAL_PROBES = 3
_PARTIAL_PROBE_TAIL_S = 0.12
_PARTIAL_PROBE_FINISH_GRACE_S = 0.15


@dataclass(frozen=True)
class VoiceAudioWindow:
    """One existing VAD window, for optional application audio diagnostics."""

    participant_id: str
    """Participant owning this received audio."""
    timestamp_us: int
    """Unix microseconds at the window start, derived from PCM presentation time."""
    duration_s: float
    """Duration of the classified PCM window."""
    power: float
    """Mean squared PCM amplitude normalized to digital full scale."""
    speech: bool
    """Whether Silero classified the window as speech."""
    source: tuple[str, int, int] | None = None
    """Track ID, original sample rate and channels of the last packet in the window."""
    mixed_source: bool = False
    """True if the window spans a change in microphone track or input format."""


@dataclass(frozen=True)
class VoiceAudioUtterance:
    """VAD finalization, emitted after its windows and before transcription."""

    participant_id: str
    """Participant owning the completed utterance."""
    timestamp_us: int | None
    """Unix microseconds of the packet crossing minimum speech duration, or None without a timestamped start."""


@dataclass(frozen=True)
class VadConfig:
    """Utterance endpointing and Silero-VAD tuning for :class:`VoiceAgent`.

    ``silence_duration`` controls finalization for either batch or speaker ASR.
    The other fields apply only to the batch-STT Silero path and mirror
    :class:`xr_ai_vad.VadDetector`.

    ``stop_probe_after_s`` — cadence in seconds for up to three STT probes of
    the partial audio buffer. This gives STOP commands a fast interruption path
    without replacing final transcription, and lets a configured wake phrase
    be acknowledged before the utterance ends. A phrase-gated utterance can
    make up to three partial STT requests plus the final request. Set to ``0``
    or negative to disable probes.
    """
    silence_duration:   float = 0.8
    """Seconds of silence that finalize an utterance with either ASR backend.

    Speaker ASR measures inactivity of the selected speaker and checks it at
    model-chunk boundaries; this is a threshold, not a response-latency bound.
    """

    min_speech:         float = 0.15
    """Minimum speech duration accepted as an utterance."""

    silero_threshold:   float = 0.5
    """Silero VAD speech-probability threshold."""

    stop_probe_after_s: float = 0.25
    """Cadence for bounded early wake and STOP transcription probes."""

    on_audio_window: Callable[[VoiceAudioWindow], None] | None = field(default=None, kw_only=True)
    """Optional synchronous observer of batch-STT VAD windows; must not block.

    Reuses existing detection, before voice-gate filtering. Applications must
    associate diagnostics with accepted input before acting on them. Speaker
    ASR does not produce these observations.
    """

    on_audio_utterance: Callable[[VoiceAudioUtterance], None] | None = field(default=None, kw_only=True)
    """Optional synchronous batch-STT finalization observer; must not block.

    Runs before STT, including at the VAD length limit. Like window diagnostics,
    this precedes voice-gate filtering; it does not imply accepted user input.
    """


class VadSttProcessor(FrameProcessor):
    """Consumes ``InputAudioRawFrame``; emits
    ``UserStartedSpeakingFrame`` / ``UserStoppedSpeakingFrame`` /
    ``TranscriptionFrame``.

    A single shared ``VadDetector`` is held per-participant. The pid is
    read from ``frame.transport_source`` (pipecat's standard hook for
    "which input track did this come from"). An unset transport_source
    means the transport adapter regressed — there is no usable pid to
    route assistant output / return-data / return-audio back to, so the
    frame is logged and dropped rather than silently dispatched with
    ``pid=''`` (which the hub drops on the floor anyway).
    """

    def __init__(
        self,
        *,
        stt: STTService,
        vad_cfg: VadConfig,
        on_partial_transcript: PartialTranscriptHandler | None = None,
        on_final_transcript: FinalTranscriptHandler | None = None,
    ) -> None:
        super().__init__()
        self._stt                   = stt
        self._vad_cfg               = vad_cfg
        self._on_partial_transcript = on_partial_transcript
        self._on_final_transcript   = on_final_transcript
        # The pipeline binds the gate's policy; standalone processors retain
        # default STOP recognition without requiring a voice-gate instance.
        self._matches_stop: Callable[[str], bool] = lambda text: STOP_RE.match(text) is not None
        self._gate_controls_partial_stop = False
        self._detectors: dict[str, VadDetector] = {}
        # Track which pid is currently in an utterance so on_utterance
        # can push the matching ``UserStoppedSpeakingFrame`` even though
        # the VAD callback itself is pid-agnostic.
        self._current_pid: str | None = None
        # Per-pid mutable audio buffer for the early STOP probe — present
        # only while an utterance is in flight. ``on_speech_start`` opens
        # the entry and ``on_utterance`` closes it.
        self._probe_buffer:   dict[str, bytearray] = {}
        self._probe_sr:       dict[str, int]       = {}
        # One probe task per pid, so a fresh speech_start can cancel a
        # lingering task before scheduling the next.
        self._probe_task:     dict[str, asyncio.Task] = {}
        self._probe_inflight: set[str] = set()
        # Presentation timestamp (ns) of the most recent audio frame per pid, and
        # the one captured at speech onset. The onset value anchors the resulting
        # transcript to when the participant started speaking rather than to when
        # STT finished, which can be seconds later.
        self._last_frame_pts: dict[str, int] = {}
        # Pending PCM spans retain each packet's presentation time, including gaps.
        # Diagnostics never supply the transcript clock.
        self._audio_spans: dict[str, deque] = {}
        self._utterance_pts:  dict[str, int] = {}

    # ── pipecat frame entrypoint ──────────────────────────────────────────────

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)

        if isinstance(frame, InputAudioRawFrame):
            await self._handle_audio(frame)
            return

        if isinstance(frame, (EndFrame, CancelFrame)):
            # Pipeline shutdown: tear down every pending probe task so a probe
            # cannot emit an interruption or wake acknowledgement after the
            # session has ended. The frame is still forwarded so the rest of
            # the pipeline stops normally.
            for pid in list(self._probe_task):
                await self._cancel_probe_task(pid)
            await self.push_frame(frame, direction)
            return

        if isinstance(frame, ParticipantLeftFrame):
            # Evict all per-pid state for the departing participant so the
            # detector / buffer / flag dicts don't grow without bound over a
            # long-lived session of joins and leaves. The frame is still
            # forwarded downstream so the gate / assistant / transport can react.
            await self._evict_participant(frame.participant_id)
            await self.push_frame(frame, direction)
            return

        await self.push_frame(frame, direction)

    # ── private ───────────────────────────────────────────────────────────────

    def _detector_for(self, pid: str) -> VadDetector:
        det = self._detectors.get(pid)
        if det is not None:
            return det

        async def on_speech_start() -> None:
            self._current_pid = pid
            # Await the cancelled task before scheduling the next probe so
            # the two tasks never overlap mid-push_frame.
            onset_pts = self._last_frame_pts.get(pid)
            if onset_pts is not None:
                self._utterance_pts[pid] = onset_pts
            await self._cancel_probe_task(pid)
            detector = self._detectors.get(pid)
            try:
                audio_snapshot, sample_rate = (
                    detector.snapshot_utterance() if detector else (b"", 0)
                )
            except AttributeError:
                # Lightweight detector doubles may only implement ``feed``.
                audio_snapshot, sample_rate = b"", 0
            self._probe_buffer[pid] = bytearray(audio_snapshot)
            self._probe_sr[pid] = sample_rate
            if self._vad_cfg.stop_probe_after_s > 0:
                # Own Relay scope stack: the probe's voice.stt scope overlaps the final transcription's.
                self._probe_task[pid] = asyncio.create_task(
                    self._run_partial_probes(pid),
                    name=f"vad-partial-probe-{pid}",
                    context=nemo_relay.fork_asyncio_context(),
                )
                logger.info(
                    "early transcript probe scheduled pid={!r} after={:.2f}s",
                    pid, self._vad_cfg.stop_probe_after_s,
                )
            logger.info("speech start pid={!r}", pid)
            f = UserStartedSpeakingFrame()
            f.transport_source = pid
            await self.push_frame(f)

        async def on_utterance(audio_bytes: bytes, sample_rate: int) -> None:
            onset_pts = self._utterance_pts.pop(pid, None)
            callback = self._vad_cfg.on_audio_utterance
            if callback is not None:
                try:
                    callback(VoiceAudioUtterance(pid, None if onset_pts is None else onset_pts // 1000))
                except Exception:  # noqa: BLE001 — optional diagnostics cannot stop transcription.
                    logger.exception("VAD utterance observer failed pid={!r}", pid)
            self._probe_buffer.pop(pid, None)
            self._probe_sr.pop(pid, None)
            await self._finish_probe_for_utterance(pid)

            dur_s = (len(audio_bytes) // 2) / max(sample_rate, 1)
            logger.info("utterance finalize pid={!r} dur={:.2f}s", pid, dur_s)

            # Order matters: pipecat consumers expect "user stopped speaking"
            # before the transcript so they can finalize turn state.
            f = UserStoppedSpeakingFrame()
            f.transport_source = pid
            await self.push_frame(f)
            try:
                text = await self._transcribe(
                    audio_bytes,
                    sample_rate=sample_rate,
                    participant_id=pid,
                    mode="final",
                )
            except Exception:
                logger.exception("stt transcribe failed pid={!r}", pid)
                await self.push_frame(_UnrecognizedSpeechFrame(participant_id=pid))
                return
            if not text:
                await self.push_frame(_UnrecognizedSpeechFrame(participant_id=pid))
                return
            tf = TranscriptionFrame(
                text      = text,
                user_id   = pid,
                timestamp = _now_iso(),
            )
            # Propagate the pid on transport_source too — downstream
            # processors that key on the pipecat-standard field (rather
            # than user_id) need the same value.
            tf.transport_source = pid
            # Anchor the transcript to speech onset, not to STT completion.
            tf.pts = onset_pts
            if self._on_final_transcript is not None:
                await self._on_final_transcript(
                    pid,
                    text,
                    tf.pts // 1_000 if tf.pts is not None else time.time_ns() // 1_000,
                )
            await self.push_frame(tf)

        def observe(pcm: bytes, sample_rate: int, speech: bool) -> None:
            spans = self._audio_spans[pid]
            stamp, _, offset, source = spans[0]
            first_source = source
            mixed_source = False
            pts = None if stamp is None else stamp + offset * 1_000_000_000 // sample_rate
            remaining = len(pcm) // 2
            while remaining:
                stamp, count, offset, source = spans.popleft()
                mixed_source |= source != first_source
                used = min(remaining, count - offset)
                remaining -= used
                if offset + used < count:
                    spans.appendleft((stamp, count, offset + used, source))
            if pts is not None:
                samples = np.frombuffer(pcm, dtype="<i2").astype(np.float64) / 32768.0
                self._vad_cfg.on_audio_window(VoiceAudioWindow(
                    participant_id=pid, timestamp_us=pts // 1000,
                    duration_s=len(samples) / sample_rate,
                    power=float(np.mean(samples * samples)), speech=speech, source=source, mixed_source=mixed_source,
                ))

        observer = {"on_window": observe} if self._vad_cfg.on_audio_window is not None else {}
        det = VadDetector(
            **observer,
            on_utterance      = on_utterance,
            on_speech_start   = on_speech_start,
            silence_duration  = self._vad_cfg.silence_duration,
            min_speech        = self._vad_cfg.min_speech,
            silero_threshold  = self._vad_cfg.silero_threshold,
        )
        self._detectors[pid] = det
        return det

    async def _handle_audio(self, frame: InputAudioRawFrame) -> None:
        pid = frame.transport_source
        if not pid:
            # The transport adapter is responsible for populating
            # transport_source with the participant id. If it is missing
            # there is no usable routing target for any downstream
            # response — log loudly and drop rather than dispatch with
            # pid='' (which the hub would drop silently anyway).
            logger.error(
                "VadSttProcessor dropped InputAudioRawFrame with no "
                "transport_source — transport adapter regression?",
            )
            return
        det = self._detector_for(pid)

        # Recorded before ``feed`` so a synchronous ``on_speech_start`` sees the
        # pts of the chunk that triggered it.
        if frame.pts is not None:
            self._last_frame_pts[pid] = frame.pts
        if self._vad_cfg.on_audio_window is not None and frame.audio:
            source = None
            if isinstance(frame, _TrackedInputAudioFrame):
                source = (frame.track_id, *(frame.source_format or (frame.sample_rate, frame.num_channels)))
            self._audio_spans.setdefault(pid, deque()).append((frame.pts, len(frame.audio) // 2, 0, source))

        await det.feed(frame.audio, frame.sample_rate)

        # Accumulate audio for the probe only while speech is active —
        # the dict entry is opened in on_speech_start and closed in
        # on_utterance. Append AFTER ``feed`` so the chunk that triggered
        # on_speech_start lands in the buffer, unless it also finalized the
        # utterance and closed the buffer.
        buf = self._probe_buffer.get(pid)
        if buf is not None:
            buf.extend(frame.audio)
            self._probe_sr[pid] = frame.sample_rate

    async def _run_partial_probes(self, pid: str) -> None:
        """Probe partial audio for STOP and an optional wake acknowledgement."""
        attempts = _MAX_PARTIAL_PROBES if self._on_partial_transcript else 1
        started = time.monotonic()
        for attempt in range(1, attempts + 1):
            try:
                due = started + attempt * self._vad_cfg.stop_probe_after_s
                await asyncio.sleep(max(0.0, due - time.monotonic()))
            except asyncio.CancelledError:
                return

            buf = self._probe_buffer.get(pid)
            sr = self._probe_sr.get(pid, 0)
            if not buf or sr <= 0:
                return

            audio = bytes(buf) + bytes(round(sr * _PARTIAL_PROBE_TAIL_S) * 2)
            before = time.monotonic()
            self._probe_inflight.add(pid)
            try:
                try:
                    text = await self._transcribe(
                        audio,
                        sample_rate=sr,
                        participant_id=pid,
                        mode="partial-probe",
                        attempt=attempt,
                    )
                except asyncio.CancelledError:
                    return
                except Exception:
                    logger.exception("partial-probe stt transcribe failed pid={!r}", pid)
                    return

                stop_matched = bool(text and self._matches_stop(text))
                logger.info(
                    "early transcript probe fired pid={!r} attempt={} latency_ms={} stop_matched={}",
                    pid, attempt, round((time.monotonic() - before) * 1000),
                    stop_matched,
                )
                if stop_matched and not self._gate_controls_partial_stop:
                    await self._emit_early_interruption(pid, text)
                    return

                if text and self._on_partial_transcript is not None:
                    try:
                        decision = await self._on_partial_transcript(pid, text)
                    except asyncio.CancelledError:
                        return
                    except Exception:
                        logger.exception("partial-transcript handler failed pid={!r}", pid)
                        return
                    if decision is True:
                        logger.info("gate-aware partial STOP matched pid={!r}", pid)
                        await self._emit_early_interruption(pid, text)
                        return
            finally:
                self._probe_inflight.discard(pid)
            if pid not in self._probe_buffer:
                return

    async def _transcribe(
        self,
        audio: bytes,
        *,
        sample_rate: int,
        participant_id: str,
        mode: str,
        attempt: int | None = None,
    ) -> str:
        metadata: dict[str, object] = {
            "participant_id": participant_id,
            "mode": mode,
        }
        if attempt is not None:
            metadata["attempt"] = attempt
        with nemo_relay.scope.scope(
            "voice.stt",
            nemo_relay.ScopeType.Function,
            input={
                "audio_bytes": len(audio),
                "audio_duration_ms": round(
                    (len(audio) // 2) * 1_000 / max(sample_rate, 1),
                    3,
                ),
                "sample_rate": sample_rate,
            },
            metadata=metadata,
        ):
            text = await self._stt.transcribe(audio, sample_rate=sample_rate)
            nemo_relay.scope.event(
                "voice.stt.result",
                data={"text": text},
                metadata={"status": "completed" if text else "empty"},
            )
            return text

    async def _emit_early_interruption(self, pid: str, text: str) -> None:
        """Cancel active output without treating partial STT as final intent."""

        # Race guard: if on_utterance already closed the buffer between
        # the STT await returning and this check, the cancellation simply
        # hasn't propagated yet. Bow out — the finalize path will handle
        # the rest.
        if pid not in self._probe_buffer:
            return

        logger.debug(
            "VadSttProcessor early-probe interruption pid={!r} text={!r}",
            pid,
            text,
        )
        f = InterruptionFrame()
        f.transport_source = pid
        await self.push_frame(f)

    async def _evict_participant(self, pid: str) -> None:
        """Drop all per-pid state when a participant leaves.

        ``_detectors`` and the probe-related dicts/sets are keyed by pid and
        are otherwise only ever added to (on first audio / speech-start), so
        without an eviction path they grow unbounded across a session's
        join/leave churn. Cancel any live probe task first so it can't fire
        against torn-down state, then pop every per-pid entry.
        """
        await self._cancel_probe_task(pid)
        self._detectors.pop(pid, None)
        self._probe_buffer.pop(pid, None)
        self._probe_sr.pop(pid, None)
        self._last_frame_pts.pop(pid, None)
        self._audio_spans.pop(pid, None)
        self._utterance_pts.pop(pid, None)
        if self._current_pid == pid:
            self._current_pid = None
        logger.info("evicted per-participant VAD state pid={!r}", pid)

    async def _finish_probe_for_utterance(self, pid: str) -> None:
        """Give active STT a short grace period; cancel all other probes."""
        task = self._probe_task.get(pid)
        if task is None or task.done() or pid not in self._probe_inflight:
            await self._cancel_probe_task(pid)
            return
        self._probe_task.pop(pid, None)
        try:
            await asyncio.wait_for(task, timeout=_PARTIAL_PROBE_FINISH_GRACE_S)
        except TimeoutError:
            logger.info("partial probe grace expired pid={!r}", pid)
        except asyncio.CancelledError:
            logger.debug("partial probe cancelled during finalization pid={!r}", pid)
        except Exception:
            logger.exception("partial probe completion raised pid={!r}", pid)

    async def _cancel_probe_task(self, pid: str) -> None:
        """Cancel a pending probe task and await its teardown.

        Awaiting is what closes the race that produces intermittent
        ``coroutine '...__process_frame_task_handler' was never awaited``
        warnings: a cancelled probe may still be mid
        ``await self.push_frame(...)`` (frame already queued at the
        downstream processor's ``__input_queue``) when the next
        ``on_speech_start`` fires. If we don't wait for that
        cancellation to land, two probe tasks briefly overlap and
        downstream cancel-and-recreate-process-task cycles can race
        against the in-flight push, leaving the freshly-created
        downstream process-task coroutine un-scheduled.

        Swallow ``CancelledError`` from the task — the cancellation is
        ours; surfacing it would propagate back into ``on_speech_start``
        / ``on_utterance`` and abort the rest of those callbacks for no
        reason.
        """
        task = self._probe_task.pop(pid, None)
        if task is None or task.done():
            return
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            # Expected: we cancelled this probe ourselves; awaiting it raises
            # CancelledError, which we swallow so a fresh probe can't overlap the
            # one being torn down.
            pass
        except Exception:
            logger.exception("stop-probe cancel raised pid={!r}", pid)


def _now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime())
