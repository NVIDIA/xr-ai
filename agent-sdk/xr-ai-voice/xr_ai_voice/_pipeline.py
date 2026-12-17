# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Private assembly for the unified voice pipeline.

One call composes:

    input → VadStt → VoiceGate → runtime I/O → StreamingTts → output

and returns the assembled :class:`Pipeline` plus a :class:`PipelineWorker`
ready for :meth:`WorkerRunner.run`. `VoiceAgent` owns this private assembly
path through its internal media session.
"""
from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import replace

from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineWorker

from xr_ai_models import STTService, TTSService
from xr_ai_voicegate import VoiceGateConfig

from ._processors.io import _VoiceIOProcessor
from ._processors.streaming_tts import StreamingTtsProcessor
from ._processors.vad_stt import VadConfig, VadSttProcessor
from ._processors.voice_gate import VoiceGateProcessor
from ._processors.speaker_stt import _SpeakerSttProcessor
from ._transport import HubVoiceTransport


def _build_voice_pipeline(
    *,
    transport: HubVoiceTransport,
    stt: STTService | None,
    tts: TTSService,
    io_processor: _VoiceIOProcessor,
    vad_cfg: VadConfig,
    voice_gate_cfg: VoiceGateConfig,
    on_final_transcript: Callable[[str, str, int], Awaitable[None]] | None = None,
    text_topic: str = "agent.response",
    idle_timeout_secs: float | None = None,
    speaker_base_url: str | None = None,
) -> tuple[Pipeline, PipelineWorker]:
    """Assemble the unified voice pipeline.

    The builder creates :class:`VoiceGateProcessor` first because its
    embedded :class:`xr_ai_voicegate.VoiceGate` is shared with
    :class:`StreamingTtsProcessor` — the TTS processor calls
    ``gate.observe_tts_wav`` so the listening chime gets built at the
    right sample rate.

    ``text_topic`` controls the per-turn data-channel echo emitted by
    :class:`StreamingTtsProcessor`. Set to ``""`` to opt out — samples
    whose handler pushes its own response data message (e.g.
    xr-render-demo) want this off to avoid duplicate sends.

    ``idle_timeout_secs`` controls pipecat's idle-timeout auto-cancel.
    **Disabled by default** (``None``): the pipeline is *never* cancelled for
    inactivity, so a quiet session stays connected indefinitely — important
    for XR sessions where the user may simply not be speaking. Set a positive
    number of seconds to opt in: the worker then cancels the pipeline (and its
    runner) after that long with no user/bot speech. We pass this explicitly
    rather than inheriting pipecat's default, which is ``cancel_on_idle_timeout
    =True`` at ``IDLE_TIMEOUT_SECS`` — i.e. on by default upstream, which would
    silently drop idle sessions.

    ``speaker_base_url`` selects speaker ASR at that address; otherwise the
    pipeline transcribes with batch ``stt``.
    """
    voice_gate_proc = VoiceGateProcessor(
        cfg=voice_gate_cfg, tts=tts, use_speaker_asr=speaker_base_url is not None,
    )
    # Control phrases and closed-session speech must not reach caption sinks.
    if voice_gate_cfg._conversation is not None:
        voice_gate_proc._on_conversation_transcript = on_final_transcript
        on_final_transcript = None
    streaming_tts   = StreamingTtsProcessor(
        tts        = tts,
        voice_gate = voice_gate_proc.gate,
        transport  = transport,
        text_topic = text_topic,
    )
    voice_gate_proc.set_tts_response_active_probe(
        streaming_tts.has_active_response,
    )
    if speaker_base_url is not None:
        speaker_cfg = replace(voice_gate_cfg._speaker, silence_duration=vad_cfg.silence_duration)
        speaker_cfg._validate()
        vad_stt = _SpeakerSttProcessor(
            cfg=speaker_cfg,
            base_url=speaker_base_url,
            on_partial_transcript=(
                voice_gate_proc.handle_partial_transcript
                if voice_gate_cfg._conversation is not None else None
            ),
            on_final_transcript=on_final_transcript,
        )
    else:
        vad_stt = VadSttProcessor(
            stt=stt,
            vad_cfg=vad_cfg,
            on_partial_transcript=(
                voice_gate_proc.handle_partial_transcript
                if voice_gate_cfg.magic_phrases or voice_gate_cfg._conversation is not None else None
            ),
            on_final_transcript=on_final_transcript,
        )
        vad_stt._matches_stop = voice_gate_proc.gate._matches_stop
        vad_stt._gate_controls_partial_stop = voice_gate_cfg._conversation is not None

    pipeline = Pipeline([
        transport.input(),
        vad_stt,
        voice_gate_proc,
        io_processor,
        streaming_tts,
        transport.output(),
    ])
    if idle_timeout_secs is None:
        # Disabled: never cancel the pipeline for inactivity. Override
        # pipecat's on-by-default idle cancel (and the runner cancel) so a
        # quiet XR session is not silently dropped.
        worker = PipelineWorker(
            pipeline,
            idle_timeout_secs=None,
            cancel_on_idle_timeout=False,
            cancel_runner_on_idle_timeout=False,
        )
    else:
        worker = PipelineWorker(
            pipeline,
            idle_timeout_secs=idle_timeout_secs,
            cancel_on_idle_timeout=True,
        )
    return pipeline, worker


__all__ = ["_build_voice_pipeline"]
