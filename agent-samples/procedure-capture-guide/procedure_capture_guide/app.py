# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run procedure capture or step-by-step guidance with shared speech and vision services.

Called by main.py, this module sets up the model clients and hub connection,
then brings VoiceAgent and the selected capability agent together in one runtime.
This module coordinates their startup, readiness, and cleanup without starting
the other capability's background work.

Refer to capture/agent.py for capture command handling and guide/agent.py for
guide execution and verification.
"""

from __future__ import annotations

import asyncio
from pathlib import Path

from xr_ai_hub import ProcessorEndpoint
from xr_ai_logging import setup_logging
from xr_ai_models import load_models_config, make_llm, make_stt, make_tts, make_vlm
from xr_ai_runtime import AgentRuntime
from xr_ai_tools.current_frame import CurrentFrameTool
from xr_ai_tools.image import ImageRegistry
from xr_ai_tools.vision import ImageQueryTool, MultiImageQueryTool
from xr_ai_voice import VadConfig, VoiceAgent, llm_update_combiner
from xr_ai_voicegate import load_voice_gate_config

from .capture.agent import CAPTURE_INPUT_TOPIC, CAPTURE_JOINED_TOPIC, CaptureAgent
from .capture.capturing import _Capture
from .config import AppConfig
from .guide.agent import GuideAgent
from .guide.events import INTERRUPTED_TOPIC, PARTICIPANT_JOINED_TOPIC, PARTICIPANT_LEFT_TOPIC, USER_QUERY_TOPIC
from .guide.guides import load_guide

_HUB_PUB = "ipc:///tmp/xr_hub_pub"
_HUB_PUSH = "ipc:///tmp/xr_hub_in"


async def capture_or_guide(
    config: AppConfig,
    *,
    ready_file: Path | None = None,
    _log_file: Path | None = None,
) -> None:
    if _log_file is None:
        setup_logging("app")
    # Validate approval and pin guide bytes before opening model or hub clients.
    selected_guide = None
    if config.mode == "guide":
        if config.guide is None:
            raise ValueError("guide mode requires guide configuration")
        selected_guide = load_guide(config.guide.guide_path)
    elif config.capture is None:
        raise ValueError("capture mode requires capture configuration")
    models = load_models_config(config.models_config)
    stt, tts, vlm = make_stt(models, "stt"), make_tts(models, "tts"), make_vlm(models, "vlm")
    llm = make_llm(models, "llm") if selected_guide is not None else None
    # Capture must finish draining after voice stops. Its frame and participant
    # endpoint therefore has a lifetime controlled by this composition layer.
    endpoint = ProcessorEndpoint(sub_addr=_HUB_PUB, push_addr=_HUB_PUSH)
    images = ImageRegistry()
    frames = CurrentFrameTool(
        endpoint=endpoint, images=images, frame_max_age_s=config.frame_max_age_s, frame_timeout_s=config.frame_timeout_s
    )
    runtime = AgentRuntime()
    capture = guide = None
    voice_options = {}
    probes = {"stt": stt.health, "tts": tts.health, "vlm": vlm.health}
    if selected_guide is None:
        capture_backend = _Capture(
            sessions_dir=config.capture.artifacts_dir / "sessions",
            current_frame=frames,
            images=images,
            query_images=MultiImageQueryTool(images=images, vlm=vlm, system_prompt=config.capture.caption_prompt),
            capture_fps=config.capture.capture_fps,
            caption_interval_s=config.capture.caption_interval_s,
        )
        # One owner orders command boundaries and admitted narration, including
        # repeated captures on the same participant connection.
        capture = runtime.register("capture", CaptureAgent(
            capture_backend, runtime=runtime, quality_config=config.capture.quality,
        ))
        endpoint.on_frame(capture.on_quality_frame)
        endpoint.on_participant(capture.receive)
        voice_options["participant_joined_topic"] = CAPTURE_JOINED_TOPIC
    else:
        guide = runtime.register("guide", GuideAgent(
            guide=selected_guide, llm=llm, current_frame=frames,
            image_query=ImageQueryTool(
                images=images, vlm=vlm,
                system_prompt=(Path(__file__).parent / "guide/prompts/guide_vision.txt").read_text(encoding="utf-8"),
            ),
            vision_timeout_s=config.guide.vision_timeout_s,
        ))
        guide.bind_runtime(runtime)
        probes["llm"] = llm.health
        voice_options = {
            "participant_joined_topic": PARTICIPANT_JOINED_TOPIC,
            "participant_left_topic": PARTICIPANT_LEFT_TOPIC,
            "interrupted_topic": INTERRUPTED_TOPIC,
            "interrupt_on_supersede": True,
            "combiner": llm_update_combiner(llm),
        }
    # Accepted voice input is delivered after prior speech is cancelled, so
    # each capture command cannot interrupt its own acknowledgement.
    voice = VoiceAgent(
        query_topic=CAPTURE_INPUT_TOPIC if capture is not None else USER_QUERY_TOPIC,
        stt=stt,
        tts=tts,
        vad=VadConfig(
            silence_duration=config.silence_duration,
            min_speech=config.min_speech,
            silero_threshold=config.silero_threshold,
            # Wait for the final utterance before interpreting capture commands;
            # a partial "stop" must not interrupt narration or acknowledgements.
            stop_probe_after_s=0,
            on_audio_utterance=(
                capture.on_audio_utterance if capture is not None and config.capture.quality.enabled else None
            ),
            on_audio_window=(
                capture.on_audio_window if capture is not None and config.capture.quality.enabled else None
            ),
        ),
        voice_gate=load_voice_gate_config(config.voice_gate_yaml),
        probes=probes,
        ready_file=ready_file,
        text_input=config.mode == "guide",
        **voice_options,
    )
    runtime.register("voice", voice)
    receiver = asyncio.create_task(endpoint.run())
    try:
        await endpoint.wait_until_running()
        async with runtime:
            await voice.run(runtime)
    finally:
        try:
            # Runtime shutdown drains message delivery, not agent-owned tasks
            # or filesystem threads. Explicitly finalize before closing resources.
            if capture is not None:
                await capture.close()
            if guide is not None:
                await guide.stop()
        finally:
            # stop() alone cannot wake an idle ZMQ receive. Drain captures
            # first, then cancel the receiver before closing its sockets.
            receiver.cancel()
            await asyncio.gather(receiver, return_exceptions=True)
            endpoint.stop()
            endpoint.close()
            images.clear()
            await vlm.close()
            if llm is not None:
                await llm.close()
