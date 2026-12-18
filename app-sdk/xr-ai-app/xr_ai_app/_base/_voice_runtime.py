# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The default voice agent the app builds from its config and the selected profile."""

from __future__ import annotations

from typing import TYPE_CHECKING

from xr_ai_models import ModelsConfig, make_tts

from .profiles import Profile
from .topics import INTERRUPTED, USER_QUERY

if TYPE_CHECKING:
    from xr_ai_voice import VoiceAgent

    from .app import App

_SPEAKER_STREAM = "speaker_stream"
"""The ``xr_ai_models`` adapter kind of speaker ASR, which ``VoiceAgent.from_models`` reads as ``speaker_stt``."""
_SPEECH_INPUT_NAMES = ("speaker_stt", "stt")


def models_for_voice(profile: Profile, speech_in: str = "speech_in") -> ModelsConfig:
    """Return the profile's models with the entry that fills ``speech_in`` under the name the voice package reads.

    ``VoiceAgent.from_models`` takes speech input from exactly one entry: ``speaker_stt`` (a ``speaker_stream``
    entry, speaker ASR) or ``stt`` (batch STT). Profiles fill ``speech_in`` through a ``roles`` map or an entry of
    that name, so the copy names that entry ``speaker_stt`` or ``stt`` by its adapter kind and drops the other name.
    The profile itself is unchanged; with no ``speech_in`` role the models pass through, so a plain ``speaker_stt``
    or ``stt`` entry still works.
    """
    try:
        entry = profile.resolve(speech_in)
    except KeyError:
        return profile.models
    spec = profile.models.entries[entry]
    name = "speaker_stt" if spec.adapter.kind == _SPEAKER_STREAM else "stt"
    entries = {key: value for key, value in profile.models.entries.items() if key not in _SPEECH_INPUT_NAMES}
    entries[name] = spec
    return ModelsConfig(entries)


def build_voice_agent(app: App, profile: Profile) -> VoiceAgent | None:
    """Build the voice agent for ``app``: speech models, voice gate, hub transport and topics.

    Returns ``None`` when ``voice.enabled`` is false. Speech in and out are the roles ``app.yaml`` names
    (``voice.speech_in``, ``voice.speech_out``), else the profile's ``speech_in`` and ``speech_out`` roles, else its
    entries named ``speaker_stt`` or ``stt``, and ``tts`` (what the voice package itself reads, so an agent sample's
    ``models.json`` works unchanged). A ``speaker_stream`` speech-in entry (the ``speaker_stt`` preset) selects
    speaker ASR at its endpoint; any other selects batch STT. The voice gate is ``voice.voice_gate_yaml``, else
    ``voice_gate.yaml`` beside ``app.yaml``; it only tunes behaviour. The agent never installs signal handlers
    (R7.3); ``App.stop`` ends it through ``request_stop``. ``app`` closes the TTS client, waits for it (and every
    bound role) before reporting ready, and reports busy/idle through the transport's endpoint.
    """
    from xr_ai_voice import HubVoiceTransport, VadConfig, VoiceAgent  # noqa: PLC0415
    from xr_ai_voicegate import load_voice_gate_config  # noqa: PLC0415

    config = app._config
    if not config.voice.enabled:
        return None
    speech_in = config.voice.speech_in or "speech_in"
    speech_out = config.voice.speech_out or ("speech_out" if _has(profile, "speech_out") else "tts")
    gate_file = config.voice.voice_gate_yaml or config.config_dir / "voice_gate.yaml"
    voice_gate = load_voice_gate_config(gate_file)
    entry = profile.resolve(speech_out)
    tts = make_tts(profile.models, entry)
    app._closeables.append(tts)
    app._probes.setdefault(entry, tts.health)
    transport = HubVoiceTransport()
    app._agent_status = transport.endpoint.set_status
    return VoiceAgent.from_models(
        models=models_for_voice(profile, speech_in),
        query_topic=USER_QUERY,
        tts=tts,
        vad=config.voice.vad or VadConfig(),
        voice_gate=voice_gate,
        ready_file=app._ready_file,
        text_input=config.voice.text_input,
        participant_joined_topic=None,  # presence has one publisher, the Hub component (R8.4)
        participant_left_topic=None,
        interrupted_topic=INTERRUPTED,
        interrupt_on_supersede=config.voice.interrupt_on_supersede,
        idle_timeout_secs=config.voice.idle_timeout_s,
        transport=transport,
        install_signal_handlers=False,
    )


def _has(profile: Profile, role: str) -> bool:
    try:
        profile.resolve(role)
    except KeyError:
        return False
    return True
