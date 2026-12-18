# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Private speaker-ASR behaviour settings and the session config sent to the service."""

from __future__ import annotations

import math
from dataclasses import dataclass, fields, replace

from ._conversation import _ConversationConfig

_SPEAKER_BEHAVIOUR = ("diagnostics", "timeout_s", "activity_threshold", "silence_duration", "max_utterance_s")
"""The settings a voice_gate.yaml ``speaker`` mapping may set."""


@dataclass(frozen=True)
class _SpeakerConfig(_ConversationConfig):
    diagnostics: bool = False
    timeout_s: float = 10.0
    activity_threshold: float = 0.7
    silence_duration: float = 0.6
    max_utterance_s: float = 30.0
    mode: str = "conversation"
    magic_phrases: tuple[str, ...] = ()
    followup_grace_s: float = 5.0
    stop_commands_enabled: bool = True

    def _validate(self) -> None:
        super()._validate()
        for name in ("activity_threshold", "silence_duration", "max_utterance_s", "timeout_s"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"speaker.{name} must be a positive finite number")
        if self.activity_threshold >= 1:
            raise ValueError("speaker.activity_threshold must be less than one")
        if self.max_utterance_s <= self.silence_duration:
            raise ValueError("speaker.max_utterance_s must exceed silence_duration")
        if not isinstance(self.diagnostics, bool):
            raise ValueError("speaker.diagnostics must be a boolean")

    def _validate_interaction(self) -> None:
        if not isinstance(self.mode, str) or self.mode not in {"always_on", "wake_only", "conversation", "hybrid"}:
            raise ValueError("speaker mode must be always_on, wake_only, conversation, or hybrid")
        if not isinstance(self.magic_phrases, (list, tuple)) or not all(
            isinstance(p, str) and p.strip() for p in self.magic_phrases
        ):
            raise ValueError("speaker magic_phrases must be a sequence of non-empty strings")
        if self.mode in {"wake_only", "hybrid"} and not self.magic_phrases:
            raise ValueError("speaker wake_only and hybrid modes require magic_phrases")
        if not isinstance(self.stop_commands_enabled, bool):
            raise ValueError("speaker stop_commands_enabled must be a boolean")
        grace = self.followup_grace_s
        if isinstance(grace, bool) or not isinstance(grace, (int, float)) or not math.isfinite(grace) or grace < 0:
            raise ValueError("speaker followup_grace_s must be finite and non-negative")

    @classmethod
    def _from_mapping(cls, raw: object) -> _SpeakerConfig:
        """Parse and validate a complete session config, as the service receives it."""
        if not isinstance(raw, dict):
            raise ValueError("speaker config must be a mapping")
        unknown = raw.keys() - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"unknown speaker settings: {sorted(unknown)}")
        cfg = cls(**raw)
        cfg._validate()
        cfg._validate_interaction()
        return replace(cfg, magic_phrases=tuple(cfg.magic_phrases))
