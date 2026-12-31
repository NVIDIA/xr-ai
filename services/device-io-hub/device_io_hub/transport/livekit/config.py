# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Configuration for the LiveKit connector."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

_DEFAULT_RETURN_AUDIO_MAX_BUFFER_S = 3.0
_DEFAULT_INCOMING_FILE_MAX_BYTES = 16 * 1024 * 1024
_DEFAULT_INCOMING_FILE_MAX_CONCURRENT = 8
_DEFAULT_INCOMING_FILE_MAX_CONCURRENT_PER_PARTICIPANT = 2
_DEFAULT_INCOMING_FILE_IDLE_TIMEOUT_S = 10.0
_DEFAULT_INCOMING_FILE_TOTAL_TIMEOUT_S = 60.0
_DEFAULT_INCOMING_FILE_IPC_HWM = 2


def _validate_return_audio_max_buffer_s(value: object) -> float:
    if isinstance(value, bool):
        raise ValueError(
            "return_audio_max_buffer_s must be a finite number greater than 0, "
            f"got {value!r}"
        )
    try:
        max_buffer_s = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "return_audio_max_buffer_s must be a finite number greater than 0, "
            f"got {value!r}"
        ) from exc
    if not math.isfinite(max_buffer_s) or max_buffer_s <= 0:
        raise ValueError(
            "return_audio_max_buffer_s must be a finite number greater than 0, "
            f"got {value!r}"
        )
    return max_buffer_s


def _positive_int(name: str, value: object) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    try:
        parsed = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a positive integer, got {value!r}") from exc
    if parsed <= 0 or parsed != value:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return parsed


def _positive_float(name: str, value: object) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a finite number greater than 0, got {value!r}")
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite number greater than 0, got {value!r}") from exc
    if not math.isfinite(parsed) or parsed <= 0:
        raise ValueError(f"{name} must be a finite number greater than 0, got {value!r}")
    return parsed


@dataclass
class LiveKitConnectorConfig:
    room_name: str = "xr-room"
    lk_internal_url: str = "ws://127.0.0.1:7880"
    lk_token_url: str = "https://127.0.0.1:7883/token"
    identity: str = "xr-hub-connector"

    # ── IPC hub ZMQ addresses ─────────────────────────────────────────────────
    hub_push_addr: str = "ipc:///tmp/xr_hub_in"
    hub_sub_addr:  str = "ipc:///tmp/xr_hub_pub"
    hub_file_push_addr: str = "ipc:///tmp/xr_hub_file_in"
    hub_file_sub_addr:  str = "ipc:///tmp/xr_hub_file_pub"

    # ── Completed client-to-agent files ─────────────────────────────────────
    incoming_file_max_bytes: int = _DEFAULT_INCOMING_FILE_MAX_BYTES
    incoming_file_max_concurrent: int = _DEFAULT_INCOMING_FILE_MAX_CONCURRENT
    incoming_file_max_concurrent_per_participant: int = (
        _DEFAULT_INCOMING_FILE_MAX_CONCURRENT_PER_PARTICIPANT
    )
    incoming_file_idle_timeout_s: float = _DEFAULT_INCOMING_FILE_IDLE_TIMEOUT_S
    incoming_file_total_timeout_s: float = _DEFAULT_INCOMING_FILE_TOTAL_TIMEOUT_S
    incoming_file_ipc_hwm: int = _DEFAULT_INCOMING_FILE_IPC_HWM

    # ── Shared-memory ring buffer ──────────────────────────────────────────────
    shm_num_slots:       int = 10
    shm_max_frame_bytes: int = 12_441_600   # 4K NV12

    # ── Return audio pacing ───────────────────────────────────────────────────
    # Maximum queued TTS audio duration per participant. The oldest queued
    # frames are dropped when a producer exceeds this hard bound.
    return_audio_max_buffer_s: float = _DEFAULT_RETURN_AUDIO_MAX_BUFFER_S
    """Maximum seconds of queued return audio retained per participant."""

    # ── Video recording (NVENC, optional) ─────────────────────────────────────
    # Set video_recording.enabled: true in device_io_hub.yaml to activate.
    # Frames are encoded via NVENC (pynvvideocodec) and written as H.264
    # Annex B chunks to video_recording.out_dir.
    video_recording: Any = field(default=None)

    def __post_init__(self) -> None:
        for name in ("lk_internal_url", "lk_token_url"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-empty URL")
        self.return_audio_max_buffer_s = _validate_return_audio_max_buffer_s(
            self.return_audio_max_buffer_s
        )
        self.incoming_file_max_bytes = _positive_int(
            "incoming_file_max_bytes", self.incoming_file_max_bytes
        )
        self.incoming_file_max_concurrent = _positive_int(
            "incoming_file_max_concurrent", self.incoming_file_max_concurrent
        )
        self.incoming_file_max_concurrent_per_participant = _positive_int(
            "incoming_file_max_concurrent_per_participant",
            self.incoming_file_max_concurrent_per_participant,
        )
        self.incoming_file_idle_timeout_s = _positive_float(
            "incoming_file_idle_timeout_s", self.incoming_file_idle_timeout_s
        )
        self.incoming_file_total_timeout_s = _positive_float(
            "incoming_file_total_timeout_s", self.incoming_file_total_timeout_s
        )
        self.incoming_file_ipc_hwm = _positive_int(
            "incoming_file_ipc_hwm", self.incoming_file_ipc_hwm
        )
        if self.incoming_file_idle_timeout_s > self.incoming_file_total_timeout_s:
            raise ValueError(
                "incoming_file_idle_timeout_s cannot exceed "
                "incoming_file_total_timeout_s"
            )
        if (
            self.incoming_file_max_concurrent_per_participant
            > self.incoming_file_max_concurrent
        ):
            raise ValueError(
                "incoming_file_max_concurrent_per_participant cannot exceed "
                "incoming_file_max_concurrent"
            )
