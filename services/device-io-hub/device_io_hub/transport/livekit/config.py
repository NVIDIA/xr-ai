# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Configuration for the LiveKit connector."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlsplit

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


def _validate_external_url(url: object) -> None:
    error = (
        "lk_internal_url must be a ws:// or wss:// server URL without "
        "credentials, query, or fragment when lk_manage_server is false"
    )
    if not isinstance(url, str) or any(char.isspace() for char in url):
        raise ValueError(error)
    try:
        parsed = urlsplit(url)
        port = parsed.port
    except ValueError:
        raise ValueError(error) from None
    if (
        parsed.scheme not in {"ws", "wss"}
        or not parsed.hostname
        or port == 0
        or parsed.username is not None
        or "?" in url
        or "#" in url
    ):
        raise ValueError(error)


@dataclass
class LiveKitConnectorConfig:
    # ── LiveKit server credentials ────────────────────────────────────────────
    api_key:    str
    api_secret: str
    room_name:  str = "xr-room"

    lk_manage_server: bool = field(default=True, kw_only=True)
    """Set false to use an existing server with an explicit lk_internal_url and matching credentials."""

    # ── LiveKit server ports (used by docker and room client) ─────────────────
    lk_port_ws:  int = 7880   # signaling WebSocket
    lk_port_tcp: int = 7881   # WebRTC TCP
    lk_port_udp: int = 7882   # WebRTC UDP

    # Discover and advertise the host's public IP for clients outside a NAT.
    lk_use_external_ip: bool = False
    # Some cloud NATs do not support the self-ping LiveKit uses to validate the
    # discovered IP. This setting has an effect only with external IP enabled.
    lk_skip_external_ip_validation: bool = False

    # ── LiveKit signaling URL for the hub ────────────────────────────────────
    # Required when lk_manage_server is false. Otherwise an omitted URL follows lk_port_ws.
    lk_internal_url: str | None = None

    # ── Identity used when the connector joins the room ────────────────────────
    identity: str = "xr-hub-connector"

    # ── Token server (browser-facing HTTPS proxy) ─────────────────────────────
    token_server_host: str = "0.0.0.0"
    token_server_port: int = 8000
    # URL returned in token responses so the browser knows where to connect.
    # Omit to derive from token_server_port; an explicit URL is preserved.
    token_server_url: str | None = None
    # Leave empty for plain HTTP (camera blocked on remote without HTTPS).
    cert_file: str = ""
    key_file:  str = ""
    # Browser static files; relative paths resolve against the hub YAML.
    # Empty = no static serving.
    browser_dir: str = ""

    # ── Token server (opt-in, only needed for HTTPS browser clients) ──────────
    # On a local/HTTP network clients connect directly to ws://<host>:lk_port_ws
    # using a pre-generated token — no proxy needed.
    enable_token_server: bool = False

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

    # ── Web server (serves a static web client + /token endpoint) ────────────
    enable_web_server: bool = False
    web_server_host:   str  = "0.0.0.0"
    web_server_port:   int  = 8080
    # Absolute path to the web client directory. Set via device_io_hub.yaml.
    web_client_dir:    str  = ""
    # HTTPS is on by default — required for camera access from any device that
    # isn't localhost, and required so the same-origin /rtc proxy can carry
    # LiveKit signaling as wss:// without browser mixed-content blocks.
    # A development root CA and signed server leaf are auto-generated in
    # ~/.local/share/xr-ai/ on first run. Supply cert_file/key_file to use your
    # own; /cert is disabled when DeviceIOHub does not own the root CA.
    # Set to False for the two cases where the hub should *not* terminate TLS
    # itself: (a) a TLS-terminating reverse proxy (nginx, Caddy, Cloudflare
    # Tunnel) sits in front and speaks plain http:// + ws:// to the hub on the
    # loopback; (b) localhost-only dev where browsers grant camera/mic on
    # http://localhost and the cert dance adds friction with no benefit.
    web_server_tls:    bool = True
    # Extra hostnames/IPs added to the auto-generated cert's SAN: addresses
    # clients dial that are on no local interface (a NAT'd cloud VM's public
    # IP, a forwarding proxy's address, or a DNS name).
    web_server_extra_sans: list[str] = field(default_factory=list)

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

    @property
    def _managed_ws_url(self) -> str:
        return f"ws://127.0.0.1:{self.lk_port_ws}"

    @property
    def _proxy_urls(self) -> tuple[str, str]:
        ws_url = self._managed_ws_url if self.lk_manage_server else self.lk_internal_url
        assert ws_url is not None
        upstream = urlsplit(ws_url.rstrip("/"))
        http_scheme = "https" if upstream.scheme == "wss" else "http"
        return upstream._replace(scheme=http_scheme).geturl(), upstream.geturl()

    def __post_init__(self) -> None:
        if not isinstance(self.lk_manage_server, bool):
            raise ValueError("lk_manage_server must be a boolean")
        if not self.lk_manage_server:
            _validate_external_url(self.lk_internal_url)
            if self.lk_use_external_ip or self.lk_skip_external_ip_validation:
                raise ValueError(
                    "lk_use_external_ip and lk_skip_external_ip_validation configure the "
                    "hub-managed LiveKit server. Set both to false when lk_manage_server is false."
                )
        if self.lk_internal_url is None:
            self.lk_internal_url = self._managed_ws_url
        if self.token_server_url is None:
            self.token_server_url = f"ws://localhost:{self.token_server_port}"
        if (
            not isinstance(self.api_key, str)
            or not self.api_key.strip()
            or not isinstance(self.api_secret, str)
            or not self.api_secret.strip()
        ):
            raise ValueError(
                "LiveKit credentials are required; set non-empty api_key and "
                "api_secret values in device_io_hub.yaml, or set "
                "LIVEKIT_API_KEY and LIVEKIT_API_SECRET"
            )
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
