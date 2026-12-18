# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Configuration for the LiveKit connector."""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlsplit

_LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}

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


def _validate_url(
    url: object, name: str, schemes: tuple[str, str], *, allow_query: bool = False,
) -> None:
    first, second = schemes
    excluded = "credentials or fragment" if allow_query else "credentials, query, or fragment"
    error = f"{name} must be a {first}:// or {second}:// URL without {excluded}"
    if not isinstance(url, str) or any(char.isspace() for char in url):
        raise ValueError(error)
    try:
        parsed = urlsplit(url)
        port = parsed.port
    except ValueError:
        raise ValueError(error) from None
    if (
        parsed.scheme not in schemes
        or not parsed.hostname
        or port == 0
        or parsed.username is not None
        or ("?" in url and not allow_query)
        or "#" in url
    ):
        raise ValueError(error)
    if parsed.scheme == "http" and parsed.hostname not in _LOOPBACK_HOSTS:
        raise ValueError(f"{name} must use HTTPS for a non-loopback issuer")


def _validate_web_client_url(value: object, name: str, schemes: tuple[str, str], *, allow_query: bool = False) -> None:
    url = value
    if isinstance(url, str) and ("{" in url or "}" in url):
        scheme, separator, rest = url.partition("://")
        if not separator or not re.match(r"^\{host\}(?=[:/?]|$)", rest):
            raise ValueError(f"{name} permits {{host}} only as the hostname")
        if scheme not in ("https", "wss"):
            raise ValueError(f"{name} must use HTTPS or WSS with {{host}}")
        url = f"{scheme}://host.invalid{rest[len('{host}'):]}"
        if "{" in url or "}" in url:
            raise ValueError(f"{name} permits {{host}} only as the hostname")
    _validate_url(url, name, schemes, allow_query=allow_query)


@dataclass
class LiveKitConnectorConfig:
    room_name: str = "xr-room"

    lk_internal_url: str = "ws://127.0.0.1:7880"
    lk_token_url: str = "http://127.0.0.1:7884/token"

    # ── Identity used when the connector joins the room ────────────────────────
    identity: str = "xr-hub-connector"

    # ── Token server (browser-facing HTTPS proxy) ─────────────────────────────
    token_server_host: str | None = None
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
    web_server_host:   str | None = None
    web_server_port:   int  = 8080
    # Absolute path to the web client directory. Set via device_io_hub.yaml.
    web_client_dir:    str  = ""
    web_client_livekit_url: str | None = None
    web_client_token_url: str | None = None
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
    def _proxy_urls(self) -> tuple[str, str]:
        upstream = urlsplit(self.lk_internal_url.rstrip("/"))
        http_scheme = "https" if upstream.scheme == "wss" else "http"
        return upstream._replace(scheme=http_scheme).geturl(), upstream.geturl()

    def __post_init__(self) -> None:
        _validate_url(self.lk_internal_url, "lk_internal_url", ("ws", "wss"))
        _validate_url(self.lk_token_url, "lk_token_url", ("http", "https"))
        if self.web_client_livekit_url is not None:
            _validate_web_client_url(self.web_client_livekit_url, "web_client_livekit_url", ("ws", "wss"))
        if self.web_client_token_url is not None:
            _validate_web_client_url(
                self.web_client_token_url, "web_client_token_url", ("http", "https"), allow_query=True,
            )
        if self.token_server_url is None:
            self.token_server_url = f"ws://localhost:{self.token_server_port}"
        for name in ("web_server_host", "token_server_host"):
            if getattr(self, name) is None:
                setattr(self, name, "0.0.0.0")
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
