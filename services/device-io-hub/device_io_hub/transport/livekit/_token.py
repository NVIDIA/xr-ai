# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Fetch LiveKit room tokens from the configured issuer."""

from __future__ import annotations

import json
import ssl
from urllib.parse import urlsplit

import httpx

from device_io_hub._errors import StartupError

from .config import LiveKitConnectorConfig

_MAX_TOKEN_RESPONSE_BYTES = 64 * 1024


async def request_room_token(cfg: LiveKitConnectorConfig) -> str:
    """Request a room token for DeviceIOHub."""
    url = cfg.lk_token_url
    try:
        tls = {"verify": ssl.create_default_context()} if urlsplit(url).scheme == "https" else {}
        async with httpx.AsyncClient(timeout=5.0, trust_env=False, follow_redirects=False, **tls) as client:
            async with client.stream(
                "POST", url,
                headers={"X-XR-AI-Hub-Request": "1"},
                json={"participant_identity": cfg.identity, "room_name": cfg.room_name},
            ) as response:
                response.raise_for_status()
                body = bytearray()
                async for chunk in response.aiter_bytes(chunk_size=_MAX_TOKEN_RESPONSE_BYTES):
                    if len(body) + len(chunk) > _MAX_TOKEN_RESPONSE_BYTES:
                        raise StartupError(f"LiveKit token issuer at {url} returned an oversized response.")
                    body.extend(chunk)
    except httpx.HTTPStatusError as exc:
        status = exc.response.status_code
        hint = ""
        if status == 403:
            hint = (
                " Check that the hub room and identity match the issuer configuration."
                " See the issuer logs for the reason it rejected the request."
            )
        raise StartupError(f"LiveKit token issuer at {url} returned HTTP {status}.{hint}") from None
    except (httpx.RequestError, OSError) as exc:
        raise StartupError(
            f"Could not reach LiveKit token issuer at {url} (lk_token_url): {type(exc).__name__}."
        ) from None

    try:
        payload = json.loads(body)
    except (ValueError, RecursionError):
        payload = None
    if not isinstance(payload, dict):
        raise StartupError(f"LiveKit token issuer at {url} returned no room token.")
    token = payload.get("participant_token")
    room = payload.get("room_name")
    if not isinstance(token, str) or not token.strip():
        raise StartupError(f"LiveKit token issuer at {url} returned no room token.")
    if room is not None and room != cfg.room_name:
        raise StartupError(f"LiveKit token issuer at {url} returned a token for a different room.")
    return token.strip()
