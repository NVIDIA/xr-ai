# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Fetch LiveKit room tokens from the configured issuer."""

from __future__ import annotations

import asyncio
import base64
import json
import re
import ssl

import httpx
from _xr_ai_dev_tls import read_cached_development_root_ca
from loguru import logger

from device_io_hub._errors import StartupError

from .config import LiveKitConnectorConfig

_MAX_TOKEN_RESPONSE_BYTES = 64 * 1024
_PLAIN_TOKEN = re.compile(rb"[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+")


def _token_room(token: str) -> object:
    # Read the room to catch issuer misconfiguration. LiveKit verifies the signature at join.
    try:
        _, segment, _ = token.split(".")
        padded = segment + "=" * (-len(segment) % 4)
        claims = json.loads(base64.b64decode(padded, altchars=b"-_", validate=True))
    except (ValueError, RecursionError):
        return None
    video = claims.get("video") if isinstance(claims, dict) else None
    return video.get("room") if isinstance(video, dict) else None


async def request_room_token(cfg: LiveKitConnectorConfig, identity: str) -> str:
    """Request a room token for DeviceIOHub."""
    issuer = httpx.URL(cfg.lk_token_url)
    if issuer.scheme not in {"https", "http"} or not issuer.host or issuer.userinfo:
        raise StartupError("lk_token_url must be an HTTP(S) URL without embedded credentials")
    try:
        tls = {}
        if issuer.scheme == "https":
            context = ssl.create_default_context()
            if issuer.host in {"127.0.0.1", "localhost", "::1"}:
                try:
                    root = await asyncio.to_thread(read_cached_development_root_ca)
                    if root is not None:
                        context.load_verify_locations(cadata=root.decode("ascii"))
                except (OSError, ValueError) as exc:
                    # A custom loopback issuer can still use the normal system trust store.
                    logger.warning("Ignoring unusable XR AI development root CA: {}", exc)
            tls["verify"] = context
        async with httpx.AsyncClient(timeout=5.0, trust_env=False, follow_redirects=False, **tls) as client:
            async with client.stream("GET", issuer, params={"identity": identity}) as response:
                response.raise_for_status()
                body = bytearray()
                async for chunk in response.aiter_bytes(chunk_size=_MAX_TOKEN_RESPONSE_BYTES):
                    if len(body) + len(chunk) > _MAX_TOKEN_RESPONSE_BYTES:
                        raise StartupError(f"LiveKit token issuer at {issuer} returned an oversized response.")
                    body.extend(chunk)
    except httpx.HTTPStatusError as exc:
        raise StartupError(f"LiveKit token issuer at {issuer} returned HTTP {exc.response.status_code}.") from None
    except (httpx.RequestError, OSError) as exc:
        raise StartupError(
            f"Could not reach LiveKit token issuer at {issuer} (lk_token_url): {type(exc).__name__}."
        ) from None

    try:
        payload = json.loads(body)
    except (ValueError, RecursionError):
        plain_token = body.strip()
        token = plain_token.decode("ascii") if _PLAIN_TOKEN.fullmatch(plain_token) else None
    else:
        token = payload.get("token") if isinstance(payload, dict) else None
    if not isinstance(token, str) or not token.strip():
        raise StartupError(f"LiveKit token issuer at {issuer} returned no room token.")
    token = token.strip()
    room = _token_room(token)
    if room is None:
        raise StartupError(f"LiveKit token issuer at {issuer} returned a token without a room claim.")
    if room != cfg.room_name:
        raise StartupError(f"LiveKit token issuer at {issuer} returned a token for a different room.")
    return token
