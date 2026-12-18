# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Token generation helpers — used by both the room client and external callers."""
from __future__ import annotations

from xr_ai_livekit_http import make_room_token

from .config import LiveKitConnectorConfig


def make_client_token(
    cfg: LiveKitConnectorConfig,
    identity: str = "client",
    ttl: int | None = 3600 * 24,   # 24 h — long enough for dev; None → SDK default
) -> str:
    """
    Generate a signed LiveKit JWT for a browser or mobile client.

    Pass this token and the client-facing signaling URL to the LiveKit SDK.

        token = make_client_token(cfg, identity="alice")

    Pass ``ttl=None`` to skip the explicit lifetime and use the LiveKit SDK's
    default token TTL — used by short-lived per-session web tokens.
    """
    return make_room_token(cfg.api_key, cfg.api_secret, cfg.room_name, identity, ttl=ttl)
