# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Token generation helpers — used by both the room client and external callers."""
from __future__ import annotations

from datetime import timedelta

from livekit.api import AccessToken, VideoGrants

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
    builder = (
        AccessToken(cfg.api_key, cfg.api_secret)
        .with_identity(identity)
        .with_name(identity)
        .with_grants(VideoGrants(room_join=True, room=cfg.room_name))
    )
    if ttl is not None:
        builder = builder.with_ttl(timedelta(seconds=ttl))
    return builder.to_jwt()
