# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Create room-scoped LiveKit join tokens."""

from datetime import timedelta

from livekit.api import AccessToken, VideoGrants


def make_room_token(
    api_key: str,
    api_secret: str,
    room_name: str,
    identity: str,
    *,
    ttl: int | None = None,
) -> str:
    """Sign a participant token, using the SDK lifetime when ttl is omitted."""
    builder = (
        AccessToken(api_key, api_secret)
        .with_identity(identity)
        .with_name(identity)
        .with_grants(VideoGrants(room_join=True, room=room_name))
    )
    if ttl is not None:
        builder = builder.with_ttl(timedelta(seconds=ttl))
    return builder.to_jwt()
