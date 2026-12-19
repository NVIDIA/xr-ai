# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""WebSocket forwarding for XR AI services."""

from ._relay import forward_headers, relay_websocket

__all__ = ["forward_headers", "relay_websocket"]
