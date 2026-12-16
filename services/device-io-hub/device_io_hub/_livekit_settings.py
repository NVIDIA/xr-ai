# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Settings shared by the LiveKit service and the hub connection."""
from __future__ import annotations

import os
from pathlib import Path

import yaml

_CREDENTIAL_ENV = "LIVEKIT_API_KEY", "LIVEKIT_API_SECRET"


def read_yaml_mapping(path: Path) -> dict:
    try:
        with path.open(encoding="utf-8") as file:
            data = yaml.safe_load(file)
    except UnicodeDecodeError as exc:
        raise ValueError(f"{path}: configuration must be UTF-8 encoded") from exc
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ValueError(f"{path}: top-level configuration must be a YAML mapping")
    return data


def livekit_credentials(data: dict) -> tuple[str, str]:
    if any(key in os.environ for key in _CREDENTIAL_ENV):
        key, secret = (os.environ.get(name, "").strip() for name in _CREDENTIAL_ENV)
    else:
        key, secret = data.get("api_key", ""), data.get("api_secret", "")
        if isinstance(key, str) and isinstance(secret, str):
            key, secret = key.strip(), secret.strip()
    if not isinstance(key, str) or not key or not isinstance(secret, str) or not secret:
        raise ValueError("LiveKit credentials are required; set LIVEKIT_API_KEY and LIVEKIT_API_SECRET "
                         "or non-empty api_key and api_secret in the YAML")
    return key, secret
