# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Transcribe a known speech recording through the XR AI STT client."""
from __future__ import annotations

import argparse
import asyncio
import re
from pathlib import Path

from xr_ai_models import load_models_config, make_stt


def _normalize(text: str) -> str:
    return " ".join(re.findall(r"[^\W_]+", text.casefold()))


async def check(profile: Path, audio: Path, expected: str) -> None:
    """Require readiness and an expected phrase in a real transcription."""
    client = make_stt(load_models_config(profile), "stt")
    try:
        if not await client.health():
            raise RuntimeError("STT endpoint is not ready")
        transcript = await client.transcribe(audio.read_bytes(), timeout=120)
        print(transcript, flush=True)
        phrase = _normalize(expected)
        if not phrase or f" {phrase} " not in f" {_normalize(transcript)} ":
            raise RuntimeError(f"expected phrase absent from transcript: {expected!r}")
    finally:
        await client.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, default=Path(__file__).with_name("models.yaml"))
    parser.add_argument("--audio", type=Path, required=True, help="Known speech recording as WAV.")
    parser.add_argument("--expected", required=True, help="Phrase that must occur in the transcript.")
    args = parser.parse_args()
    asyncio.run(check(args.models, args.audio, args.expected))
