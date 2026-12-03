# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise speech synthesis and recognition through XR AI's typed clients."""
from __future__ import annotations

import argparse
import asyncio
import io
import re
import wave
from contextlib import AsyncExitStack
from pathlib import Path

from xr_ai_models import load_models_config, make_stt, make_tts


def _normalize(text: str) -> str:
    return " ".join(re.findall(r"[^\W_]+", text.casefold()))


def _require_phrase(transcript: str, expected: str) -> None:
    print(transcript, flush=True)
    phrase = _normalize(expected)
    if not phrase or f" {phrase} " not in f" {_normalize(transcript)} ":
        raise RuntimeError(f"expected phrase absent from transcript: {expected!r}")


async def check(profile: Path, audio: Path | None, expected: str | None, output: Path | None) -> None:
    """Check a real TTS-to-STT round trip and an optional known recording."""
    if (audio is None) != (expected is None):
        raise ValueError("--audio and --expected must be supplied together")
    config = load_models_config(profile)
    async with AsyncExitStack() as stack:
        stt = make_stt(config, "stt")
        stack.push_async_callback(stt.close)
        tts = make_tts(config, "tts")
        stack.push_async_callback(tts.close)
        if not await stt.health() or not await tts.health():
            raise RuntimeError("speech endpoint is not ready")
        if audio is not None and expected is not None:
            _require_phrase(await stt.transcribe(audio.read_bytes(), timeout=300), expected)
        phrase = "The speech service is ready."
        speech = await tts.synthesize(phrase, timeout=300)
        with wave.open(io.BytesIO(speech), "rb") as wav:
            if wav.getsampwidth() != 2 or wav.getnchannels() != 1 or wav.getnframes() == 0:
                raise RuntimeError("TTS did not return nonempty mono PCM16 WAV")
            print(f"TTS: {wav.getframerate()} Hz, {wav.getnframes()} samples", flush=True)
        if output is not None:
            output.write_bytes(speech)
        _require_phrase(await stt.transcribe(speech, timeout=300), phrase)
        print("PASS: speech synthesis and recognition", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, default=Path(__file__).with_name("models.yaml"))
    parser.add_argument("--audio", type=Path, help="Optional known speech recording as WAV; requires --expected.")
    parser.add_argument("--expected", help="Phrase that must occur in the recording's transcript; requires --audio.")
    parser.add_argument("--output", type=Path, help="Save generated speech as WAV for listening.")
    args = parser.parse_args()
    asyncio.run(check(args.models, args.audio, args.expected, args.output))
