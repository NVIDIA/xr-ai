# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Native Magpie admission through the actual HTTP client and a gated transport."""
from __future__ import annotations

import asyncio
import json

import httpx
import pytest
from xr_ai_models import load_models_config_from_dict, make_tts
from xr_ai_models._nemo_speech_cpp import _NeMoSpeechTTS
from xr_ai_models._openai_compat import OpenAICompatTTS


class _Synthesizer:
    def __init__(self):
        self.started = asyncio.Queue()
        self.calls = []
        self.release = {}
        self.cancelled = asyncio.Event()
        self.failure = set()

    async def __call__(self, request):
        if request.method == "GET":
            return httpx.Response(200, json={"ready": True})
        text = json.loads(request.content)["input"]
        self.calls.append(text)
        gate = self.release.setdefault(text, asyncio.Event())
        self.started.put_nowait(text)
        try:
            await gate.wait()
        except asyncio.CancelledError:
            self.cancelled.set()
            raise
        if text in self.failure:
            return httpx.Response(500, text="synthesis failed")
        return httpx.Response(200, content=text.encode())


@pytest.mark.asyncio
async def test_serializes_sentences_and_health_bypasses_synthesis_admission():
    native = _Synthesizer()
    async with httpx.AsyncClient(transport=httpx.MockTransport(native)) as http:
        tts = _NeMoSpeechTTS("http://speech", client=http)
        first = asyncio.create_task(tts.synthesize("first"))
        assert await asyncio.wait_for(native.started.get(), 1) == "first"
        second = asyncio.create_task(tts.synthesize("second"))
        assert await tts.health()
        await asyncio.sleep(0)
        assert native.calls == ["first"]
        native.release["first"].set()
        assert await first == b"first"
        assert await asyncio.wait_for(native.started.get(), 1) == "second"
        native.release["second"].set()
        assert await second == b"second"
        await tts.close()


@pytest.mark.asyncio
async def test_cancelled_playback_retains_remote_request_and_slot_until_completion():
    native = _Synthesizer()
    async with httpx.AsyncClient(transport=httpx.MockTransport(native)) as http:
        tts = _NeMoSpeechTTS("http://speech", client=http)
        first = asyncio.create_task(tts.synthesize("interrupted"))
        assert await asyncio.wait_for(native.started.get(), 1) == "interrupted"
        first.cancel()
        with pytest.raises(asyncio.CancelledError):
            await first
        second = asyncio.create_task(tts.synthesize("replacement"))
        await asyncio.sleep(0)
        assert not native.cancelled.is_set()
        assert native.calls == ["interrupted"]
        assert await tts.health()
        native.release["interrupted"].set()
        assert await asyncio.wait_for(native.started.get(), 1) == "replacement"
        native.release["replacement"].set()
        assert await second == b"replacement"
        await tts.close()


@pytest.mark.asyncio
async def test_cancelled_queued_sentence_never_dispatches():
    native = _Synthesizer()
    async with httpx.AsyncClient(transport=httpx.MockTransport(native)) as http:
        tts = _NeMoSpeechTTS("http://speech", client=http)
        first = asyncio.create_task(tts.synthesize("first"))
        assert await asyncio.wait_for(native.started.get(), 1) == "first"
        abandoned = asyncio.create_task(tts.synthesize("abandoned"))
        third = asyncio.create_task(tts.synthesize("third"))
        await asyncio.sleep(0)
        abandoned.cancel()
        with pytest.raises(asyncio.CancelledError):
            await abandoned
        native.release["first"].set()
        assert await first == b"first"
        assert await asyncio.wait_for(native.started.get(), 1) == "third"
        native.release["third"].set()
        assert await third == b"third"
        assert native.calls == ["first", "third"]
        await tts.close()


@pytest.mark.asyncio
async def test_detached_failure_is_observed_and_releases_next_sentence():
    native = _Synthesizer()
    native.failure.add("fails")
    async with httpx.AsyncClient(transport=httpx.MockTransport(native)) as http:
        tts = _NeMoSpeechTTS("http://speech", client=http)
        first = asyncio.create_task(tts.synthesize("fails"))
        assert await asyncio.wait_for(native.started.get(), 1) == "fails"
        request = next(iter(tts._requests))
        first.cancel()
        with pytest.raises(asyncio.CancelledError):
            await first
        next_sentence = asyncio.create_task(tts.synthesize("next"))
        native.release["fails"].set()
        assert await asyncio.wait_for(native.started.get(), 1) == "next"
        assert isinstance(request.exception(), httpx.HTTPStatusError)
        native.release["next"].set()
        assert await next_sentence == b"next"
        await tts.close()


@pytest.mark.asyncio
async def test_close_joins_active_request_and_rejects_queued_and_new_calls():
    native = _Synthesizer()
    async with httpx.AsyncClient(transport=httpx.MockTransport(native)) as http:
        tts = _NeMoSpeechTTS("http://speech", client=http)
        active = asyncio.create_task(tts.synthesize("active"))
        assert await asyncio.wait_for(native.started.get(), 1) == "active"
        owned_request = next(iter(tts._requests))
        queued = asyncio.create_task(tts.synthesize("queued"))
        await asyncio.sleep(0)
        await tts.close()
        assert owned_request.done()
        assert native.cancelled.is_set()
        with pytest.raises(asyncio.CancelledError):
            await active
        with pytest.raises(RuntimeError, match="closed"):
            await queued
        with pytest.raises(RuntimeError, match="closed"):
            await tts.synthesize("new")
        assert native.calls == ["active"]
        assert not http.is_closed  # The injected client remains caller-owned.
        await tts.close()


@pytest.mark.asyncio
async def test_close_cannot_be_cancelled_before_owned_request_cleanup_finishes():
    cancelling = asyncio.Event()
    release_cleanup = asyncio.Event()
    started = asyncio.Event()

    async def handler(_request):
        started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            cancelling.set()
            await release_cleanup.wait()
            raise

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        tts = _NeMoSpeechTTS("http://speech", client=http)
        active = asyncio.create_task(tts.synthesize("active"))
        await asyncio.wait_for(started.wait(), 1)
        close = asyncio.create_task(tts.close())
        await asyncio.wait_for(cancelling.wait(), 1)
        close.cancel()
        await asyncio.sleep(0)
        assert not close.done()
        release_cleanup.set()
        with pytest.raises(asyncio.CancelledError):
            await close
        with pytest.raises(asyncio.CancelledError):
            await active
        assert not tts._requests
        await tts.close()


@pytest.mark.asyncio
async def test_owned_http_client_is_closed():
    tts = _NeMoSpeechTTS("http://speech")
    await tts.close()
    assert tts._client.is_closed


@pytest.mark.asyncio
async def test_new_kind_selects_native_tts_without_changing_generic_adapter():
    config = load_models_config_from_dict({
        "tts": {"category": "tts", "adapter": {"kind": "nemo_speech_cpp"},
                "endpoint": {"base_url": "http://speech", "health_path": "/ready"}},
        "generic": {"category": "tts", "adapter": {"kind": "openai_compat"},
                    "endpoint": {"base_url": "http://speech"}},
    })
    native, generic = make_tts(config, "tts"), make_tts(config, "generic")
    assert type(native) is _NeMoSpeechTTS
    assert type(generic) is OpenAICompatTTS
    assert native.health_url == "http://speech/ready"
    await native.close()
    await generic.close()


@pytest.mark.parametrize("category", ["stt", "llm", "vlm", "embedding", "decision", "ocr"])
def test_native_kind_rejects_roles_other_than_tts(category):
    with pytest.raises(ValueError, match="tts only"):
        load_models_config_from_dict({"wrong": {
            "category": category, "adapter": {"kind": "nemo_speech_cpp"},
            "endpoint": {"base_url": "http://speech"},
        }})
