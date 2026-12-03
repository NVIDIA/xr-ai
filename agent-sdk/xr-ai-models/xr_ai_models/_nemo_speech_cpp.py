# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Request admission for the native runtime's serialized Magpie synthesizer."""
from __future__ import annotations

import asyncio

from ._openai_compat import OpenAICompatTTS


class _NeMoSpeechTTS(OpenAICompatTTS):
    """Keep one native synthesis admitted, including after playback cancellation.

    NeMo-Speech.cpp buffers each sentence before returning its HTTP response.
    Cancelling that HTTP request does not stop native synthesis. Retaining the
    request and admission slot prevents queued sentences from occupying every
    native HTTP worker while recognition and interruption still need the server.
    """

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._admission = asyncio.Lock()
        self._requests: set[asyncio.Task[bytes]] = set()
        self._closed = False
        self._closing: asyncio.Task[None] | None = None

    async def synthesize(
        self,
        text: str,
        *,
        response_format: str = "wav",
        timeout: float | None = None,
    ) -> bytes:
        if self._closed:
            raise RuntimeError("NeMo-Speech.cpp TTS client is closed")
        await self._admission.acquire()
        if self._closed:
            self._admission.release()
            raise RuntimeError("NeMo-Speech.cpp TTS client is closed")
        request = asyncio.create_task(super().synthesize(text, response_format=response_format, timeout=timeout))
        self._requests.add(request)
        request.add_done_callback(self._completed)
        return await asyncio.shield(request)

    def _completed(self, request: asyncio.Task[bytes]) -> None:
        self._requests.discard(request)
        if not request.cancelled():
            request.exception()
        self._admission.release()

    async def _close_requests(self) -> None:
        requests = tuple(self._requests)
        for request in requests:
            request.cancel()
        await asyncio.gather(*requests, return_exceptions=True)
        await super().close()

    async def close(self) -> None:
        if self._closing is None:
            self._closed = True
            self._closing = asyncio.create_task(self._close_requests())
        interrupted = False
        while not self._closing.done():
            try:
                await asyncio.shield(self._closing)
            except asyncio.CancelledError:
                interrupted = True
        self._closing.result()
        if interrupted:
            raise asyncio.CancelledError
