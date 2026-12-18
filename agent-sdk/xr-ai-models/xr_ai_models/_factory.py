# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""``make_*`` constructors that dispatch a :class:`Spec` to a concrete client."""
from __future__ import annotations

from typing import Any

from ._config import (
    KIND_OPENAI_COMPAT,
    KIND_RIVA_GRPC,
    KIND_SPEAKER_STREAM,
    KIND_SYSTEMONE,
    AdapterSpec,
    EndpointSpec,
    ModelsConfig,
)
from ._llm_decision import _LLMDecision, _SchemaChat
from ._ocr import NemotronOCR
from ._openai_compat import (
    OpenAICompatEmbedding,
    OpenAICompatLLM,
    OpenAICompatSTT,
    OpenAICompatTTS,
    OpenAICompatVLM,
    _EmbeddingWithExtras,
    _PocketTTS,
)
from ._protocols import (
    Capabilities,
    DecisionService,
    EmbeddingService,
    LLMService,
    OCRService,
    STTService,
    TTSService,
    VLMService,
)
from ._systemone import _SystemOneDecision


def make_ocr(config: ModelsConfig, name: str) -> OCRService:
    """Construct OCR for *name*; reject a missing role, wrong role, or unsupported kind."""
    spec = config.ocr(name)
    if spec.kind != "nemotron_ocr":
        raise ValueError(f"unsupported OCR kind: {spec.kind!r}")
    return NemotronOCR(spec)


def make_decision(config: ModelsConfig, name: str) -> DecisionService:
    """Construct the typed decision service for the named configuration entry.

    ``kind: systemone`` builds the Clef SystemOne client; an ``openai_compat``
    LLM adapter builds a service that asks that LLM for one label per question
    (confidence 1.0 for the chosen label, probabilities 1.0 and 0.0).

    Raises :class:`KeyError` when *name* is absent, :class:`TypeError` when it
    names a different model role, and :class:`ValueError` for an unsupported
    adapter kind.
    """

    spec = config.decision(name)
    if spec.kind == KIND_OPENAI_COMPAT:
        return _LLMDecision(
            _SchemaChat(**_chat_options(spec.adapter, spec.endpoint)),
            model_name=spec.model_name,
            timeout=spec.timeout,
            template=spec.adapter.templates["decision"],
        )
    if spec.kind == KIND_SYSTEMONE:
        return _SystemOneDecision(
            base_url=spec.base_url,
            model_name=spec.model_name,
            api_key_env=spec.api_key_env,
            timeout=spec.timeout,
            health_check=spec.health_check,
            health_path=spec.health_path,
        )
    raise ValueError(f"unsupported decision kind: {spec.kind!r}")


def make_embedding(config: ModelsConfig, name: str) -> EmbeddingService:
    """Construct the embedding service for the named configuration entry.

    ``adapter.default_extras`` supplies embedding payload fields. When its
    ``input_type`` is ``query`` or ``passage``, that value labels unprefixed
    inputs; ``query: `` and ``passage: `` labels select their batch type and
    are stripped before inference. Mixed batches retain input order. Without
    ``input_type``, text is sent unchanged. ``model`` and ``input`` cannot be
    overridden by extras.

    Raises :class:`KeyError` when *name* is absent, :class:`TypeError` when it
    names a different model role, and :class:`ValueError` for an unsupported
    adapter kind.
    """

    spec = config.embedding(name)
    if spec.kind == KIND_OPENAI_COMPAT:
        client_type = _EmbeddingWithExtras if spec.default_extras else OpenAICompatEmbedding
        extras = {"default_extras": spec.default_extras} if spec.default_extras else {}
        return client_type(
            **extras,
            base_url=spec.base_url,
            model_name=spec.model_name,
            api_key_env=spec.api_key_env,
            timeout=spec.timeout,
            health_check=spec.health_check,
            health_path=spec.health_path,
        )
    raise ValueError(f"unsupported embedding kind: {spec.kind!r}")


def make_llm(config: ModelsConfig, name: str) -> LLMService:
    """Construct the text chat service for the named configuration entry.

    Raises :class:`KeyError` when *name* is absent, :class:`TypeError` when it
    names a different model role, and :class:`ValueError` for an unsupported
    adapter kind.
    """

    spec = config.llm(name)
    if spec.adapter.kind == KIND_OPENAI_COMPAT:
        return OpenAICompatLLM(**_chat_options(spec.adapter, spec.endpoint))
    raise ValueError(f"unsupported LLM kind: {spec.adapter.kind!r}")


def _chat_options(adapter: AdapterSpec, endpoint: EndpointSpec) -> dict[str, Any]:
    """The :class:`OpenAICompatLLM` arguments of an ``openai_compat`` chat entry."""

    return {
        "base_url": endpoint.base_url,
        "model_name": adapter.model_name,
        "capabilities": Capabilities(**adapter.capabilities),
        "reasoning_field": adapter.reasoning_field,
        "default_extras": adapter.default_extras,
        "thinking": adapter.thinking,
        "api_key_env": endpoint.api_key_env,
        "timeout": endpoint.timeout,
        "health_check": endpoint.health_check,
        "health_path": endpoint.health_path,
    }


def make_vlm(config: ModelsConfig, name: str) -> VLMService:
    """Construct the visual chat service for the named configuration entry.

    Raises :class:`KeyError` when *name* is absent, :class:`TypeError` when it
    names a different model role, and :class:`ValueError` for an unsupported
    adapter kind.
    """

    spec = config.vlm(name)
    adapter = spec.adapter
    endpoint = spec.endpoint
    if adapter.kind == KIND_OPENAI_COMPAT:
        return OpenAICompatVLM(
            base_url=endpoint.base_url,
            model_name=adapter.model_name,
            capabilities=Capabilities(**adapter.capabilities),
            default_extras=adapter.default_extras,
            thinking=adapter.thinking,
            api_key_env=endpoint.api_key_env,
            timeout=endpoint.timeout,
            health_check=endpoint.health_check,
            health_path=endpoint.health_path,
        )
    raise ValueError(f"unsupported VLM kind: {adapter.kind!r}")


def make_stt(config: ModelsConfig, name: str) -> STTService:
    """Construct the speech-to-text service for the named configuration entry.

    Raises :class:`KeyError` when *name* is absent, :class:`TypeError` when it
    names a different model role, and :class:`ValueError` for an unsupported
    adapter kind.
    """

    spec = config.stt(name)
    adapter = spec.adapter
    endpoint = spec.endpoint
    if adapter.kind == KIND_OPENAI_COMPAT:
        return OpenAICompatSTT(
            base_url=endpoint.base_url,
            api_key_env=endpoint.api_key_env,
            timeout=endpoint.timeout,
            health_check=endpoint.health_check,
            health_path=endpoint.health_path,
        )
    if adapter.kind == KIND_RIVA_GRPC:
        # Deferred: RivaSTT needs the optional nvidia-riva-client (riva extra).
        from ._riva_grpc import RivaSTT
        return RivaSTT(
            base_url=endpoint.base_url,
            api_key_env=endpoint.api_key_env,
            function_id=adapter.function_id,
            use_ssl=adapter.use_ssl,
            language=adapter.language,
            timeout=endpoint.timeout,
            health_check=endpoint.health_check,
        )
    if adapter.kind == KIND_SPEAKER_STREAM:
        raise ValueError(
            f"{name!r} is a speaker_stream entry, not batch STT; "
            "VoiceAgent.from_models streams it when the entry is named 'speaker_stt'"
        )
    raise ValueError(f"unsupported STT kind: {adapter.kind!r}")


def make_tts(config: ModelsConfig, name: str) -> TTSService:
    """Construct the text-to-speech service for the named configuration entry.

    Raises :class:`KeyError` when *name* is absent, :class:`TypeError` when it
    names a different model role, and :class:`ValueError` for an unsupported
    adapter kind.
    """

    spec = config.tts(name)
    adapter = spec.adapter
    endpoint = spec.endpoint
    if adapter.kind == KIND_OPENAI_COMPAT:
        client_type = (
            _PocketTTS
            if adapter.capabilities.get("streaming") is True
            else OpenAICompatTTS
        )
        return client_type(
            base_url=endpoint.base_url,
            api_key_env=endpoint.api_key_env,
            timeout=endpoint.timeout,
            health_check=endpoint.health_check,
            health_path=endpoint.health_path,
        )
    if adapter.kind == KIND_RIVA_GRPC:
        from ._riva_grpc import _StreamingRivaTTS
        return _StreamingRivaTTS(
            base_url=endpoint.base_url,
            api_key_env=endpoint.api_key_env,
            function_id=adapter.function_id,
            use_ssl=adapter.use_ssl,
            voice=adapter.voice,
            language=adapter.language,
            sample_rate=adapter.sample_rate,
            timeout=endpoint.timeout,
            health_check=endpoint.health_check,
        )
    raise ValueError(f"unsupported TTS kind: {adapter.kind!r}")
