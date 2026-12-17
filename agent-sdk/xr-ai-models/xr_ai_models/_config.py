# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Typed model roles, endpoints, deployment metadata, and profile loading."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, TypeVar
from urllib.parse import urlsplit

import yaml

from . import presets as _presets
from ._templates import DECISION as DECISION_TEMPLATE
from ._templates import parse_templates
from ._thinking import ThinkingSpec, check_legacy_conflict, lift_legacy_default
from ._utils import merge_dicts


Category = Literal["llm", "vlm", "stt", "tts", "embedding", "decision", "ocr"]
"""A model role supported by :class:`ModelsConfig`."""

ModelKind = Literal["openai_compat", "riva_grpc", "systemone", "nemotron_ocr", "speaker_stream"]
"""A supported model-service adapter implementation."""

Readiness = Literal["health", "none"]
Ownership = Literal["managed", "reused", "external"]

KIND_OPENAI_COMPAT: ModelKind = "openai_compat"
"""The adapter kind for OpenAI-compatible HTTP endpoints."""
KIND_RIVA_GRPC: ModelKind = "riva_grpc"
"""The adapter kind for Riva gRPC speech clients (the ``riva`` extra)."""
KIND_SYSTEMONE: ModelKind = "systemone"
"""The adapter kind for typed Clef SystemOne decision endpoints."""
KIND_SPEAKER_STREAM: ModelKind = "speaker_stream"
"""The adapter kind for the speaker-conditioned streaming ASR service.

``VoiceAgent.from_models`` reads it from the ``speaker_stt`` entry; it has no
``make_stt`` client.
"""


@dataclass(frozen=True)
class AdapterSpec:
    """API dialect and model-specific request/response behavior.

    The ``riva_grpc`` speech fields ride here: ``function_id`` (hosted NVCF
    selects the model by function-id metadata), ``use_ssl``, ``language``,
    and the TTS-only ``voice`` and ``sample_rate``.
    """

    kind: ModelKind = KIND_OPENAI_COMPAT
    """The concrete client implementation used for this role."""

    model_name: str = ""
    """The model identifier sent to endpoints that require one."""

    reasoning_field: str | None = None
    """The response field containing reasoning, or ``None`` for auto-detection."""

    capabilities: dict[str, Any] = field(default_factory=dict)
    """Overrides used to construct the service's capability flags."""

    default_extras: dict[str, Any] = field(default_factory=dict)
    """Model-specific fields merged into every request payload."""

    function_id: str | None = None
    """NVCF function id for hosted Riva speech endpoints."""

    use_ssl: bool = False
    """Whether the Riva gRPC channel uses TLS."""

    language: str = "en-US"
    """BCP-47 language code for Riva speech recognition and synthesis."""

    voice: str = ""
    """Riva TTS voice name; the service default when empty."""

    sample_rate: int = 44100
    """Riva TTS output sample rate in Hz."""

    thinking: ThinkingSpec = field(default_factory=ThinkingSpec)
    """How the model switches reasoning, and its default state."""

    templates: dict[str, dict[str, str]] = field(default_factory=dict)
    """Prompt templates for prompts the adapter writes itself, every part filled in (``_templates``); only an LLM
    answering decisions renders one today (``decision``)."""


@dataclass(frozen=True)
class EndpointSpec:
    """Connectivity, authentication, timeout, and readiness for an adapter."""

    base_url: str = ""
    """The endpoint root URL, without a model-specific route."""

    api_key_env: str | None = None
    """Environment variable containing the bearer token, when required."""

    timeout: float = 60.0
    """Default request timeout in seconds."""

    readiness: Readiness = "health"
    """Policy for explicit ``health()`` calls; does not schedule startup probes."""

    health_path: str = "/health"
    """Path used by explicit HTTP ``health()`` calls (NIM: /v1/health/ready)."""

    @property
    def health_check(self) -> bool:
        """Whether an explicit ``health()`` call probes the endpoint."""

        return self.readiness == "health"


@dataclass(frozen=True)
class DeploymentSpec:
    """Process ownership for the endpoint that serves a model role.

    Client profiles can omit ``deployment``: the default ``external`` ownership
    leaves the endpoint's process lifecycle to its operator. Shared model-server
    profiles use ``managed`` to select processes to launch. Explicit ``reused``
    metadata remains supported for older profiles.

    ``credentials`` names keys the launched service itself needs (e.g.
    NGC_API_KEY for a NIM container's nvcr.io pull and engine download)
    even when the endpoint takes no API key.
    """

    ownership: Ownership = "external"
    """Whether the launcher starts, reuses, or does not manage the service."""

    service: str | None = None
    """The launcher service name for managed or reused deployments."""

    credentials: tuple[str, ...] = ()
    """Environment keys the launched service needs (collected by the launcher)."""


class _RoleSpec:
    """Read-only compatibility aliases for flat role-spec attributes."""

    adapter: AdapterSpec
    endpoint: EndpointSpec

    @property
    def kind(self) -> ModelKind:
        """The adapter implementation used for this role."""

        return self.adapter.kind

    @property
    def model_name(self) -> str:
        """The endpoint's configured model identifier."""

        return self.adapter.model_name

    @property
    def reasoning_field(self) -> str | None:
        """The response field containing reasoning, when explicitly configured."""

        return self.adapter.reasoning_field

    @property
    def capabilities(self) -> dict[str, Any]:
        """Capability overrides declared for this model role."""

        return self.adapter.capabilities

    @property
    def default_extras(self) -> dict[str, Any]:
        """Model-specific fields included in every request payload."""

        return self.adapter.default_extras

    @property
    def base_url(self) -> str:
        """The endpoint root URL."""

        return self.endpoint.base_url

    @property
    def api_key_env(self) -> str | None:
        """The environment variable containing the endpoint bearer token."""

        return self.endpoint.api_key_env

    @property
    def timeout(self) -> float:
        """The default request timeout in seconds."""

        return self.endpoint.timeout

    @property
    def health_check(self) -> bool:
        """Whether an explicit ``health()`` call probes the endpoint."""

        return self.endpoint.health_check

    @property
    def health_path(self) -> str:
        return self.endpoint.health_path

    @property
    def function_id(self) -> str | None:
        return self.adapter.function_id

    @property
    def use_ssl(self) -> bool:
        return self.adapter.use_ssl

    @property
    def language(self) -> str:
        return self.adapter.language

    @property
    def voice(self) -> str:
        return self.adapter.voice

    @property
    def sample_rate(self) -> int:
        return self.adapter.sample_rate

    def _set_specs(
        self,
        adapter: AdapterSpec,
        endpoint: EndpointSpec,
        deployment: DeploymentSpec,
    ) -> None:
        object.__setattr__(self, "adapter", adapter)
        object.__setattr__(self, "endpoint", endpoint)
        object.__setattr__(self, "deployment", deployment)


def _structured_specs(
    adapter: AdapterSpec | None,
    endpoint: EndpointSpec | None,
    deployment: DeploymentSpec | None,
    *,
    default_timeout: float,
) -> tuple[AdapterSpec, EndpointSpec, DeploymentSpec] | None:
    if adapter is None and endpoint is None:
        return None
    return (
        adapter or AdapterSpec(),
        endpoint or EndpointSpec(timeout=default_timeout),
        deployment or DeploymentSpec(),
    )


def _reject_mixed_construction(**legacy_nondefault: bool) -> None:
    mixed = [name for name, nondefault in legacy_nondefault.items() if nondefault]
    if mixed:
        raise TypeError(
            "cannot mix structured model specs with legacy fields: "
            + ", ".join(mixed)
        )


@dataclass(frozen=True, init=False)
class LLMSpec(_RoleSpec):
    """Configuration for a text chat-completion model role."""

    adapter: AdapterSpec = field(default_factory=AdapterSpec)
    """Model-specific request and response behavior."""

    endpoint: EndpointSpec = field(default_factory=EndpointSpec)
    """Endpoint connectivity, authentication, and readiness settings."""

    deployment: DeploymentSpec = field(default_factory=DeploymentSpec)
    """Launcher ownership metadata for the serving process."""

    def __init__(
        self,
        kind: ModelKind = KIND_OPENAI_COMPAT,
        base_url: str = "",
        model_name: str = "",
        api_key_env: str | None = None,
        reasoning_field: str | None = None,
        capabilities: dict[str, Any] | None = None,
        default_extras: dict[str, Any] | None = None,
        timeout: float = 60.0,
        health_check: bool = True,
        deployment: DeploymentSpec | None = None,
        *,
        adapter: AdapterSpec | None = None,
        endpoint: EndpointSpec | None = None,
        thinking: ThinkingSpec | None = None,
    ) -> None:
        structured = _structured_specs(
            adapter,
            endpoint,
            deployment,
            default_timeout=60.0,
        )
        if structured is not None:
            _reject_mixed_construction(
                kind=kind != KIND_OPENAI_COMPAT,
                base_url=bool(base_url),
                model_name=bool(model_name),
                api_key_env=api_key_env is not None,
                reasoning_field=reasoning_field is not None,
                capabilities=capabilities is not None,
                default_extras=default_extras is not None,
                thinking=thinking is not None,
                timeout=timeout != 60.0,
                health_check=health_check is not True,
            )
            self._set_specs(*structured)
            return
        self._set_specs(
            AdapterSpec(
                kind=kind,
                model_name=model_name,
                reasoning_field=reasoning_field,
                capabilities=capabilities or {},
                default_extras=default_extras or {},
                thinking=thinking or ThinkingSpec(),
            ),
            EndpointSpec(
                base_url=base_url,
                api_key_env=api_key_env,
                timeout=timeout,
                readiness="health" if health_check else "none",
            ),
            deployment or DeploymentSpec(),
        )


@dataclass(frozen=True, init=False)
class VLMSpec(_RoleSpec):
    """Configuration for an image- or video-language model role."""

    adapter: AdapterSpec = field(default_factory=AdapterSpec)
    """Model-specific request and response behavior."""

    endpoint: EndpointSpec = field(default_factory=EndpointSpec)
    """Endpoint connectivity, authentication, and readiness settings."""

    deployment: DeploymentSpec = field(default_factory=DeploymentSpec)
    """Launcher ownership metadata for the serving process."""

    def __init__(
        self,
        kind: ModelKind = KIND_OPENAI_COMPAT,
        base_url: str = "",
        model_name: str = "",
        api_key_env: str | None = None,
        capabilities: dict[str, Any] | None = None,
        default_extras: dict[str, Any] | None = None,
        timeout: float = 60.0,
        health_check: bool = True,
        deployment: DeploymentSpec | None = None,
        *,
        adapter: AdapterSpec | None = None,
        endpoint: EndpointSpec | None = None,
        thinking: ThinkingSpec | None = None,
    ) -> None:
        structured = _structured_specs(
            adapter,
            endpoint,
            deployment,
            default_timeout=60.0,
        )
        if structured is not None:
            _reject_mixed_construction(
                kind=kind != KIND_OPENAI_COMPAT,
                base_url=bool(base_url),
                model_name=bool(model_name),
                api_key_env=api_key_env is not None,
                capabilities=capabilities is not None,
                default_extras=default_extras is not None,
                thinking=thinking is not None,
                timeout=timeout != 60.0,
                health_check=health_check is not True,
            )
            self._set_specs(*structured)
            return
        self._set_specs(
            AdapterSpec(
                kind=kind,
                model_name=model_name,
                capabilities=capabilities or {},
                default_extras=default_extras or {},
                thinking=thinking or ThinkingSpec(),
            ),
            EndpointSpec(
                base_url=base_url,
                api_key_env=api_key_env,
                timeout=timeout,
                readiness="health" if health_check else "none",
            ),
            deployment or DeploymentSpec(),
        )


@dataclass(frozen=True, init=False)
class STTSpec(_RoleSpec):
    """Configuration for a speech-to-text model role."""

    adapter: AdapterSpec = field(default_factory=AdapterSpec)
    """Model-specific request and response behavior."""

    endpoint: EndpointSpec = field(
        default_factory=lambda: EndpointSpec(timeout=30.0)
    )
    """Endpoint connectivity, authentication, and readiness settings."""

    deployment: DeploymentSpec = field(default_factory=DeploymentSpec)
    """Launcher ownership metadata for the serving process."""

    def __init__(
        self,
        kind: ModelKind = KIND_OPENAI_COMPAT,
        base_url: str = "",
        api_key_env: str | None = None,
        timeout: float = 30.0,
        health_check: bool = True,
        deployment: DeploymentSpec | None = None,
        *,
        adapter: AdapterSpec | None = None,
        endpoint: EndpointSpec | None = None,
    ) -> None:
        structured = _structured_specs(
            adapter,
            endpoint,
            deployment,
            default_timeout=30.0,
        )
        if structured is not None:
            _reject_mixed_construction(
                kind=kind != KIND_OPENAI_COMPAT,
                base_url=bool(base_url),
                api_key_env=api_key_env is not None,
                timeout=timeout != 30.0,
                health_check=health_check is not True,
            )
            self._set_specs(*structured)
            return
        self._set_specs(
            AdapterSpec(kind=kind),
            EndpointSpec(
                base_url=base_url,
                api_key_env=api_key_env,
                timeout=timeout,
                readiness="health" if health_check else "none",
            ),
            deployment or DeploymentSpec(),
        )


@dataclass(frozen=True, init=False)
class TTSSpec(_RoleSpec):
    """Configuration for a text-to-speech model role."""

    adapter: AdapterSpec = field(default_factory=AdapterSpec)
    """Model-specific request and response behavior."""

    endpoint: EndpointSpec = field(
        default_factory=lambda: EndpointSpec(timeout=30.0)
    )
    """Endpoint connectivity, authentication, and readiness settings."""

    deployment: DeploymentSpec = field(default_factory=DeploymentSpec)
    """Launcher ownership metadata for the serving process."""

    def __init__(
        self,
        kind: ModelKind = KIND_OPENAI_COMPAT,
        base_url: str = "",
        api_key_env: str | None = None,
        timeout: float = 30.0,
        health_check: bool = True,
        deployment: DeploymentSpec | None = None,
        *,
        adapter: AdapterSpec | None = None,
        endpoint: EndpointSpec | None = None,
    ) -> None:
        structured = _structured_specs(
            adapter,
            endpoint,
            deployment,
            default_timeout=30.0,
        )
        if structured is not None:
            _reject_mixed_construction(
                kind=kind != KIND_OPENAI_COMPAT,
                base_url=bool(base_url),
                api_key_env=api_key_env is not None,
                timeout=timeout != 30.0,
                health_check=health_check is not True,
            )
            self._set_specs(*structured)
            return
        self._set_specs(
            AdapterSpec(kind=kind),
            EndpointSpec(
                base_url=base_url,
                api_key_env=api_key_env,
                timeout=timeout,
                readiness="health" if health_check else "none",
            ),
            deployment or DeploymentSpec(),
        )


@dataclass(frozen=True, init=False)
class EmbeddingSpec(_RoleSpec):
    """Configuration for a text-embedding model role."""

    adapter: AdapterSpec = field(default_factory=AdapterSpec)
    """Model-specific request and response behavior."""

    endpoint: EndpointSpec = field(default_factory=EndpointSpec)
    """Endpoint connectivity, authentication, and readiness settings."""

    deployment: DeploymentSpec = field(default_factory=DeploymentSpec)
    """Launcher ownership metadata for the serving process."""

    def __init__(
        self,
        kind: ModelKind = KIND_OPENAI_COMPAT,
        base_url: str = "",
        model_name: str = "",
        api_key_env: str | None = None,
        timeout: float = 60.0,
        health_check: bool = True,
        deployment: DeploymentSpec | None = None,
        *,
        adapter: AdapterSpec | None = None,
        endpoint: EndpointSpec | None = None,
    ) -> None:
        structured = _structured_specs(
            adapter,
            endpoint,
            deployment,
            default_timeout=60.0,
        )
        if structured is not None:
            _reject_mixed_construction(
                kind=kind != KIND_OPENAI_COMPAT,
                base_url=bool(base_url),
                model_name=bool(model_name),
                api_key_env=api_key_env is not None,
                timeout=timeout != 60.0,
                health_check=health_check is not True,
            )
            self._set_specs(*structured)
            return
        self._set_specs(
            AdapterSpec(kind=kind, model_name=model_name),
            EndpointSpec(
                base_url=base_url,
                api_key_env=api_key_env,
                timeout=timeout,
                readiness="health" if health_check else "none",
            ),
            deployment or DeploymentSpec(),
        )


@dataclass(frozen=True)
class OCRSpec(_RoleSpec):
    """Configuration for OCR via the Nemotron v2 HTTP protocol."""

    adapter: AdapterSpec = field(default_factory=lambda: AdapterSpec(kind="nemotron_ocr"))
    """OCR request dialect."""
    endpoint: EndpointSpec = field(default_factory=lambda: EndpointSpec(health_path="/v1/health/ready"))
    """Endpoint connectivity and readiness."""
    deployment: DeploymentSpec = field(default_factory=DeploymentSpec)
    """Launcher ownership metadata."""


@dataclass(frozen=True)
class DecisionSpec(_RoleSpec):
    """Configuration for a choice-only structured decision endpoint.

    ``kind: systemone`` is a Clef decision server. An ``openai_compat`` adapter
    (an LLM preset or the fields an ``llm`` entry takes) answers decisions with
    an LLM instead: one label per question under a JSON schema.
    """

    adapter: AdapterSpec = field(default_factory=lambda: AdapterSpec(kind=KIND_SYSTEMONE))
    """Model identifier and adapter settings."""

    endpoint: EndpointSpec = field(default_factory=lambda: EndpointSpec(timeout=30.0))
    """Endpoint connectivity, authentication, and readiness settings."""

    deployment: DeploymentSpec = field(default_factory=DeploymentSpec)
    """Launcher ownership metadata for the serving process."""


Spec = LLMSpec | VLMSpec | STTSpec | TTSSpec | EmbeddingSpec | DecisionSpec | OCRSpec
"""Any typed model-role specification stored in :class:`ModelsConfig`."""

T = TypeVar("T", LLMSpec, VLMSpec, STTSpec, TTSSpec, EmbeddingSpec, DecisionSpec, OCRSpec)


@dataclass(frozen=True)
class ModelsConfig:
    """Logical-name to typed model-role specifications."""

    entries: dict[str, Spec]
    """Model-role specifications keyed by application-defined logical name."""

    def llm(self, name: str) -> LLMSpec:
        """Return the LLM specification named *name*."""

        return _typed(self.entries, name, LLMSpec)

    def vlm(self, name: str) -> VLMSpec:
        """Return the VLM specification named *name*."""

        return _typed(self.entries, name, VLMSpec)

    def stt(self, name: str) -> STTSpec:
        """Return the speech-to-text specification named *name*."""

        return _typed(self.entries, name, STTSpec)

    def tts(self, name: str) -> TTSSpec:
        """Return the text-to-speech specification named *name*."""

        return _typed(self.entries, name, TTSSpec)

    def embedding(self, name: str) -> EmbeddingSpec:
        """Return the embedding specification named *name*."""

        return _typed(self.entries, name, EmbeddingSpec)

    def ocr(self, name: str) -> OCRSpec:
        """Return the OCR specification named *name*."""
        return _typed(self.entries, name, OCRSpec)

    def decision(self, name: str) -> DecisionSpec:
        """Return the decision specification named *name*."""

        return _typed(self.entries, name, DecisionSpec)

    @property
    def required_credentials(self) -> tuple[str, ...]:
        """Return the sorted environment-variable names required by all roles."""

        return tuple(sorted({
            spec.endpoint.api_key_env
            for spec in self.entries.values()
            if spec.endpoint.api_key_env
        }))


def _typed(entries: dict[str, Spec], name: str, cls: type[T]) -> T:
    try:
        spec = entries[name]
    except KeyError as exc:
        raise KeyError(f"no spec named {name!r} in models config") from exc
    if not isinstance(spec, cls):
        raise TypeError(
            f"spec {name!r} is {type(spec).__name__}, expected {cls.__name__}"
        )
    return spec


def load_models_config(path: Path | str) -> ModelsConfig:
    """Load a YAML or JSON model profile and resolve its adapter presets.

    The file may contain model entries directly or nested below a ``models``
    key. Invalid entries raise :class:`ValueError` with the file path and role
    name included in the message.
    """

    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: top-level must be a mapping")
    return load_models_config_from_dict(raw, source=str(path))


def load_models_config_from_dict(
    raw: dict[str, Any], *, source: str = "<dict>"
) -> ModelsConfig:
    """Build a model configuration from a parsed direct or ``models`` mapping.

    ``source`` labels validation errors and is useful when the mapping did not
    originate from a file.
    """

    if not isinstance(raw, dict):
        raise ValueError(f"{source}: top-level must be a mapping")
    models = raw.get("models", raw)
    if not isinstance(models, dict):
        raise ValueError(f"{source}: 'models' must be a mapping")

    entries: dict[str, Spec] = {}
    for name, body in models.items():
        if not isinstance(name, str) or not name:
            raise ValueError(f"{source}: model role names must be non-empty strings")
        if not isinstance(body, dict):
            raise ValueError(f"{source}: entry {name!r} must be a mapping")
        try:
            entries[name] = _build_spec(_flatten_entry(body))
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"{source}: entry {name!r}: {exc}") from exc
    return ModelsConfig(entries=entries)


def _flatten_entry(body: dict[str, Any]) -> dict[str, Any]:
    """Normalize nested and transitional mixed entries to the legacy shape."""

    if not any(key in body for key in ("adapter", "endpoint", "deployment")):
        return dict(body)
    if "api_key_env" in body:
        raise ValueError(
            "structured profiles must declare api_key_env in endpoint"
        )

    sections: dict[str, dict[str, Any]] = {}
    for label in ("adapter", "endpoint", "deployment"):
        value = body.get(label, {})
        if not isinstance(value, dict):
            raise ValueError(f"{label} must be a mapping")
        sections[label] = dict(value)

    adapter = sections["adapter"]
    if "preset" in adapter:
        preset = adapter.pop("preset")
        if not isinstance(preset, str) or not preset:
            raise ValueError("adapter preset must be a non-empty string")
        if "kind" in adapter:
            raise ValueError("adapter cannot declare both preset and kind")
        adapter["kind"] = f"preset:{preset}"

    flattened = {
        key: value
        for key, value in body.items()
        if key not in {"adapter", "endpoint", "deployment"}
    }
    for label in ("adapter", "endpoint"):
        overlap = flattened.keys() & sections[label].keys()
        if overlap:
            fields = ", ".join(sorted(overlap))
            raise ValueError(
                f"{label} fields also declared at role level: {fields}"
            )
        flattened.update(sections[label])
    flattened["deployment"] = sections["deployment"]
    return flattened


def _build_spec(body: dict[str, Any]) -> Spec:
    resolved, preset_category = _resolve_preset(body)
    # A profile's legacy enable_thinking key overrides an inherited preset
    # default, so only a conflict within the profile itself is an error.
    check_legacy_conflict(
        ThinkingSpec(
            control=_thinking_spec(resolved).control,
            default=_thinking_spec(body).default,
        ),
        _mapping(body, "default_extras"),
    )
    explicit_category = resolved.get("category")
    if (
        preset_category is not None
        and explicit_category is not None
        and explicit_category != preset_category
        # An LLM preset may back a decision entry (an LLM-answered decision).
        and (preset_category, explicit_category) != ("llm", "decision")
    ):
        raise ValueError(
            f"category mismatch: preset gave {preset_category!r}, "
            f"entry gave {explicit_category!r}"
        )
    category = explicit_category or preset_category
    if category not in {"llm", "vlm", "stt", "tts", "embedding", "decision", "ocr"}:
        raise ValueError(
            f"missing or unknown category {category!r}; "
            "set category when not using a preset"
        )
    return _construct(category, resolved)


def _resolve_preset(body: dict[str, Any]) -> tuple[dict[str, Any], Category | None]:
    kind = body.get("kind", KIND_OPENAI_COMPAT)
    if not isinstance(kind, str):
        raise ValueError("adapter kind must be a string")
    if not kind.startswith("preset:"):
        return dict(body), None
    preset_name = kind.split(":", 1)[1]
    if not preset_name:
        raise ValueError("preset name must be non-empty")
    preset = _presets.get_preset(preset_name)
    merged = merge_dicts(preset, body, skip_keys=("kind",))
    merged["kind"] = preset.get("kind", KIND_OPENAI_COMPAT)
    return merged, preset["category"]


def _construct(category: Category, body: dict[str, Any]) -> Spec:
    kind = body.get("kind", KIND_OPENAI_COMPAT)
    if kind == KIND_RIVA_GRPC and category not in ("stt", "tts"):
        raise ValueError("riva_grpc is a speech kind; use it for stt/tts only")
    if (kind == "nemotron_ocr") != (category == "ocr"):
        raise ValueError("ocr requires kind nemotron_ocr, which is only valid for ocr")
    if kind == KIND_SYSTEMONE and category != "decision":
        raise ValueError("systemone is a decision kind; use it for decision only")
    if category == "decision" and kind not in (KIND_SYSTEMONE, KIND_OPENAI_COMPAT):
        raise ValueError(
            "decision category requires the systemone adapter kind "
            "or an openai_compat LLM adapter"
        )
    if kind == KIND_SPEAKER_STREAM:
        _check_speaker_stream(category, body)
    if kind not in (KIND_OPENAI_COMPAT, KIND_RIVA_GRPC, KIND_SYSTEMONE, "nemotron_ocr", KIND_SPEAKER_STREAM):
        raise ValueError(f"unsupported adapter kind: {kind!r}")

    endpoint = EndpointSpec(
        base_url=_require_str(body, "base_url"),
        api_key_env=_optional_str(body, "api_key_env"),
        timeout=_timeout(body, category),
        readiness=_readiness(body),
        health_path=_health_path(body, default="/v1/health/ready" if category == "ocr" else "/health"),
    )
    thinking, default_extras = lift_legacy_default(
        _thinking_spec(body), _mapping(body, "default_extras"),
    )
    adapter = AdapterSpec(
        kind=kind,
        model_name=(
            _require_str(body, "model_name")
            if category in ("llm", "vlm", "embedding", "decision")
            else ""
        ),
        reasoning_field=_optional_str(body, "reasoning_field"),
        capabilities=_mapping(body, "capabilities"),
        default_extras=default_extras,
        thinking=thinking,
        function_id=_optional_str(body, "function_id"),
        use_ssl=_riva_bool(body, "use_ssl", False),
        language=_riva_str(body, "language", "en-US", allow_empty=False),
        voice=_riva_str(body, "voice", "", allow_empty=True),
        sample_rate=_riva_sample_rate(body),
        templates=parse_templates(
            body.get("templates"),
            allowed=(DECISION_TEMPLATE,) if (category, kind) == ("decision", KIND_OPENAI_COMPAT) else (),
        ),
    )
    deployment = _deployment(body.get("deployment", {}))

    if category == "llm":
        return LLMSpec(adapter=adapter, endpoint=endpoint, deployment=deployment)
    if category == "ocr":
        return OCRSpec(adapter=adapter, endpoint=endpoint, deployment=deployment)
    if category == "vlm":
        return VLMSpec(adapter=adapter, endpoint=endpoint, deployment=deployment)
    if category == "stt":
        return STTSpec(adapter=adapter, endpoint=endpoint, deployment=deployment)
    if category == "tts":
        return TTSSpec(adapter=adapter, endpoint=endpoint, deployment=deployment)
    if category == "embedding":
        return EmbeddingSpec(
            adapter=adapter,
            endpoint=endpoint,
            deployment=deployment,
        )
    if category == "decision":
        return DecisionSpec(
            adapter=adapter,
            endpoint=endpoint,
            deployment=deployment,
        )
    raise AssertionError(category)


def _check_speaker_stream(category: Category, body: dict[str, Any]) -> None:
    if category != "stt":
        raise ValueError("speaker_stream is a speech-input kind; use it for stt only")
    if "api_key_env" in body:
        raise ValueError("speaker_stream endpoints take no api_key_env")
    if "timeout" in body:
        raise ValueError("speaker_stream takes its timeout from voice_gate.yaml speaker.timeout_s")
    base_url = body.get("base_url")
    parsed = urlsplit(base_url) if isinstance(base_url, str) else None
    if (
        parsed is None
        or parsed.scheme != "http"
        or parsed.hostname is None
        or parsed.port is None
        or parsed.username is not None
        or parsed.password is not None
        or parsed.path not in {"", "/"}
        or parsed.query
        or parsed.fragment
    ):
        raise ValueError(
            "speaker_stream base_url must be an HTTP origin with a port, such as http://127.0.0.1:8102"
        )


def _readiness(body: dict[str, Any]) -> Readiness:
    legacy = body.get("health_check")
    if "health_check" in body and not isinstance(legacy, bool):
        raise ValueError("health_check must be a boolean")

    readiness = body.get("readiness")
    if readiness is None:
        return "health" if legacy is not False else "none"
    if readiness not in {"health", "none"}:
        raise ValueError(f"unsupported readiness policy: {readiness!r}")
    if "health_check" in body and (readiness == "health") != legacy:
        raise ValueError("readiness conflicts with health_check")
    return readiness


def _riva_bool(body: dict[str, Any], key: str, default: bool) -> bool:
    value = body.get(key, default)
    if not isinstance(value, bool):
        raise ValueError(f"{key} must be a boolean")
    return value


def _riva_str(
    body: dict[str, Any], key: str, default: str, *, allow_empty: bool
) -> str:
    value = body.get(key, default)
    if not isinstance(value, str) or (not allow_empty and not value):
        raise ValueError(f"{key} must be a non-empty string")
    return value


def _riva_sample_rate(body: dict[str, Any]) -> int:
    value = body.get("sample_rate", 44100)
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError("sample_rate must be a positive integer")
    return value


def _health_path(body: dict[str, Any], *, default: str = "/health") -> str:
    path = body.get("health_path", default)
    if not isinstance(path, str) or not path.startswith("/"):
        raise ValueError("health_path must be a string starting with '/'")
    return path


def _deployment(value: Any) -> DeploymentSpec:
    if not isinstance(value, dict):
        raise ValueError("deployment must be a mapping")
    ownership = value.get("ownership", "external")
    if ownership not in {"managed", "reused", "external"}:
        raise ValueError(f"unsupported deployment ownership: {ownership!r}")
    service = _optional_str(value, "service")
    if ownership != "external" and service is None:
        raise ValueError(f"{ownership} deployments require a service name")
    credentials = value.get("credentials", [])
    if not isinstance(credentials, list):
        raise ValueError("deployment credentials must be a list")
    if not all(isinstance(name, str) and name for name in credentials):
        raise ValueError("deployment credentials must be non-empty strings")
    return DeploymentSpec(
        ownership=ownership, service=service, credentials=tuple(credentials)
    )


def _timeout(body: dict[str, Any], category: Category) -> float:
    default = 60.0 if category in ("llm", "vlm", "embedding") else 30.0
    value = body.get("timeout", default)
    if isinstance(value, bool):
        raise ValueError("timeout must be a positive number")
    try:
        timeout = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError("timeout must be a positive number") from exc
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("timeout must be a positive number")
    return timeout


def _mapping(body: dict[str, Any], key: str) -> dict[str, Any]:
    value = body.get(key, {})
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ValueError(f"{key} must be a mapping")
    return dict(value)


def _thinking_spec(body: dict[str, Any]) -> ThinkingSpec:
    return ThinkingSpec.from_mapping(_mapping(body, "thinking"))


def _optional_str(body: dict[str, Any], key: str) -> str | None:
    value = body.get(key)
    if value is None:
        return None
    if not isinstance(value, str) or not value:
        raise ValueError(f"{key} must be a non-empty string")
    return value


def _require_str(body: dict[str, Any], key: str) -> str:
    value = _optional_str(body, key)
    if value is None:
        raise ValueError(f"missing required string field {key!r}")
    return value
