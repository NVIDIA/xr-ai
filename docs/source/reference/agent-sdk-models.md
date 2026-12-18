<!--
  SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
  SPDX-License-Identifier: Apache-2.0
-->

# xr-ai-models

## Overview

The model that works for your prototype may change as you tune quality,
hardware use, or deployment. Shared model interfaces let your application call
the capabilities it needs while configuration selects the supported model
adapter and endpoint.

## Model interfaces

<a id="contract"></a>
(agent-sdk-models-contract)=
The protocols cover LLM, VLM, STT, TTS, embedding, decision, and OCR services.
Workers construct clients through the factories in `xr-ai-models`; model HTTP
and vendor SDK calls stay inside the adapters. Refer to
{doc}`python/index` for exact classes, methods, fields, and defaults. Refer to
{doc}`/components/ai-services` for server operation.

<a id="quickstart"></a>
(agent-sdk-models-quickstart)=
## Construct a model client

```python
from xr_ai_models import ChatMessage, load_models_config, make_llm

config = load_models_config("yaml/models.json")
async with make_llm(config, "llm") as llm:
    response = await llm.chat(
        [ChatMessage(role="user", content="hello")],
        max_tokens=128,
        enable_thinking=True,
    )
    print(response.content, response.reasoning)
```

Choice-only decision clients use `make_decision` and the SystemOne adapter:

```python
from xr_ai_models import DecisionQuestion, load_models_config, make_decision

config = load_models_config("yaml/models.json")
async with make_decision(config, "triage") as decisions:
    result = await decisions.decide(
        "The participant asked to start the timer.",
        {
            "approval": DecisionQuestion(
                instructions="Did the participant explicitly approve the action?",
                criteria={"yes": "An explicit approval", "no": "No explicit approval"},
            )
        },
    )
    print(result.answers["approval"].choice)
```

The profile entry uses `category: decision`, `kind: systemone`, a model name,
and an endpoint. A request the service rejects as more input than its model
accepts (HTTP 413) raises `DecisionInputTooLargeError`. The limit belongs to the
service, so a caller handles this by retrying with less input. The standalone
{doc}`Clef-Flash guide </reference/clef-flash>` documents the local service and
its pinned model release.

A deployment without a decision model can back a `category: decision` entry
with an OpenAI-compatible LLM instead. The entry takes the same adapter and
endpoint fields as an `llm` entry, a preset included:

```json
{
  "models": {
    "router": {
      "category": "decision",
      "adapter": {"preset": "nemotron_omni"},
      "endpoint": {"base_url": "http://localhost:8108"}
    }
  }
}
```

`make_decision` returns the same `DecisionService`. Each `decide` call is one
chat request for all questions. The reply is constrained to the permitted
labels by a JSON schema (`response_format`), with reasoning off and temperature
0. The endpoint must accept OpenAI's `json_schema` response format, as vLLM does.
Every answer is checked: a reply without exactly one permitted label per
question raises. An LLM reports no calibrated probabilities, so the chosen
label has confidence 1.0, and the probabilities are 1.0 for it and 0.0 for the
others. Images are sent as image parts when the adapter declares `vision`; a
text-only adapter raises on images. Only an `llm` preset can back a decision
entry. `health()` probes the LLM endpoint as an `llm` entry does.

The prompt the LLM reads is a template that travels with the entry, because the
best layout depends on the model. By default the questions come first, then the
state. Override any part under `adapter.templates.decision`; parts you leave out
keep their defaults:

```json
"adapter": {
  "preset": "nemotron_omni",
  "templates": {
    "decision": {
      "system": "",
      "user": "State:\n{state}\n\nQuestions:\n\n{questions}"
    }
  }
}
```

| Part | Placeholders | Default |
|---|---|---|
| `system` | `{state}`, `{questions}` | an instruction to answer each question with one of its labels; `""` sends no system message |
| `user` | `{state}`, `{questions}` | `Questions:`, the questions, then `State:` and the state |
| `question` | `{id}`, `{instructions}`, `{labels}` | the question id, its instructions, then its labels; questions are joined by a blank line |
| `label` | `{label}`, `{criterion}` | `- "<label>": <criterion>`; labels are joined by newlines |

`{state}` and `{questions}` must each appear exactly once across `system` and
`user`. Placeholders are plain `str.format` names (`{{` and `}}` are literal
braces). Every template is checked when the configuration loads. The JSON
schema and the strict reply check are not templated: a template changes what
the model reads, never what `decide` returns.

(profile-contract)=
Model entry names are application-defined. Applications can configure multiple
LLMs under distinct names with `make_llm(config, name)`, using the same endpoint
or different endpoints.

A client profile names logical roles and declares adapters and endpoints:

```json
{
  "models": {
    "llm": {
      "category": "llm",
      "adapter": {"preset": "nemotron_omni"},
      "endpoint": {
        "base_url": "http://localhost:8108",
        "timeout": 60.0
      }
    }
  }
}
```

- `adapter` owns the model name, wire quirks, capabilities, default request
  extras, and reasoning-field normalization.
- `endpoint` owns connectivity, timeouts, and environment-variable credentials.
  Optional health settings control explicit SDK `health()` calls; they do not
  cause consumer workers to poll endpoints at startup.
- Optional `deployment` metadata selects the processes a shared model-server
  orchestrator manages. Consumer profiles omit it: their endpoints are operated
  outside the sample, whether locally or remotely. Existing explicit `reused`
  and `external` entries remain supported for compatibility.

## Annotated consumer configuration

The package reference below shows local endpoint examples, not a default launch
stack. Copy `models.yaml.sample` to your application's `models.yaml`, keep only
the roles it uses, and pass that file explicitly to `load_models_config`.
Loading it does not connect to or launch a model server.
The launcher requires JSON deployment profiles; this worker-side YAML reference
does not replace a launcher's `models.json`.
Refer to {doc}`/guides/deploying-with-nim` for the separate annotated NIM profile
and its transport-specific settings.

```{literalinclude} ../../../agent-sdk/xr-ai-models/models.yaml.sample
:language: yaml
```

(deployment-profiles)=
Workers may load JSON or YAML. For compatibility, the loader accepts a direct
role mapping, legacy flat entries, `health_check: true` or `health_check: false`,
and `kind: preset:<name>`. The public role-spec classes also retain their legacy
flat constructors and read-only flat properties. Profiles shared with the
launcher must use the wrapped nested JSON form with `adapter`,
`endpoint`, and `deployment` objects. Only the worker-side loader accepts omitted
`deployment` metadata. Launcher credentials are explicit: endpoint credentials
use `api_key_env`, while credentials needed by a managed service itself use
`deployment.credentials`.

## Request failures

Applications handle errors from model requests. For worker startup behavior,
refer to {ref}`consumer-model-readiness`.

## Built-in adapters

| Preset | Target | Important behavior |
|---|---|---|
| `cosmos3_nano_reasoner` | Cosmos3 Nano VLM | Image; video requires `max_videos_per_prompt >= 1`; no reasoning switch |
| `cosmos_vlm` | Cosmos-Reason1 compatibility | Image; video requires `max_videos_per_prompt >= 1`; thinking disabled by default |
| `nemotron3_nano` | Nemotron 3 Nano LLM | Normalizes the `reasoning` field; thinking disabled unless requested |
| `nemotron_omni` | Nemotron Omni | Tool calls, forced tool calls and JSON Schema output, image and video, `reasoning_content` normalization; thinking disabled unless requested |
| `nemotron_embedding` | Embedding server | OpenAI-compatible dense vectors |
| `nemotron_ocr` | Hugging Face OCR server or OCR NIM 2.0 | Multilingual text, confidence, normalized polygons; `/v1/ocr` |
| `parakeet_stt` | STT server | OpenAI-compatible transcription |
| `pocket_tts` | Pocket TTS | OpenAI-compatible synthesis plus native PCM streaming |
| `magpie_tts` | Magpie TTS | OpenAI-compatible speech synthesis |

The Cosmos adapter capability describes the supported request shape, but the
server controls whether video input is enabled. Every checked-in `vlm-server`
profile sets `max_videos_per_prompt: 0` to avoid reserving unused activation
memory. Set it to at least `1` and restart the persistent VLM server before
sending a video request.

(agent-sdk-models-thinking)=
## Reasoning control

Callers request reasoning per call with `enable_thinking`. `True` or `False`
always applies to that call; omitting it (`None`) uses the endpoint default.
Code written this way runs unchanged when a deployment swaps models, because
the adapter's `thinking` setting decides how the switch reaches the model:

| `control` | Wire behavior | Used by |
|---|---|---|
| `chat_template` | `chat_template_kwargs.enable_thinking`; `thinking_budget` as vLLM's `thinking_token_budget` | `nemotron3_nano`, `nemotron_omni`, `cosmos_vlm` |
| `system_prompt` | A `detailed thinking on` or `off` line at the start of the system message | Profiles for Llama-Nemotron endpoints |
| `none` | Nothing is sent; the model has no switch or rejects template arguments | `cosmos3_nano_reasoner` |
| unset | `chat_template` when `default` is set; otherwise only an explicit `enable_thinking=True` sends the switch. A supplied budget is sent unless reasoning is explicitly off. | Profiles without a preset |

The per-call `thinking_budget` is sent as `thinking_token_budget` for
`chat_template` and unset controls unless reasoning is off. Budget enforcement
requires support in the deployed model server, independently of support for
the thinking switch. It has been verified on Nemotron Omni served by vLLM with
`--reasoning-parser nemotron_v3`; NIM budget support has not been qualified.
Other endpoints may reject or ignore the field. The SDK does not detect budget
support or retry without it. Omitting `thinking_budget` (or passing `None`)
leaves the thinking switch available without requesting a reasoning cap.
Sample requests that explicitly pass a budget continue to send it; selecting
a different endpoint profile does not independently disable that budget.

`default` is the endpoint's reasoning state when a call does not choose one;
`null` sends no switch and leaves the model's own default. With `system_prompt`,
a complete `detailed thinking on` or `off` line already in the system message
stands for the default, and an explicit `enable_thinking` replaces it. A profile
overrides either key on top of its preset:

```yaml
adapter:
  preset: nemotron3_nano
  thinking:
    default: true
```

Set `control: none` for a hosted endpoint that rejects unknown request fields;
such a model ignores `enable_thinking`. `capabilities.reasoning` reports only
whether responses carry a separate reasoning field, not whether the switch is
honored. A legacy `default_extras.chat_template_kwargs.enable_thinking`
boolean is still accepted: with `control: chat_template` or unset it becomes
`thinking.default`, overriding the preset's, and a call can override it. With
another control it is sent unchanged. A profile that sets both keys to
different values is rejected.

(agent-sdk-models-structured-output)=
## Structured output and forced tool calls

`LLMService.chat`, `stream` and `stream_events` accept two constraints:

- `response_schema`, a JSON Schema mapping (for example a Pydantic model's
  `model_json_schema()`), limits the response text to one JSON value matching
  it. It is sent as the OpenAI-compatible `response_format` of type
  `json_schema`. It cannot be combined with tools.
- `tool_choice` is `"auto"`, `"none"`, `"required"` (some tool must be called)
  or the name of one supplied tool (that tool must be called).

Use `chat` or `stream_events` for forced tool calls. The text-only `stream`
method rejects a forced choice instead of silently discarding the tool call.
For a named streamed choice, the completed batch must contain exactly one call
to that tool before any tool call is emitted. Truncated batches are rejected.

`VLMService.ask_image`, `ask_images`, `ask_video`, `stream` and
`stream_images` accept `response_schema`; vision methods take no tools or
`tool_choice`. `OpenAICompatVLM` builds its requests with the same LLM client,
so the image or video parts and question are sent unchanged, and the default
precedence, validation and capability rules below apply to them as well. A
VLM's capabilities are those of its chat endpoint.
The text-only eval below does not qualify image or video requests. Before
enabling `json_schema` for a VLM deployment, exercise its actual image and video
methods with representative media and schemas, including streaming image
requests, and validate every response against its schema.

The client serializes these constraints as request fields. Callers own their
messages, including format instructions required by their model; the client
never inserts the schema into a prompt or chooses a reasoning policy.
Reasoning controls and optional token budgets work independently of output
constraints. Budget enforcement depends on the server and does not guarantee a
complete answer.

Request construction applies deployment `adapter.default_extras` first, then
explicit call arguments. Omitted optional values retain their configured
defaults. The client owns the model, messages and streaming mode. Validation
checks the resulting request, including constraints supplied by deployment
defaults, before sending it. A request cannot combine JSON Schema output with
tools, name an absent tool, or use an undeclared constraint.

A forced tool call requests a call, not strict argument validation. Servers may
constrain only the call's structure. Callers validate every response and handle
refusals, truncation and inference failures. A response cut off at `max_tokens`
is not a complete value; neither constrained decoding nor a reasoning budget
prevents that failure. Native tools validate arguments before execution.

### Endpoint support and evaluation

Support depends on the model and server deployment. The adapter's
`capabilities.json_schema` and `capabilities.tool_choice` declare which request
features the endpoint supports, not that every generation will succeed.
`nemotron_omni` declares both for its vLLM endpoint. A refused or truncated
generation remains a per-request outcome; it does not disable the feature.

Use the eval in
[`agent-sdk/xr-ai-models/eval`](https://github.com/NVIDIA/xr-ai/tree/main/agent-sdk/xr-ai-models/eval)
to measure schema validity, tool-call presence, correctness, and latency on
the intended deployment. The text-only eval does not establish image and video
behavior or support on an external NIM endpoint. Check the target server's
supported request features and exercise the modes the application uses.
Other presets declare neither capability by default; an endpoint profile can
declare its supported features through the existing configuration:

```yaml
adapter:
  preset: nemotron3_nano
  capabilities:
    json_schema: true
    tool_choice: true
```

An undeclared constraint raises `ValueError` before transport. `"auto"` and
`"none"` need no forced-call capability.

<a id="protocols"></a>
(agent-sdk-models-protocols)=
`ChatResponse.reasoning` is the canonical post-normalization field. Model
adapters absorb whether the provider calls it `reasoning` or
`reasoning_content`. LLM and VLM calls accept controlled per-request headers for
Relay lineage, but callers cannot replace the profile's `Authorization` header.

Single-image `ask_image()` and `stream()` calls are wrappers over the ordered
multi-image methods. All images are placed in one user message in caller order.

(remote-and-hosted-nim-endpoints)=
<a id="remote--hosted-nim-endpoints"></a>
(remote-hosted-nim-endpoints)=
## Hosted endpoints

A hosted OpenAI-compatible endpoint changes only the profile:

```json
{
  "models": {
    "vlm": {
      "category": "vlm",
      "adapter": {
        "kind": "openai_compat",
        "model_name": "nvidia/cosmos3-nano-reasoner"
      },
      "endpoint": {
        "base_url": "https://integrate.api.nvidia.com",
        "api_key_env": "NGC_API_KEY"
      }
    }
  }
}
```

For code that calls `health()` explicitly, `readiness: none` makes that call
succeed without a request; `health_path` selects the HTTP route when probing is
enabled. Tea making's RAG service requires this configuration for hosted embedding
endpoints; refer to {ref}`rag-embedding-health`.

## Deployment profiles

Use the same factories and typed interfaces for local development and native
NIM deployment. The example in `deployment/nim/models.yaml` selects native HTTP
chat and embedding endpoints and Riva gRPC speech, without compatibility servers.
The embedding factory honors existing request defaults, including asymmetric
`input_type` batches. Refer to {doc}`/guides/deploying-with-nim` for deployment
ownership, sample configuration paths, and validation commands.

(riva-grpc-speech-nim-stt-tts)=
## Riva speech over gRPC

Riva speech NIMs use `kind: riva_grpc`, not OpenAI `/v1/audio`. Install the
`riva` extra; its `nvidia-riva-client` import is deferred until `make_stt()` or
`make_tts()` selects that kind.

```yaml
stt:
  kind: riva_grpc
  category: stt
  base_url: localhost:50051
  language: en-US
```

STT accepts 16-bit PCM WAV or raw int16 PCM with an explicit sample rate. TTS
also accepts `voice` and `sample_rate`. A hosted NVCF endpoint uses TLS,
`api_key_env`, and its `function_id`. If custom code explicitly calls `health()`,
set `health_check: false` for a hosted endpoint without a channel-ready health
surface. Recognition timeout and cancellation cancel the native RPC and join
its pending client read; synthesis uses the same cleanup rule for streamed
audio.

## Tests

The CPU-only `tests/test_models_*.py` modules exercise model wire formats with
the `tests/_stub_openai.StubOpenAI` httpx mock transport. Run them from the
repository root:

```bash
uv run --project tests pytest -q tests/test_models_*.py
```
