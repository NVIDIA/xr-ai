<!--
  SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
  SPDX-License-Identifier: Apache-2.0
-->

# Release migration

## Overview

Required changes when upgrading from `v0.4.0-beta` to the checked-out version.
`main` is unreleased. Apply the entries relevant to your application's SDK
usage, configuration, clients, and services.

## Changes since v0.4.0-beta

If upgrading from an older release, first apply
{doc}`migration-history/v0.3.0-beta-to-v0.4.0-beta`. Refer to
{doc}`migration-history` for earlier guides and apply them in release order.

### Agent sample projects and configuration paths

The six agent samples now keep application code and dependencies in the sample
root project. In saved evaluator commands, change
`--project agent-samples/<sample>/worker` to
`--project agent-samples/<sample>`. For example:

```bash
uv --config-file uv.toml run --project agent-samples/conversation-example \
  python agent-samples/conversation-example/eval/run_decision_eval.py
```

For Procedure Capture Guide, invoke the validator with
`python -m procedure_capture_guide._validate_guide` in the sample project.

Update saved references to these YAML files under each sample's `yaml/`
directory. The configuration keys and values remain the same.

| Old filename | New filename |
|---|---|
| `conversation_example_worker.yaml` | `conversation_example.yaml` |
| `simple_vlm_example_worker.yaml` | `simple_vlm_example.yaml` |
| `lab_instrument_monitoring_worker.yaml` | `lab_instrument_monitoring.yaml` |
| `tea_making_worker.yaml` | `tea_making_sample.yaml` |
| `worker.yaml` (Procedure Capture Guide) | `procedure_capture_guide.yaml` |
| `xr_render_demo_worker.yaml` | `xr_render_demo.yaml` |

### Packaged model service defaults

The nine local model services now ship their default YAML inside their Python
packages. To start a service with its shipped settings, remove the
`--config services/<service>/<command>.yaml` argument from saved commands.
You can also pass the packaged checkout file explicitly at
`services/<service>/<package>/default.yaml`. Keep passing `--config` for your
own service YAML files.

Partial service YAMLs now inherit omitted settings from the packaged file.
If your custom configuration relied on earlier fallbacks, set those values
explicitly when upgrading.

| Applies to | Inherited setting | To keep the previous behavior |
|---|---|---|
| All nine services | Checkout `models/` or installed `~/.cache/xr-ai/models` | `model_cache: ../../models` relative to your YAML |
| All four vLLM services | Docker | `vllm_backend: pip` |
| VLM and embedding | Eager execution | `enforce_eager: false` |
| VLM | Async scheduling, four images and data parallel encoding | `async_scheduling: false`, `max_images_per_prompt: 1`, `mm_encoder_tp_mode: null` |
| Nemotron Omni | 32768 tokens and 64 video frames | `max_model_len: 131072`, `video_num_frames: 256` |
| Pocket TTS | CUDA | `device: auto` |
| Magpie TTS | Packaged revision for the shipped model | `model_revision: null` to unpin |

When a standalone service YAML changes the model, VLM drops the packaged
Cosmos architecture override and Magpie drops the packaged revision. Supply
`hf_overrides` or `model_revision` explicitly if the replacement requires it.

Sample model stacks continue to apply their GPU profiles on top of the
shipped service settings. Refer to {doc}`/guides/customizing-model-servers`
for example commands and the configuration reference.

### NeMo speech environments require Python 3.12

STT and Magpie TTS now require Python 3.12 or newer for NeMo 3.1.0;
speaker STT already requires Python 3.12. Stop the running model stack before
updating, then refresh each affected environment from the repository root:

```bash
uv --config-file uv.toml sync --python 3.12 --project services/stt-server
uv --config-file uv.toml sync --python 3.12 --project services/magpie-tts
uv --config-file uv.toml sync --python 3.12 --project services/speaker-stt
```

For example, replace an STT environment using `--python 3.11` with
`--python 3.12`. Qualify the refreshed environments on the intended Linux GPU
before restarting the stack. Refer to
[NeMo service qualification](../guides/testing.md#nemo-service-qualification).

### GPU profile names

The bundled DGX Spark model-server profile is now `spark_128G` (previously
`spark`) to identify its 128 GB unified-memory requirement. Replace explicit
`--gpu-profile spark` arguments with `--gpu-profile spark_128G` and update
references to `model-servers/yaml/spark.yaml` to
`model-servers/yaml/spark_128G.yaml`. Automatic GPU detection selects the new
name. The bundled profile does not support 64 GB configurations.

The Blackwell profile is now `blackwell_96G` (previously `96G_blackwell`).
Replace `--gpu-profile 96G_blackwell` with `--gpu-profile blackwell_96G` and
rename references to `model-servers/yaml/96G_blackwell.yaml` to
`model-servers/yaml/blackwell_96G.yaml`. Automatic GPU detection selects the
new name. Model settings are unchanged for both profiles.

### NVIDIA vLLM container

Docker-mode model services now default to `nvcr.io/nvidia/vllm:26.11-py3`
(CUDA 13.5, NVIDIA vLLM 0.33.0). Stop the running model stack before updating
and restart it to use the new image. Verify host driver compatibility and
qualify your GPU and model workload. Explicit `vllm_image` overrides remain
in effect. Pip-mode environments now pin upstream vLLM 0.33.0 with Torch
2.14.0; refresh their environments and qualify them separately from the
NVIDIA container.
Refer to {doc}`/components/ai-services` for image metadata and configuration.

For Cosmos3 on SM12, the automatic Triton selection applies only when
`vllm_image` exactly matches the default tag. A pinned 26.10 image or a tag
with an appended digest does not receive that selection. To retain both
Triton settings for those image references, set:

```yaml
attention_backend: TRITON_ATTN
mm_encoder_attn_backend: TRITON_ATTN
```

### LLM request defaults

`OpenAICompatLLM` now applies `adapter.default_extras` only when a call omits
an optional value. Explicit `max_tokens`, `temperature`, tools and output
constraints override the corresponding defaults. The selected model, caller
messages and method's streaming mode cannot be replaced by extras. If a
profile previously relied on extras overriding those values, move that choice
into the call instead. Constraints supplied through extras are validated
against endpoint capabilities before transport. `OpenAICompatVLM` wraps the
same client, so VLM profile extras follow the same rules.

### Restart Pocket TTS before upgrading

The Pocket TTS launcher now reuses a listener only when `/health` identifies
`service: pocket_tts_server`. A running `v0.4.0-beta` server returns only
`status: ok`, so the updated launcher rejects it and reports that the port is
already in use.

Before updating, stop the model stack with the old checkout's sample command
and the GPU profile used to start it. For example, from
`agent-samples/conversation-example/`:

```bash
uv run --project model-servers conversation_example_model_servers --stop
```

For a standalone deployment, stop Pocket TTS through the supervisor that
started it. Update the checkout and refresh the service environment.

Pocket TTS 4.0.1 uses new model weights, tokenizer, and voice embedding
revisions. A cache prepared for `v0.4.0-beta` or Pocket TTS 3.1.0 does not
contain these artifacts, so an offline restart with only that cache fails.
Before restarting offline, start Pocket TTS 4.0.1 once with network access and
`HF_HUB_OFFLINE` unset, using the deployment's `model_cache` configuration
and any Hugging Face cache environment overrides. Wait until the service is
ready, then stop it before restoring offline mode.
Alternatively, pre-stage the pinned model weights, tokenizer, and voice
embedding in the deployment's Hugging Face cache, preserving its directory
layout. Either the gated weights or the ungated fallback weights suffice;
the tokenizer and voice embedding are required in both cases. Refer to
[Pocket TTS model and voice notices](https://github.com/NVIDIA/xr-ai/blob/main/THIRD_PARTY_NOTICES.md#pocket-tts-model-and-voice)
for the default English artifact revisions.

Restart the model stack before workers. Refer to
{doc}`/guides/customizing-model-servers` for model startup and shutdown.

## Earlier releases

(changes-since-v0-3-0-beta)=
Refer to {doc}`migration-history/v0.3.0-beta-to-v0.4.0-beta` for the
completed `v0.3.0-beta` to `v0.4.0-beta` transition.

Refer to {doc}`migration-history` for completed guides.

(swift-microphone-cleanup-errors)=
Refer to [Swift microphone cleanup errors](
migration-history/through-v0.3.0-beta.md#swift-microphone-cleanup-errors).

(streamkit-image-capture-dependencies)=
Refer to [StreamKit image-capture dependencies](
migration-history/through-v0.3.0-beta.md#streamkit-image-capture-dependencies).

(deviceiohub-rename)=
Refer to [DeviceIOHub rename](
migration-history/through-v0.3.0-beta.md#deviceiohub-rename).

(shared-model-server-sample-location)=
Refer to [Shared model-server sample location](
migration-history/through-v0.3.0-beta.md#shared-model-server-sample-location).

(local-speech-service)=
Refer to [Local speech service](
migration-history/through-v0.3.0-beta.md#local-speech-service).

(removed-sdk-compatibility-surfaces)=
Refer to [Removed SDK compatibility surfaces](
migration-history/through-v0.3.0-beta.md#removed-sdk-compatibility-surfaces).

<a id="consumer-model-readiness"></a>
For current worker startup and model availability requirements, refer to
{ref}`consumer-model-readiness`.

(clef-image-input-migration)=
(clef-image-decision-inputs)=
(clef-model-cache-configuration)=
For Clef updates between development checkouts, refer to
{ref}`clef-service-updates`. For image inputs and model cache configuration,
refer to {doc}`clef-flash`.

(routed-agents-publish-their-own-output)=
For routing and conversation output contracts, refer to
[the routing contract](agent-sdk-routing.md#response-progress-and-routing-context)
and {doc}`agent-sdk-conversation`.

(simple-vlm-example-deprecation)=
Refer to [Simple VLM example deprecation](
migration-history/v0.3.0-beta-to-v0.4.0-beta.md#simple-vlm-example-deprecation).

(vllm-0-31-security-update)=
Refer to [vLLM 0.31 security update](
migration-history/v0.3.0-beta-to-v0.4.0-beta.md#vllm-031-security-update).

(interaction-messages-move-to-xr-ai-interaction)=
Refer to [Interaction messages move to xr-ai-interaction](
migration-history/v0.3.0-beta-to-v0.4.0-beta.md#interaction-messages-move-to-xr-ai-interaction).

(coding-agent-setup-skill-rename)=
Refer to [Coding-agent setup skill rename](
migration-history/v0.3.0-beta-to-v0.4.0-beta.md#coding-agent-setup-skill-rename).

(dependency-refresh-and-native-tool-callback-exceptions)=
Refer to [Dependency refresh and native tool callback exceptions](
migration-history/v0.3.0-beta-to-v0.4.0-beta.md#dependency-refresh-and-native-tool-callback-exceptions).

(voice-output-declares-reply-or-update)=
Refer to [Voice output declares reply or update](
migration-history/v0.3.0-beta-to-v0.4.0-beta.md#voice-output-declares-reply-or-update).

(persistent-services-after-startup-failure)=
Refer to [Persistent services after startup failure](
migration-history/v0.3.0-beta-to-v0.4.0-beta.md#persistent-services-after-startup-failure).

(nemotron-3-embedding-model)=
Refer to [Nemotron 3 embedding model](
migration-history/v0.3.0-beta-to-v0.4.0-beta.md#nemotron-3-embedding-model).

(embedding-service-identity-migration)=
(embedding-sdk-identity-and-rag-cache-contract)=
Refer to [Embedding SDK identity and RAG cache contract](
migration-history/v0.3.0-beta-to-v0.4.0-beta.md#embedding-sdk-identity-and-rag-cache-contract).

(shared-accepted-query-display)=
Refer to [Shared accepted-query display](
migration-history/v0.3.0-beta-to-v0.4.0-beta.md#shared-accepted-query-display).

(session-recording-flag)=
Refer to [Session recording flag](
migration-history/v0.3.0-beta-to-v0.4.0-beta.md#session-recording-flag).

(voice-sample-conversation-defaults)=
(explicit-voice-interaction-modes)=
Refer to [Explicit voice interaction modes](
migration-history/v0.3.0-beta-to-v0.4.0-beta.md#explicit-voice-interaction-modes).

(single-llm-entry-in-model-profiles)=
Refer to [Single LLM entry in model profiles](
migration-history/v0.3.0-beta-to-v0.4.0-beta.md#single-llm-entry-in-model-profiles).

(selected-model-server-cleanup)=
(local-model-server-cli)=
(sample-local-model-server-launchers)=
Refer to [Sample-local model-server launchers](
migration-history/v0.3.0-beta-to-v0.4.0-beta.md#sample-local-model-server-launchers).

(standalone-model-server-defaults)=
Refer to [Standalone model-server defaults](
migration-history/v0.3.0-beta-to-v0.4.0-beta.md#standalone-model-server-defaults).

(batch-stt-migration)=
(shared-model-stack-speaker-filtering)=
Refer to [Shared model-stack speaker filtering](
migration-history/v0.3.0-beta-to-v0.4.0-beta.md#shared-model-stack-speaker-filtering).

(native-nim-endpoint-profiles)=
Refer to [Native NIM endpoint profiles](
migration-history/v0.3.0-beta-to-v0.4.0-beta.md#native-nim-endpoint-profiles).

(livekit-sample-credentials)=
Refer to [LiveKit sample credentials](
migration-history/v0.3.0-beta-to-v0.4.0-beta.md#livekit-sample-credentials).

(launcher-failure-exit-statuses)=
Refer to [Launcher failure exit statuses](
migration-history/v0.3.0-beta-to-v0.4.0-beta.md#launcher-failure-exit-statuses).

(model-reasoning-control)=
Refer to [Model reasoning control](
migration-history/v0.3.0-beta-to-v0.4.0-beta.md#model-reasoning-control).

(llama-nemotron-llm-removed)=
Refer to [Llama Nemotron LLM removed](
migration-history/v0.3.0-beta-to-v0.4.0-beta.md#llama-nemotron-llm-removed).

(operator-visible-runtime-changes)=
Refer to [Operator-visible runtime changes](
migration-history/v0.3.0-beta-to-v0.4.0-beta.md#operator-visible-runtime-changes).
