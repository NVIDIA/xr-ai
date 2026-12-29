<!--
  SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
  SPDX-License-Identifier: Apache-2.0
-->

# Release migration

## Static sample frontend and direct LiveKit signaling

Stock samples serve the Web or WebXR page on HTTPS port 8080. The page
gets its token and signaling defaults from the frontend. The browser and
native clients fetch tokens from the LiveKit service and use its WSS listener
on port 7883. Android and Apple clients should use 7883 for the stock setup,
including when downloading the development CA. Existing clients can enter
that port explicitly. WebRTC media still connects to LiveKit on UDP 7882
or TCP 7881, and the WebXR CloudXR stream still uses its own WSS port 48322.

Sample configurations no longer start the Hub's token and signaling listener
on 8000. Update callers of that listener to the LiveKit service URL. The
stock frontend serves assets and connection defaults without forwarding
signaling or issuing tokens. When deploying your own LiveKit server, point
the Hub at its internal signaling URL and token issuer, and configure the
browser and native clients with the reachable HTTPS and WSS endpoints.

## Overview

Required changes when upgrading from `v0.4.0-beta` to the checked-out version.
`main` is unreleased. Apply the entries relevant to your application's SDK
usage, configuration, clients, and services.

## Changes since v0.4.0-beta

If upgrading from an older release, first apply
{doc}`migration-history/v0.3.0-beta-to-v0.4.0-beta`. Refer to
{doc}`migration-history` for earlier guides and apply them in release order.

### Launcher credentials

The launcher ignores `~/.config/xr-ai/credentials.json` and leaves it
untouched. Export the variables your application needs in its launch
environment. Remove calls to `ensure_credentials(...)`, which was removed
along with interactive token saving. Use `require_credentials(...)` only
for credentials your application always needs at startup.

`run_stack` no longer copies a Hugging Face login into the environment.
The sample model launchers delegate downloads to services. Cached launches
and explicit offline mode skip token checks. For online downloads, export
`HF_TOKEN` in the model-server terminal, especially when using Docker.
See {ref}`model-hf-token` and {ref}`starting-model-services-without-network-access`.

### Shared default model cache

Checkouts and installed model wheels now inherit `model_cache: ~/.cache/xr-ai/models`
from each service's packaged YAML. Before launching, point each service at
an existing `<repo>/models` cache with an explicit absolute `model_cache`
path, or migrate its weights to `~/.cache/xr-ai/models` to avoid downloading
them again. Refer to {ref}`shared-model-cache-migration` for commands.
Custom relative paths still resolve beside the supplying YAML; the sample
helper anchors them beside the original profile before creating temporary
service configurations. Tea's RAG cache and sample artifacts keep their
existing locations.

(foreground-model-server-migration)=
### Foreground model-server launchers

In [v0.4.0-beta](https://nvidia.github.io/xr-ai/v0.4.0-beta/), the sample model
launcher returned after readiness and left model services running. Stop any
such stack **from the old checkout before upgrading**. Use the sample command
and the explicit GPU profile you launched with, if applicable. For example,
from the old `agent-samples/conversation-example/` directory, run the following.

```bash
uv run --project model-servers conversation_example_model_servers --stop
```

If you already upgraded, use the old checkout or have the original deployment
operator stop the old services. The new launcher fails when an old listener
still holds its port or an old Docker container holds its name.

From the new checkout root, run these commands in separate terminals. Wait
for model readiness before starting the agent. Stop the agent and then press
Ctrl+C in the model terminal when finished. A supervisor can also send SIGTERM.

```bash
# First terminal, from the repository root
cd agent-samples/conversation-example/model-servers
uv run --locked python main.py

# Second terminal, from the repository root
cd agent-samples/conversation-example
uv run --locked python main.py
```

`uv run --locked` prepares each project automatically.
Use `import xr_ai_services` and call the matching function, such as
`xr_ai_services.device_io_hub()`, for an executable in the checkout or
installed bundle. Provide absolute paths for separately installed services.
`Process` rejects bare command names. Replace `Process.gpu` with the
service's own GPU setting, such as `cuda_visible_devices` where supported.
The launcher inherits `CUDA_VISIBLE_DEVICES` unchanged.

### Application supervision

The launcher changes `run_stack` from a blocking call to a single async
context manager. Replace `run_stack(processes)` with the following pattern
inside your application's main coroutine.

```python
async with run_stack(processes):
    await run_app()
```

Remove any `health_port` argument or app readiness marker obtained from the
launcher. The samples still accept `--health-port` and expose aggregate
readiness from their own source helper. If your application needs a
readiness endpoint, own it in the app and signal readiness after the stack
enters and application initialization completes. Refer to
{ref}`foreground-stack-health`.

For a Unix CLI, import `run_with_signal_shutdown` from `xr_ai_launcher` and
call `run_with_signal_shutdown(main())` to coordinate Ctrl+C, SIGTERM and
service failures. If you manage your own event loop, use `run_stack`
directly and keep your signal policy. Keep only
service dependencies in `processes`. The service owns cleanup of its
workers and containers. Replace `exit_after_ready` and the `persist`
launch mode with a separate foreground host that waits inside the scope.
A child exit raises `subprocess.CalledProcessError` after sibling cleanup,
including when it exits with zero.

Replace `run_model_stack` with `run_stack` and an ordered list of installed
`Process` commands. Remove the `project` argument. For example, use
`Process("vision", xr_ai_services.vlm_server(), config=profile / "vision.yaml")`.
Use an absolute path for `profile` or supply an explicit configuration base.
Stop the foreground launcher through its supervisor. Custom vLLM wrappers must omit `persistent` when calling
`xr_ai_vllm.serve`.
Standalone services also run in the foreground. Refer to
{doc}`/guides/customizing-model-servers` for configuration and launch examples.

### Source layout for samples

Run the sample's `main.py` from its application project. Its Python
package is now beside the entry point and uses the sample directory name
with underscores, such as `conversation_example/`. Update imports from the
former worker package to that name. Declare application dependencies in the
sample's top-level `pyproject.toml`. Continue starting the model launcher
separately.

Use `yaml/<sample_name>.yaml` for application settings, including
`yaml/procedure_capture_guide.yaml` for Procedure Capture and Guide and
`yaml/tea_making_sample.yaml` for Tea Making. Update scripts and copies of
the sample that reference the previous configuration files. Check
`app.log` for application output.

In saved evaluator commands, replace `--project agent-samples/<sample>/worker`
with `--project agent-samples/<sample>`. For example:

```bash
uv run --locked --project agent-samples/conversation-example \
  python agent-samples/conversation-example/eval/run_decision_eval.py
```

For Procedure Capture Guide, run the validator as
`uv run --locked python -m procedure_capture_guide._validate_guide` from the sample
directory. Saved evaluator commands must also use module names so relative
imports resolve. Keep your existing evaluator arguments after the module name.

```bash
cd agent-samples/procedure-capture-guide
uv run --locked python -m evaluation.capture.evaluate_captions --help
uv run --locked python -m evaluation.guide.evaluate_recorded_packet --help
```

See {doc}`procedure-capture-guide` for complete evaluation commands.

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

### Model-server defaults

Model-server defaults moved from `services/<service>/<entry>.yaml` into
`services/<service>/<package>/default.yaml`. Remove explicit references to
the old files to use the packaged defaults. A supplied mapping such as
`hf_overrides` replaces that whole field. A missing file fails startup.

Partial service YAMLs now inherit omitted settings from the packaged file.
If your custom configuration relied on earlier fallbacks, set those values
explicitly when upgrading.

| Applies to | Inherited setting | To keep the previous behavior |
|---|---|---|
| All nine services | Packaged `~/.cache/xr-ai/models` in checkouts and wheels | `model_cache: ../../models` relative to your YAML |
| All four vLLM services | Docker | `vllm_backend: pip` |
| VLM and embedding | Eager execution | `enforce_eager: false` |
| VLM | Async scheduling, four images and data parallel encoding | `async_scheduling: false`, `max_images_per_prompt: 1`, `mm_encoder_tp_mode: null` |
| Nemotron Omni | 32768 tokens and 64 video frames | `max_model_len: 131072`, `video_num_frames: 256` |
| Pocket TTS | CUDA | `device: auto` |
| Magpie TTS | Packaged revision for the shipped model | `model_revision: null` to unpin |

When a service YAML changes the model, VLM drops the packaged
Cosmos architecture override and Magpie drops the packaged revision. Supply
`hf_overrides` or `model_revision` explicitly if the replacement requires it.

Model service CLIs reject unknown and abbreviated options.

Keep workload overrides in one profile per hardware configuration under
`model-servers/yaml/<profile>.yaml`. Match each section key to the declared
`Process.name`. The bundled samples use names such as `vlm_server`.
The sample passes only that section to the service. An empty section uses
the packaged defaults. Explicit relative `model_cache` values resolve beside
the profile. When omitted, `model_cache` inherits the packaged default
`~/.cache/xr-ai/models` in checkouts and installed wheels. To reuse existing
weights, follow {ref}`shared-model-cache-migration`.

#### Migrating a custom model profile

Start with the shipped profile for your GPU and reapply your changes. If you
maintain a separate profile, rename the old sections and keep your port,
model, GPU placement, memory limits and other explicit settings.

| Old section | New section |
| --- | --- |
| `speaker-stt` | `speaker_stt` |
| `stt` | `stt_server` |
| `tts` | `pocket_tts_server` |
| `omni` | `nemotron_omni_llm_server` |
| `vlm` | `vlm_server` |
| `clef` | `clef_server` |
| `embedding` | `embedding_server` |

For example, a Simple VLM profile that previously specified
`vlm: {port: 8190}` needs only the new service name. The packaged Docker,
scheduling and four-image settings still apply.

```yaml
speaker_stt: {}
pocket_tts_server: {}
vlm_server:
  port: 8190
```

Worker role names are unchanged.
Refer to {doc}`/guides/customizing-model-servers`.

### GPU profile names

The bundled DGX Spark model-server profile is now `spark_128G` (previously
`spark`) to identify its 128 GB unified-memory requirement. Replace explicit
`--gpu-profile spark` arguments with `--gpu-profile spark_128G` and rename the
corresponding profile YAML file. Automatic GPU detection selects the new
name. The bundled profile does not support 64 GB configurations.

The Blackwell profile is now `blackwell_96G` (previously `96G_blackwell`).
Replace `--gpu-profile 96G_blackwell` with `--gpu-profile blackwell_96G` and
rename the corresponding profile YAML file. Automatic GPU detection selects the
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

<a id="restart-pocket-tts-before-upgrading"></a>

### Update Pocket TTS model artifacts

Stop the previous Pocket TTS deployment as described in
{ref}`foreground-model-server-migration` before upgrading.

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
