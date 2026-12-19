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

### Standalone LiveKit service

Before updating, stop the old sample or hub so it releases its LiveKit container
and signaling port. Stock sample commands start LiveKit automatically. The
standalone service generates its own signing credentials and issues participant
tokens on TCP 7883. Stock samples use HTTPS port 8080 for the page, client
tokens and signaling. For independent endpoints, follow the
{ref}`configured LiveKit server <configured-livekit-server>` setup. Start the
external services first, set their launch modes to `reuse` in
{ref}`services.toml <sample-service-configuration>`, and pass `--hub-config` for
the hub YAML. The sample starts services using their own defaults. To customize
LiveKit started by the sample, set `livekit.config` to a LiveKit YAML. The
sample starts only when that configuration's `room_name` matches the hub YAML's
`room_name` and the hub's `lk_internal_url` and `lk_token_url` point to that
LiveKit on loopback. Copied orchestrators declare LiveKit before the hub and the
web frontend last, and pass their processes through `configure_sample_services`
to read `services.toml`.

Move `lk_port_ws`, `lk_port_tcp`, `lk_port_udp`, `lk_use_external_ip` and
`lk_skip_external_ip_validation` to the LiveKit server configuration. Remove
`api_key`, `api_secret`, `LIVEKIT_API_KEY` and `LIVEKIT_API_SECRET` from the hub
configuration and environment. Put the pair in the issuer or the bundled
service's private `credentials_file`. Replace SDK calls to `make_client_token`
with issuer requests and omit those credential arguments from
`LiveKitConnectorConfig`. Without `lk_token_url`, the hub requests its own token
from `http://127.0.0.1:7883/token` using the same GET request format as the
clients. Stock samples use HTTPS on that port with the prepared development
certificate. Upgrade a separately running hub along with the bundled issuer. See
{ref}`existing-livekit-server` for the issuer contract.

DeviceIOHub can still serve a page, public connection settings and the
development CA when requested in a deployment's hub YAML. Stock samples use the
web frontend for those assets. The hub no longer serves `/rtc`, `/rtc/validate`,
`/rtc/v1/validate` or `/token`. Remove `enable_token_server`,
`token_server_host`, `token_server_port`, `token_server_url` and `browser_dir`
from hub YAML and Python calls to `LiveKitConnectorConfig`. The hub rejects YAML
with any of these keys, and Python raises `TypeError` for the retired arguments.
Use `web_client_dir` for browser assets and replace old hub URLs with reachable
LiveKit and issuer addresses. A stock sample automatically provides the public
routes on port 8080. The C++ sample can use `--secure --port 8080` with a
pre-issued JWT.

Web and WebXR load endpoints from `connection-config.json`. The stock sample
uses one HTTPS origin on 8080 for the page, tokens, and signaling. The old TCP
48322 WebXR proxy rule can be removed for this stock path. Native CloudXR still
uses its own ports. A separately hosted page needs a token issuer that allows
its origin, such as the standalone LiveKit HTTPS service on 7883. Use `host`,
`port`, `web_client_dir` and `client_defaults` in the frontend YAML to change
the public listener, files and prefilled endpoints. Set WebXR's `cloudXRPort` to
the public port that serves the WebXR WebSocket route.

On Android, iOS, and visionOS, enter the full LiveKit and token URLs for the
deployment. At `192.168.1.100`, a stock sample uses
`wss://192.168.1.100:8080` for LiveKit, `https://192.168.1.100:8080` for
**Hub URL**, and `https://192.168.1.100:8080/token` for **Token URL**. A pasted
JWT can replace the token URL.

On Apple, an upgrade from legacy Host and Port settings retains the Hub URL
and fills any unset LiveKit and token URLs from that address. For a custom
deployment, update the resulting endpoints as needed.

Stock sample web settings now live in the frontend YAML. Move
`web_server_extra_sans` to `extra_sans`, and replace `web_server_tls: false` in
the stock hub YAML with `development_tls: false` in the frontend YAML. For your
own frontend certificate, set `cert_file` and `key_file` and turn off
`development_tls`. Paths resolve relative to the frontend YAML. A launch that
starts the web frontend, including one with `--hub-config`, stops if the
disabled hub web server still has those web settings. Set
`web-frontend.launch_mode = "reuse"` in the sample's `services.toml` when the
deployment serves the page. Set the browser endpoints under `client_defaults` to
match the deployment. For a custom hub that serves the page, set the hub's
`web_client_livekit_url`, `web_client_token_url` and `web_client_cloudxr_port`
as needed. See {ref}`tls-for-the-web-client` for token and certificate options.

StreamKit's host-only secure configuration uses port 8080 in JavaScript,
Swift, and Kotlin. Set an explicit port or complete signaling URL when
connecting to another endpoint. In JavaScript, keep `secure: false` for
existing plaintext configurations; the plaintext default port is 7880.

Native token URLs require HTTPS and platform certificate trust, including on
loopback. Exhaustive Swift `StreamError` switches need cases for
`invalidLiveKitURL` and `invalidTokenURL`. The `tokenFetchFailed` case carries
optional HTTP status or network error detail. Patterns that bind its URL must
also match the detail. Kotlin `when` expressions on `StreamError` need
`InvalidLiveKitURL` and `InvalidTokenURL` cases.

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
