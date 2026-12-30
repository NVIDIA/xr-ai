<!--
  SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
  SPDX-License-Identifier: Apache-2.0
-->

# Credentials

## Overview

Configure credentials for model downloads, inference services, and LiveKit
connections. The required credentials depend on the models and deployment you
use; the sections below describe their sources and precedence.

## LiveKit credentials

DeviceIOHub generates a random LiveKit API key and secret at startup when neither
environment credential is set and both YAML values are missing or blank.
Shipped hub YAML files leave both fields blank,
so samples run without credential setup or a LiveKit account. The generated
pair configures the local LiveKit server and token endpoint and changes on
each restart. Clients use the connection token supplied by DeviceIOHub.

For a fixed pair, set `LIVEKIT_API_KEY` and `LIVEKIT_API_SECRET` in the launch
environment, or supply `api_key` and `api_secret` in a private
`device_io_hub.yaml`. If either environment variable is set, both must contain
non-blank values; the environment pair replaces the YAML pair together. Partial
pairs fail at startup, and blank environment values do not trigger credential
generation. Never commit credentials.

## Model credentials

Set model credentials in the environment before starting a stack.
`run_stack` calls `load_credentials()` before spawning child processes. If
`HF_TOKEN` is unset or empty, the launcher reads the existing Hugging Face
login from `~/.cache/huggingface/token`. Child processes inherit the resulting
environment. The launcher never prompts for or saves tokens.

## HuggingFace token (`HF_TOKEN`)

**Required by default** for the launchers that download model checkpoints
(the sample-local model-server commands). The default models are public, but
unauthenticated Hub downloads are rate-limited to the point of **stalling
indefinitely** on multi-GB checkpoints (no error, no progress output), so the
orchestrators refuse to start without a token rather than hang silently on
first launch. A token is also required outright for:

- **Gated models** — any model whose HuggingFace page requires accepting a
  license or requesting access (plus license acceptance on your account).

Pocket TTS first attempts to load voice-cloning weights from the gated
[`kyutai/pocket-tts`](https://huggingface.co/kyutai/pocket-tts) model. If access
is unavailable, the upstream package automatically loads its ungated
no-voice-cloning weights; the checked-in predefined voice works with either
variant. Review the current acceptable-use terms before accepting gated access.
The terms and artifact revisions reviewed for this release are recorded in
the repository's
[`THIRD_PARTY_NOTICES.md`](https://github.com/NVIDIA/xr-ai/blob/main/THIRD_PARTY_NOTICES.md).

Get a token at <https://huggingface.co/settings/tokens>. Set `HF_TOKEN` in
your launch environment or use `huggingface-cli login` before starting a
local model stack.

## NGC API key (`NGC_API_KEY`)

**Used for restricted `nvcr.io` image pulls and hosted NVIDIA inference.** It
authenticates those container pulls and hosted NVIDIA NIM inference
endpoints — a models JSON entry with `api_key_env: NGC_API_KEY` sends
it as the `Authorization: Bearer` token (refer to
{doc}`AI services — hosting models on NVIDIA NIM </components/ai-services>`).

Deploying self-hosted NIMs requires credentials in the operator's deployment
environment. Agents connecting to those endpoints need only their inference
credentials. Configure each role's `endpoint.api_key_env` with the environment
variable accepted by its gateway; it need not be `NGC_API_KEY`. Refer to
{doc}`/guides/deploying-with-nim`.
Get a key at <https://ngc.nvidia.com/setup/api-key>, then export it:

```bash
export NGC_API_KEY=nvapi-xxx
```

## How a token is resolved

`warn_if_missing(...)` loads available credentials, warns about any missing
values and continues. `require_credentials(...)` exits non-zero if a required
token is absent. Local model-stack launchers require `HF_TOKEN`.

`require_credentials("HF_TOKEN")` also asks the Hub whether the resolved token
is valid and exits with an explanatory error if the Hub answers HTTP 401. An
invalid token otherwise fails silently: downloads proceed unauthenticated and
only the Hub warns about it. Because the environment takes priority, a stale
exported `HF_TOKEN` can override a valid Hugging Face login. Update the
variable or unset it to use the login. The launcher reports the login token
as valid only after the Hub confirms it.

If the Hub is unreachable (timeout, network error) or answers anything other
than 401 or success, validation is inconclusive and startup continues. The check
is also skipped when `HF_HUB_OFFLINE=1` is set. That is the standard
[Hugging Face setting](https://huggingface.co/docs/huggingface_hub/package_reference/environment_variables#hfhuboffline)
for making no Hub requests, so cached-model launches stay fully offline.
