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
so local LiveKit needs no manual setup or account. The generated
pair configures the local LiveKit server and token endpoint and changes on
each restart. Clients use the connection token supplied by DeviceIOHub.

For a fixed pair, set `LIVEKIT_API_KEY` and `LIVEKIT_API_SECRET` in the launch
environment, or supply `api_key` and `api_secret` in a private
`device_io_hub.yaml`. If either environment variable is set, both must contain
non-blank values; the environment pair replaces the YAML pair together. Partial
pairs fail at startup, and blank environment values do not trigger credential
generation. Never commit credentials.

<a id="managing-saved-tokens"></a>

## Model credentials

XR AI no longer reads or writes `credentials.json`. If you previously saved
tokens there, export them in the appropriate terminal before starting services.

Use the Bash commands below in the terminal that starts the process needing
the credential. Run the input command on its own, paste the secret at the
hidden prompt and press Enter. This keeps the value out of shell history.
Leave shell tracing off. In CI, inject the value as a secret environment
variable instead.

Exports apply to this shell and its child processes. Repeat the setup in a
new terminal if needed. The checks below confirm that a child process can
see a nonempty value. They do not validate permissions.

`run_stack` and the sample model launchers pass on the launch environment.
They do not look up, validate, prompt for or save credentials.

<a id="huggingface-token-hf-token"></a>

(model-hf-token)=
## Hugging Face token (`HF_TOKEN`)

The services listed in {ref}`starting-model-services-without-network-access`
check their caches first. A cache hit needs no token. With `HF_HUB_OFFLINE=1`,
a missing model produces a cache error without checking credentials.
For an online cache miss, the service requires a Hugging Face token before
starting a potentially long download. The Hub checks access during download.

Export `HF_TOKEN` for first use or when switching models or revisions. Host
services can also use a Hugging Face login at the Hub’s configured token path
(`HF_TOKEN_PATH`, which defaults to `$HF_HOME/token`). Some services set
their own `HF_HOME`, so your usual login may be unavailable.
Docker vLLM does not inherit a host login file. For downloads, export
`HF_TOKEN` or provide the service's `hf_token` setting in a private
configuration. Never commit a token.

1. [Create a Hugging Face token](https://huggingface.co/settings/tokens) with
   read access to the models you need. For gated models, request access or
   accept the license on the model page with the same account.
2. In the terminal where you will start `model-servers/`, enter the token.

   ```bash
   read -rsp 'Hugging Face token: ' HF_TOKEN && export HF_TOKEN
   ```

3. Check the export without printing the token.

   ```bash
   bash -c '[[ -n "$HF_TOKEN" ]] && echo "HF_TOKEN set" || echo "HF_TOKEN missing"'
   ```

4. Start the model launcher in that same terminal. The second terminal for
   the agent does not inherit this export.

Pocket TTS first attempts to load voice-cloning weights from the gated
[`kyutai/pocket-tts`](https://huggingface.co/kyutai/pocket-tts) model. If access
is unavailable, the upstream package automatically loads its ungated
no-voice-cloning weights; the checked-in predefined voice works with either
variant. Review the current acceptable-use terms before accepting gated access.
The terms and artifact revisions reviewed for this release are recorded in
the repository's
[`THIRD_PARTY_NOTICES.md`](https://github.com/NVIDIA/xr-ai/blob/main/THIRD_PARTY_NOTICES.md).

(model-ngc-key)=
## NGC API key (`NGC_API_KEY`)

Set this key only for restricted `nvcr.io` pulls or an inference endpoint
configured with `api_key_env: NGC_API_KEY`. For a container pull, use the model
launcher terminal. For hosted inference, use the terminal starting the agent.

[Create an NGC API key](https://ngc.nvidia.com/setup/api-key) and enter it
in the appropriate terminal.

```bash
read -rsp 'NGC API key: ' NGC_API_KEY && export NGC_API_KEY
```

Check the export without printing the key.

```bash
bash -c '[[ -n "$NGC_API_KEY" ]] && echo "NGC_API_KEY set" || echo "NGC_API_KEY missing"'
```

Self-hosted NIM deployment credentials belong in the operator's environment.
For inference, set the variable named by each role's `endpoint.api_key_env`.
See {doc}`/guides/deploying-with-nim`.

<a id="how-a-token-is-resolved"></a>

## Explicit checks in custom applications

Call `require_credentials(...)` only if your application needs a credential
before startup regardless of the model cache. It exits on missing values.
For `HF_TOKEN`, the helper can read `~/.cache/huggingface/token` with the
default Hub settings. If you set `HF_HOME`, `HF_TOKEN_PATH`, `HF_ENDPOINT`
or `XDG_CACHE_HOME`, export `HF_TOKEN` explicitly for this helper.
It skips validation when `HF_HUB_OFFLINE=1` or `HF_ENDPOINT` is set.
Otherwise, it checks the token with huggingface.co. A 401 stops startup. If the check is inconclusive,
startup continues. Use `warn_if_missing(...)` for optional credentials.
