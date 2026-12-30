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

## Model credentials

Use the Bash commands below in the terminal that starts the process needing
the credential. Run the input command on its own, paste the secret at the
hidden prompt and press Enter. This keeps the value out of shell history.
Leave shell tracing off. In CI, inject the value as a secret environment
variable instead.

Exports apply to this shell and its child processes. Repeat the setup in a
new terminal if needed. The checks below confirm that a child process can
see a nonempty value. They do not validate permissions.

`run_stack` calls `load_credentials()` before spawning child processes. If
`HF_TOKEN` is unset or empty, the launcher reads the existing Hugging Face
login from `~/.cache/huggingface/token`. Child processes inherit the resulting
environment. The launcher never prompts for or saves tokens.

(model-hf-token)=
## Hugging Face token (`HF_TOKEN`)

The sample model launchers check for a token before starting services.
Unauthenticated downloads can stall on large checkpoints, so a missing token
stops startup immediately.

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
