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

When a sample starts its own LiveKit server, it passes the same credential pair
to LiveKit and DeviceIOHub. To use your own private pair for automatic startup,
set both `LIVEKIT_API_KEY` and `LIVEKIT_API_SECRET` together. When both
variables are unset, the launcher generates a fresh pair for that run.

To use the public development pair, start LiveKit from the repository root
without credential environment overrides.

```bash
uv run --project services/livekit-server livekit_server --dev
```

In the sample environment, set `LIVEKIT_API_KEY` to `devkey` and
`LIVEKIT_API_SECRET` to `secret`. This pair limits hub web and token access to
loopback. Some PyJWT versions emit a short-key warning when signing with it.

For a server you started separately, provide its credentials to the hub. Set
`LIVEKIT_API_KEY` and `LIVEKIT_API_SECRET` in the hub's environment, or put
`api_key` and `api_secret` in a private `device_io_hub.yaml` and pass it to the
sample with `--hub-config`. Supply both variables if you use the environment.
The environment pair takes precedence over the YAML pair.

The bundled {ref}`standalone LiveKit service <start-livekit-server>` accepts the
same environment variables or a private `livekit_server.yaml`. Outside its
explicit `--dev` mode, it requires an API key and a secret. Use a secret
of at least 32 characters and keep credentials out of version control.

Clients obtain room-scoped join tokens from the hub's `/token` endpoint or from
their LiveKit deployment's token service.

## Model credentials

Tokens are cached in `~/.config/xr-ai/credentials.json` — outside any
project directory. Values already in `os.environ`
always take
priority (useful in CI or when you want to override the cache).

`run_stack` always calls `load_credentials()` before spawning child processes,
so any token saved in the credentials file, exported in the environment, or
stored by `huggingface-cli login` is injected into **every** subprocess in the
stack automatically — no per-sample wiring needed.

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

The samples **do not prompt** for it. If `HF_TOKEN` is not set, the
orchestrator prints an actionable error and exits. Configure a token before
starting a local model stack. Provide the token any one of these ways; all are picked up
automatically:

```bash
# 1. Environment variable (highest priority; good for CI and one-off overrides)
export HF_TOKEN=hf_xxx

# 2. huggingface-cli login (writes ~/.cache/huggingface/token)
huggingface-cli login

# 3. From the repository root, save it once for all samples (written to
#    ~/.config/xr-ai/credentials.json and ~/.cache/huggingface/token)
uv run --project utils/xr-ai-launcher python -c \
  "from xr_ai_launcher import ensure_credentials; ensure_credentials('HF_TOKEN')"
```

Get a token at <https://huggingface.co/settings/tokens>. A token entered through
`ensure_credentials` is also written to `~/.cache/huggingface/token` — the
standard location `huggingface_hub` checks — so child processes (e.g. `vlm-server`) find it even
when env-var inheritance is incomplete, and an existing `huggingface-cli login`
is reused without any further setup.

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

To save it in the launcher credential store instead, run the interactive helper
explicitly:

```bash
uv run --project utils/xr-ai-launcher python -c \
  "from xr_ai_launcher import ensure_credentials; ensure_credentials('NGC_API_KEY')"
```

## How a token is resolved

`load_credentials()`, `require_credentials()`, and `ensure_credentials()`
resolve existing values in this priority order, highest first:

1. Already set in `os.environ`
2. Saved in `~/.config/xr-ai/credentials.json`
3. Stored in `~/.cache/huggingface/token` (`HF_TOKEN` only)

`ensure_credentials(...)` adds an interactive fourth step: it prompts for any
missing value and saves it for future runs. Samples and their model-server launchers do not
call this helper.

`warn_if_missing(...)` runs steps 1–3 and, if the token is still absent, prints
an actionable notice and continues **without prompting**.
`require_credentials(...)` runs the same steps but exits non-zero when the
token is absent. Local model-stack launchers require `HF_TOKEN`.

`require_credentials("HF_TOKEN")` also asks the Hub whether the resolved token
is valid and exits with an explanatory error if the Hub answers HTTP 401. An
invalid token otherwise fails silently: downloads proceed unauthenticated and
only the Hub warns about it. Because the environment takes priority, a stale
exported `HF_TOKEN` shadows a valid saved token. The saved
`~/.config/xr-ai/credentials.json` token in turn outranks the
`huggingface-cli login` token, so a stale entry there also needs updating or
removing; unsetting `HF_TOKEN` alone is not enough. The error only calls a
lower-priority token valid if the Hub confirmed it; if that check fails too, it
says the token's validity is unknown.

If the Hub is unreachable (timeout, network error) or answers anything other
than 401 or success, validation is inconclusive and startup continues. The check
is also skipped when `HF_HUB_OFFLINE=1` is set. That is the standard
[Hugging Face setting](https://huggingface.co/docs/huggingface_hub/package_reference/environment_variables#hfhuboffline)
for making no Hub requests, so cached-model launches stay fully offline.

## Managing saved tokens

```bash
# View saved tokens
cat ~/.config/xr-ai/credentials.json

# Remove a token
python3 -c "
import json, pathlib
p = pathlib.Path.home() / '.config/xr-ai/credentials.json'
d = json.loads(p.read_text()); d.pop('HF_TOKEN', None); p.write_text(json.dumps(d, indent=2))
"
```

Removing `HF_TOKEN` from the launcher store does not remove a token saved by
Hugging Face login. Remove `~/.cache/huggingface/token` as well if you want to
disable that fallback, and unset `HF_TOKEN` in the launch environment.
