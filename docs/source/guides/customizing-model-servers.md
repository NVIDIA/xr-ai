<!--
  SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
  SPDX-License-Identifier: Apache-2.0
-->

# Customizing model servers

## Overview

Change a sample's model selection, GPU placement, or inference endpoints to
suit your application and hardware. Keep the model-server settings and worker
profile aligned, and stop the relevant services before applying deployment
changes.

## Existing services

Each agent sample has a `model-servers/` convenience launcher that starts
its required local inference servers and monitors them in the foreground.
A port or Docker container name already in use causes startup to fail.
Stop the existing service through its own launcher or ask its operator to
release the address before retrying.

Applications can also use compatible services launched individually or
independently operated endpoints. Refer to {doc}`deploying-with-nim` for
external NIM endpoints.

## Required local servers

| Sample | Servers |
|---|---|
| Conversation example | Speaker ASR, Pocket TTS, Nemotron Omni, Cosmos VLM, Clef router |
| Simple VLM (legacy) | speaker ASR, Pocket TTS, Cosmos VLM |
| Lab instrument monitoring | Speaker ASR, TTS, Nemotron Omni, Cosmos VLM |
| Tea making | Speaker ASR, TTS, Nemotron Omni, Clef router, Nemotron embedding |
| XR render demo | Speaker ASR, TTS, Nemotron Omni, Cosmos VLM |
| Procedure capture and guide | Batch STT, Pocket TTS, Nemotron Omni, Cosmos VLM |

The conversation example uses Omni for language and Clef for turn routing.
Tea making uses Omni for both language and vision; its RAG service needs
embeddings. XR rendering uses one Omni server for its LLM roles and does not
need embeddings. The application runs its agent inline and manages its own
Hub, RAG, scene, or other capability executables. The model launcher owns
only the inference services it starts.

The conversation example, Simple VLM, lab monitoring, tea making, and XR render
workers require speaker ASR on port 8102. They do not contain a batch-STT model
role or automatically fall back to the batch server on 8103. Procedure capture
and guide uses batch STT on port 8103 with speaker selection disabled.
For explicit batch speech, replace the speaker process with a
`stt_server` command. Replace the speaker section with a `stt_server` section
in each hardware profile, add the existing batch adapter under `models.stt` in the worker profile, and disable
`speaker.enabled` in the selected voice-gate YAML. To use automatic selection,
retain both servers and a real batch client. Refer to
{doc}`/reference/agent-sdk-voice` for backend policy.

## Start, develop, and stop

Use the Conversation sample to run the model stack and agent in separate
terminals. Configure `HF_TOKEN` first. Refer to
{doc}`/getting_started/credentials`. Follow the host setup in the {doc}`quickstart </getting_started/quickstart>`.
From the repository root, start the model stack in the first terminal.

```bash
cd agent-samples/conversation-example/model-servers
uv run python main.py
```

`uv` prepares separate Python environments for the launcher
and its selected services. The services download missing weights. The sample selects a bundled profile for the
detected GPU. To choose a profile explicitly, pass `--gpu-profile NAME` with the
profile filename without its `.yaml` suffix.
Refer to {doc}`/reference/command-line` for each sample's command.

Wait for the launcher to report that every process is ready. Keep it running,
then start the agent in a second terminal.

```bash
cd agent-samples/conversation-example
uv run python main.py
```

Restart the agent as needed while the first terminal keeps the models loaded.
When finished, press Ctrl+C in the agent terminal and then in the model
terminal. A supervisor can send SIGTERM to the model launcher instead.

If a service fails or the launch is interrupted, the launcher shuts down
every service it started, including services that already signaled readiness.
Fix the reported error and rerun the model command. The downloaded weight
cache remains available. For shutdown limits, refer to
{ref}`model-server-lifecycle`.

Keep credentials in the environment and review logs before sharing them.

## Switch samples or update the checkout

1. Stop the agent, then stop its foreground model launcher.
2. Switch samples, update the checkout, or edit the server configuration.
3. Start the destination model launcher, wait for readiness, and start the
   agent in a second terminal.

Samples commonly use the same ports and Docker container names. Run one
local sample model stack at a time unless you configure distinct resources.
When upgrading from a checkout that kept services running after the model
launcher returned, use the old checkout's stop command before updating.
Refer to {ref}`foreground-model-server-migration`.

## Select services in your application

Install the executables your application needs. A service can live in a
separate virtual environment, particularly when model runtimes require
different versions of PyTorch. Pass the absolute executable path to select
that environment. For built-in services, use the matching path function,
such as `xr_ai_services.vlm_server()`, in a checkout or bundle that contains
the executable. The launcher never searches `PATH`. Run
`services/vlm-server/bin/vlm_server --help` from the root to prepare just
that service and inspect its options. The launcher starts
commands directly and waits for readiness in the order you declare.

```python
import asyncio
from pathlib import Path

from xr_ai_launcher import Process, run_stack


async def start_models(profiles: Path, profile: str) -> None:
    folder = profiles / profile
    processes = [
        Process("vision", "/opt/vision/bin/vlm_server", config=folder / "vision.yaml"),
        Process("depth", ("/opt/depth/bin/serve-depth", "--device", "cuda"), config=folder / "depth.yaml"),
    ]
    async with run_stack(processes):
        await asyncio.Future()
```

Call this coroutine from a foreground entry point that handles SIGINT and
SIGTERM. Pass an absolute profiles directory owned by the application. Here
`serve-depth` is an application-supplied executable. It accepts
`--config <file>` and `--ready-file <path>`, creates the ready file once it
can serve requests and stays in the foreground. It must stop its own workers
and containers on shutdown or failed initialization. Leave externally
managed endpoints out of this list. Refer to
{doc}`/components/launcher-and-process-model` for the lifecycle contract.

## Configure the model services

Each sample keeps its profiles in `model-servers/yaml/<profile>.yaml`.
Its `model-servers/main.py` declares the service paths and order. Each
profile section uses the corresponding `Process.name` as its key. The
sample chooses a compact
hardware profile using GPU detection or `--gpu-profile`. For example,
`model-servers/yaml/blackwell_96G.yaml` contains these
settings.

```yaml
speaker_stt:
  cuda_visible_devices: '0'
pocket_tts_server:
  cuda_visible_devices: '0'
vlm_server:
  vllm_backend: docker
  gpu_memory_utilization: 0.23
  kv_cache_memory_bytes: 1610612736
  max_num_seqs: 4
```

The sample writes each nonempty section to a private temporary file. For
example, Cosmos receives only the fields under `vlm_server`. The
section key is omitted from the file. An empty section such as
`clef_server: {}` runs that service without `--config`. Temporary files
remain available until the stack shuts down and are removed when startup
fails or the launcher exits normally.

The launcher inherits `CUDA_VISIBLE_DEVICES` unchanged. Configure device
placement through service settings such as `cuda_visible_devices` where
supported. The generic launcher passes the path through to the command. Each
built-in model service owns its packaged defaults, standalone fallback
settings, and validation. For a mapping such as
`hf_overrides`, supply the whole mapping you want. A different model may
require a different architecture override. The sample resolves an explicit
relative `model_cache` beside the hardware profile before writing the
temporary file, so its location is independent of the temporary directory.

Customer applications can use separate files as in the Python example above,
or choose their own profile format. A custom service decides how to read,
combine and validate its settings. Keep credentials outside the profile.

For a different workload, adjust placement, memory and concurrency in your
application configuration. Check `cuda_visible_devices`, `gpu_memory_utilization`, explicit KV cache
budgets and maximum context lengths against the **combined** memory footprint.
Allow headroom for graphics on XR deployments. Validate a cold start on the
target hardware. Keep workers' adapters and endpoints in `yaml/models.json`
aligned with model identifiers and ports. Stop the old launchers before
changing hardware profiles, ports or container names.

## Launch a service individually

```bash
vlm_server
# Or apply deployment-specific settings over the service defaults.
vlm_server --config /etc/my-app/vision.yaml
```

Each installed model service supplies its own `default.yaml`. With no
`--config`, the four vLLM services use their packaged Docker defaults. An
explicit YAML file that omits `vllm_backend` selects pip. Explicit files
retain each service's standalone fallback settings for omitted fields. For example, a file containing just
`port: 8190` changes the port and selects pip. To change the port while keeping
Docker, use:

```yaml
port: 8190
vllm_backend: docker
```

The shipped sample profiles select Docker explicitly in their vLLM sections.
A standalone memory budget may need adjustment when running multiple models
on one GPU.
A relative `model_cache` resolves beside the supplied file. If an explicit
file omits `model_cache`, the standalone fallback is `../../models` relative
to that file's directory. Clef follows a configuration symlink to its target
before resolving relative caches. With no `--config`, installed wheels use
`~/.cache/xr-ai/models` and editable source installs share the checkout's
`models/` directory. Shipped profiles set their shared cache and workload
settings explicitly so standalone fallback settings do not change the sample.

(rag-embedding-health)=
## RAG embedding health

Tea making's RAG service reads the `embedding` role from the same
`yaml/models.local.json` profile as its worker. It calls embedding `health()`
before indexing and while reporting readiness. Preserve its health settings
when changing the endpoint.

For a hosted provider without a health route, set `readiness: none` in the
embedding role's `endpoint`. Otherwise use `readiness: health` and the
provider's `health_path`. Omitting these settings probes `/health`, which can
prevent RAG startup when that route is absent.

`readiness: none` disables only the health probe. The OpenAI-compatible
embedding adapter still requires a successful `GET /v1/models` for model
identity discovery during indexing, using the embedding role's credentials.
HTTP errors (including 401 and 404), transport failures, and invalid metadata
abort startup; fix the endpoint or its access settings before retrying. A
successful response with no matching backing `root` permits indexing without
persistent caching, so documents are re-embedded on every startup. `cache_key`
does not override missing metadata. Refer to
{ref}`v030-to-v040-embedding-service-identity-migration`
for the identity contract and {doc}`deploying-with-nim` for native Riva speech
and NIM configuration.
