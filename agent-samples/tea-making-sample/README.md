<!--
  SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
  SPDX-License-Identifier: Apache-2.0
-->

# Tea-making guidance

This sample demonstrates a guided, evidence-aware workflow. A foreground tea
guide answers questions and applies explicit workflow controls, while
independent background agents can record transcripts, watch for visual
changes, and produce periodic video observations.

The workflow keeps state transitions deterministic: the VLM describes the
current view, the observation LLM judges whether that description satisfies the
current step, and guarded commits count any required confirmations. Only an
explicit user command advances the procedure. The sample launches its
application services and reuses STT, Pocket TTS, Nemotron-3 Nano Omni, and
embedding endpoints from the sample's local model stack.

## Configure

Edit the sample-owned files before starting the stack; the launcher reads them
automatically:

| File | Common changes |
|---|---|
| `yaml/tea_making_worker.yaml` | Selected configuration files, observation cadence, VAD, timeouts, artifacts, and event viewer |
| `yaml/workflow.yaml` | Workflow state, steps, evidence rules, tools, and messages |
| `yaml/voice_gate.yaml` | Interaction mode, conversation controls and optional wake phrases |
| `yaml/rag_service.yaml` | Documents, embedding role, cache, chunking, and retrieval threshold |
| `yaml/models.local.json` | Reused model adapters and endpoint addresses |
| `yaml/media_capture.yaml` | Opt-in session recording output, NVENC, audio, captions, and retention |
| `yaml/device_io_hub.yaml` | Room, ports, web client, and network behavior |

For example, accept wake-addressed one-off questions as well as natural
conversations by changing this line in `yaml/voice_gate.yaml`:

```yaml
mode: hybrid
```

Restart the sample after an edit. Refer to the
[sample configuration guide](https://nvidia.github.io/xr-ai/latest/reference/tea-making-sample.html#configuration)
for the workflow and path-resolution rules and to the generated
[configuration reference](https://nvidia.github.io/xr-ai/latest/reference/configuration.html) for
every checked-in field and example value.

## Run

[Start LiveKit](https://nvidia.github.io/xr-ai/latest/getting_started/quickstart.html#start-livekit-server)
before launching the sample. For a local server, run
`uv run --project ../../services/livekit-server livekit_server --dev` from the
sample directory in a separate terminal. The shipped sample config uses the
local dev credentials and serves clients on loopback. For clients on another
machine, follow the
[configured LiveKit server setup](https://nvidia.github.io/xr-ai/latest/getting_started/quickstart.html#configured-livekit-server).
Start the bundled server without `--dev` and use its configured credentials in
the sample launch environment.

Run all commands from `agent-samples/tea-making-sample/`. Start the sample’s local
models first:

```bash
uv run --project model-servers tea_making_sample_model_servers
```

Wait for the launcher to report that all processes are ready and return. Then
start the sample from the same terminal:

```bash
uv sync
uv run tea_making_sample
```

Alternatively, run the source file directly after synchronization:

```bash
uv run main.py
```

To record a demo session, use:

```bash
uv run tea_making_sample --session-recording
```

Refer to the [session recording guide](https://nvidia.github.io/xr-ai/latest/reference/tea-making-sample.html#opt-in-session-capture)
for output and encoding requirements.

To make the unauthenticated event viewer reachable from a trusted private
network, use this alternative sample command:

```bash
uv run tea_making_sample --expose-web-events
```

Open the authenticated web-client URL printed by DeviceIOHub, accept the
development certificate on first use, allow microphone and camera access, and
connect. Say “Start talking to me,” then speak commands without a wake phrase.
Say “Stop talking to me” to close the conversation. The optional event viewer is available at
`http://127.0.0.1:8092` by default, and durable output is written below
`artifacts/`.

The local models remain running after the sample stops. From this directory,
stop them with `uv run --project model-servers tea_making_sample_model_servers --stop`.

<!-- Compatibility anchors for headings consolidated into the documentation. -->
<a id="run-it"></a><a id="foreground-behavior"></a>
<a id="foreground-routing-eval"></a><a id="file-outputs"></a>
<a id="configuration"></a><a id="safety"></a>

Refer to the [sample reference](https://nvidia.github.io/xr-ai/latest/reference/tea-making-sample.html)
for architecture, configuration, output contracts, safety, foreground-routing
behavior, evaluation, and adaptation guidance.
