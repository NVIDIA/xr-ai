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
| `yaml/tea_making_sample.yaml` | Selected configuration files, observation cadence, VAD, timeouts, artifacts, and event viewer |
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

Configure model credentials, then start the local models in
`agent-samples/tea-making-sample/model-servers/`. Each service prepares its own environment with `uv`.

```bash
uv run python main.py
```

Wait for readiness and leave the launcher running. In a second terminal,
start the app in `agent-samples/tea-making-sample/`.

```bash
uv run python main.py
```

To record a demo session, use:

```bash
uv run python main.py --session-recording
```

Refer to the [session recording guide](https://nvidia.github.io/xr-ai/latest/reference/tea-making-sample.html#opt-in-session-capture)
for output and encoding requirements.

To make the unauthenticated event viewer reachable from a trusted private
network, use this alternative sample command:

```bash
uv run python main.py --expose-web-events
```

Open the authenticated web-client URL printed by DeviceIOHub, accept the
development certificate on first use, allow microphone and camera access, and
connect. Say “Start talking to me,” then speak commands without a wake phrase.
Say “Stop talking to me” to close the conversation. The optional event viewer is available at
`http://127.0.0.1:8092` by default, and durable output is written below
`artifacts/`.

Press Ctrl+C in the agent terminal to stop the sample. When finished with the
models, press Ctrl+C in the model terminal.

<!-- Compatibility anchors for headings consolidated into the documentation. -->
<a id="run-it"></a><a id="foreground-behavior"></a>
<a id="foreground-routing-eval"></a><a id="file-outputs"></a>
<a id="configuration"></a><a id="safety"></a>

Refer to the [sample reference](https://nvidia.github.io/xr-ai/latest/reference/tea-making-sample.html)
for architecture, configuration, output contracts, safety, foreground-routing
behavior, evaluation, and adaptation guidance.

Speech benchmark inputs live in [`eval/speech/`](eval/speech/). See
[Measure sample speech performance](https://nvidia.github.io/xr-ai/latest/guides/evaluating-sample-models.html)
for the shared runner.
