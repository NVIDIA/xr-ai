<!--
  SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
  SPDX-License-Identifier: Apache-2.0
-->

# Simple VLM example

> **Deprecated:** Use the
> [conversation example](../conversation-example/README.md) as the starting
> point for new voice-and-vision applications. Simple VLM remains available
> for the browser demo and existing integrations. Refer to the
> [Simple VLM reference](https://nvidia.github.io/xr-ai/latest/reference/simple-vlm-example.html)
> for its design and operational details.

This sample is the smallest complete voice-and-vision application in the
repository. A participant can ask a spoken or typed question about the current
camera view. The app uses an existing live video frame when the client is
streaming; otherwise it asks the client to take one picture for that turn. The
response streams to Pocket TTS and to the `vlm.response` data topic.

The sample starts DeviceIOHub and runs its agent inline. It can also launch opt-in
session recording. It reuses speaker ASR, Cosmos3 Nano Reasoner, and Pocket TTS
from the sample's local model stack. Before the agent reports ready, the app sends a
representative image request through the VLM so the first user query does not
pay the multimodal warmup cost.

## Configure

The launcher reads the checked-in configuration automatically. Edit these
files before starting the sample:

| File | Common changes |
|---|---|
| `yaml/simple_vlm_example.yaml` | Frame freshness, VAD sensitivity, idle timeout, or prompt override |
| `yaml/voice_gate.yaml` | Conversation controls, optional wake phrases, listening chime, and follow-up window |
| `yaml/models.json` | Reused model adapters and endpoint addresses |
| `yaml/device_io_hub.yaml` | LiveKit room and endpoint URLs |
| `yaml/livekit_server.yaml` | LiveKit ingress and container settings |
| `yaml/web_frontend.yaml` | Browser assets and connection defaults |
| `yaml/media_capture.yaml` | Opt-in session recording output, NVENC, audio, captions, and retention |

For example, set `mode: hybrid` in `yaml/voice_gate.yaml` to accept
wake-addressed questions while the conversation is closed:

```yaml
mode: hybrid
```

Restart the sample after an edit. If you change a local model server rather
than only its sample endpoint, stop and restart that stack separately. Refer to
the [sample configuration guide](https://nvidia.github.io/xr-ai/latest/reference/simple-vlm-example.html#configuration)
for the edit workflow and to the generated
[configuration reference](https://nvidia.github.io/xr-ai/latest/reference/configuration.html) for
every checked-in field and example value.

## Run

For a coding agent to launch and verify this sample, refer to
[`run-demo`](https://nvidia.github.io/xr-ai/latest/getting_started/skills.html#run-the-browser-demo).

Configure model credentials, then start the local models in
`agent-samples/simple-vlm-example/model-servers/`. Each service prepares its own environment with `uv`.

```bash
uv run --locked python main.py
```

Wait for readiness and leave the launcher running. In a second terminal,
start the app in `agent-samples/simple-vlm-example/`.

```bash
uv run --locked python main.py
```

Session recording is disabled by default. To record participant video, bidirectional
audio, and data-channel traffic, opt in explicitly:

```bash
uv run --locked python main.py --session-recording
```

Open the authenticated web-client URL printed by DeviceIOHub, allow microphone
and camera access, and connect. After the agent reports ready, say
“Start talking to me,” then speak questions without a wake phrase.
Say “Stop talking to me” to close the conversation. Typed questions
remain available without opening a voice conversation. With `--session-recording`, each connection is recorded under
`~/.local/share/xr-ai/captures/simple-vlm-example/` and its raw bundle is finalized when the
participant disconnects or the stack stops. For a captioned MP4, disconnect the
participant and wait for rendering to finish before stopping the stack; shutdown
finalizes active raw bundles without starting new renders. The normal command writes no
session recording.

Press Ctrl+C in the agent terminal to stop the sample. When finished with the
models, press Ctrl+C in the model terminal.

<!-- Compatibility anchor for a heading consolidated into the documentation. -->
<a id="relay-visibility"></a>

Refer to the [sample reference](https://nvidia.github.io/xr-ai/latest/reference/simple-vlm-example.html)
for architecture, configuration, warmup behavior, voice gating, and Relay
output.
