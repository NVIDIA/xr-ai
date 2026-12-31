<!--
  SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
  SPDX-License-Identifier: Apache-2.0
-->

# xr-render-demo

This sample connects a conversational agent to a live CloudXR scene. A
supervisor routes natural-language requests to focused subagents that inspect
and modify scene objects, tracking, spatial state, and recorded visual context
through native `xr-ai-tools` functions.

The sample runs the app inline and launches DeviceIOHub, the CloudXR runtime,
the scene, and capability services as separate processes. It reuses STT,
Pocket TTS, Nemotron-3 Nano Omni, and Cosmos3 Nano Reasoner from the sample's
local model stack. The default client is the browser-based Web-XR experience.

## Prerequisites

Install the Vulkan loader and headers. For the default WebRTC profile, also make
Node.js 20.19.0 or newer with npm available on `PATH`. On Linux x86_64, the first run
downloads the pinned LÖVR build. Set `LOVR_BIN` to use an existing executable.
The first WebRTC run builds the Web-XR vendor bundle in
`client-samples/web-xr/vendor/`. Later runs reuse it and the LÖVR download in
`deps/lovr/` at the repository root.

## Configure

Edit the sample-owned configuration before starting the demo; the launcher
passes each file to the process that owns it:

| File | Common changes |
|---|---|
| `yaml/cloudxr_runtime.yaml` | Client profile, EULA acceptance, and compositor GPU |
| `yaml/xr_render_demo.yaml` | Capability endpoints, text memory, VAD, and idle timeout |
| `yaml/voice_gate.yaml` | Interaction mode, conversation controls and optional wake phrases |
| `yaml/models.json` | Reused model adapters and endpoint addresses |
| `yaml/device_io_hub.yaml` | LiveKit room and endpoint URLs |
| `yaml/livekit_server.yaml` | LiveKit ingress and container settings |
| `yaml/web_frontend.yaml` | Browser assets and connection defaults |
| `yaml/media_capture.yaml` | Opt-in session recording output, NVENC, audio, captions, and retention |
| `yaml/video_memory_service.yaml` | Recorded-query output and GPU |
| `yaml/openxr_service.yaml` | OpenXR endpoint and eval-only simulated pose |
| `scene/scene_service.yaml` | LOVR binary, app directory, and scene endpoint |

For example, select native iOS or visionOS clients and the compositor GPU in
`yaml/cloudxr_runtime.yaml`:

```yaml
cloudxr_env:
  NV_DEVICE_PROFILE: auto-native
gpu_index: 1
```

Choose a `gpu_index` that exists in `nvidia-smi`. Restart the demo after an
edit. Refer to the
[sample configuration guide](https://nvidia.github.io/xr-ai/latest/reference/xr-render-demo.html#configuration)
for precedence and GPU-placement details and to the generated
[configuration reference](https://nvidia.github.io/xr-ai/latest/reference/configuration.html) for
every checked-in field and example value.

## Run

Configure model credentials, then start the local models in
`agent-samples/xr-render-demo/model-servers/`. Each service prepares its own environment with `uv`.

```bash
uv run --locked python main.py
```

Wait for readiness and leave the launcher running. In a second terminal,
start the app in `agent-samples/xr-render-demo/`.

```bash
uv run --locked python main.py
```

Session recording is disabled by default. To record participant video, bidirectional
audio, and data-channel traffic, opt in explicitly:

```bash
uv run --locked python main.py --session-recording
```

Open the authenticated client URL printed by DeviceIOHub and connect. Press
Ctrl+C to stop the demo stack; do not stop its individual child processes.
With `--session-recording`, each connection is recorded under
`~/.local/share/xr-ai/captures/xr-render-demo/`. For a captioned MP4, disconnect
the participant and wait for rendering to finish before stopping the stack;
shutdown finalizes active raw bundles without starting new renders. The normal
command writes no session recording.

Press Ctrl+C in the agent terminal to stop the sample. When finished with the
models, press Ctrl+C in the model terminal.

<!-- Compatibility anchors for headings consolidated into the documentation. -->
<a id="file-map"></a><a id="composition-chain"></a><a id="how-to-extend"></a>
<a id="add-a-subagent"></a><a id="add-a-scene-tool--function-group"></a>
<a id="add-an-eval-case"></a><a id="edit-a-prompt"></a><a id="running"></a>

Refer to the [sample reference](https://nvidia.github.io/xr-ai/latest/reference/xr-render-demo.html)
for client selection, the process stack, extension points, evaluation, GPU
placement, and tracing guidance.
