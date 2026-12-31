<!--
  SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
  SPDX-License-Identifier: Apache-2.0
-->

# Quickstart

## Overview

Run a sample, connect a client, and try its main interaction before adapting
it to your own application. Choose Conversation for a voice-and-vision
starting point, or one of the task-specific samples below.

<!-- Compatibility anchor for the earlier setup heading. -->
<a id="set-up-with-a-coding-agent"></a>

## Run with a coding agent

Paste this to your coding agent to run the Simple VLM browser demo:

```{literalinclude} /_snippets/agent-demo-prompt.txt
:language: text
```

Refer to {doc}`skills` for `run-demo` or development-only preparation with `setup`.

The remainder of this quickstart is the manual path.

Before launching a voice sample, refer to {ref}`onnx-runtime-telemetry`.
If outbound ONNX Runtime telemetry is unwanted, export
`ORT_DISABLE_TELEMETRY=1` in the launch environment before starting the process.

Start the local model services in one terminal and leave their launcher
running. When the launcher reports readiness, start the sample in a second
terminal from the sample directory.
For model services hosted externally, configure and validate those endpoints
before starting the sample; a mixed setup can use both local and external
services. Once the sample is ready, any supported client — web browser, Android
app, iOS/visionOS app, or AR glasses — can join the session using the token
printed on startup.

Each interactive procedure includes one concrete spoken request that exercises
the sample's main path. In the shipped voice-gated samples, first say
“Start talking to me” and wait for “I'm listening to you now.”
Then speak questions without a wake phrase. After the first interaction succeeds,
you can ask “What can you do?” to explore further. Typed requests bypass the
voice gate. Treat the reply as a conversational introduction rather than an
exhaustive capability reference.

(model-servers-shared-ai-services)=
## Model servers for each sample

Complete {ref}`docker-host-setup` before the first local launch, including on
DGX Spark. For first-time model downloads, follow {ref}`model-hf-token`
to export and check `HF_TOKEN` in the **model-server terminal**. Services
that can load all required weights from cache skip token checks. See
{ref}`starting-model-services-without-network-access`.

Run `uv run --locked python main.py` in the sample’s `model-servers/` directory
first, then run the same command from the sample directory in a second
terminal. The examples below start each terminal at the repository root.
Each local service prepares its own Python environment on first use. The
sample runs its agent code in the foreground after its local dependencies
are ready. Pass flags after `main.py` in the corresponding terminal. Relative paths resolve from that entry point's project
directory. Refer to {doc}`/guides/building-your-app` for installed deployments.

Each sample's model launcher starts just the inference
services it needs. The model launcher stays in the foreground and keeps the
models loaded across agent restarts. Compatible independently deployed endpoints can also serve the
sample; refer to {doc}`/guides/deploying-with-nim`.

The model-server launchers detect the GPU and select a bundled profile. To
select a profile yourself, pass `--gpu-profile NAME`, using the filename of
a bundled hardware profile without the `.yaml` suffix. Unsupported
hardware or failed GPU inventory stops automatic selection; refer to
{doc}`requirements` for custom profiles. First launch downloads missing weights
and can take tens of minutes.

To stop, press Ctrl+C in the agent terminal and then in the model terminal.
Stop both before switching samples, updating the checkout, or editing server
settings. Refer to {doc}`/guides/customizing-model-servers` for configuration
and the full workflow.

## Conversation example

Start here for a new voice-and-vision application. The sample combines
conversation and questions about the current view with opt-in visual alerts
and note-taking. Refer to {doc}`/reference/conversation-example` for its
behavior, configuration, and architecture.

From the repository root, start the model launcher.

```bash
cd agent-samples/conversation-example/model-servers
uv run --locked python main.py
```

Wait for model readiness, then start the sample in a
second terminal.

```bash
cd agent-samples/conversation-example
uv run --locked python main.py
```

Open the authenticated web-client URL printed by DeviceIOHub and select
**Connect**. Choose **Live video** or **On-demand images** under **Camera Mode**,
then select **Start Microphone** and grant camera and microphone access when
prompted. After the agent reports ready, say
“Start talking to me,” then ask “What is in front of me?” while
pointing the camera at an object. Typed questions also work without opening a
voice conversation. Refer to {doc}`clients` for other client platforms.

Press Ctrl+C in the agent terminal to stop the sample. When finished with the
models, press Ctrl+C in the model terminal.

## Simple VLM example (vision Q&A over voice + text)

```{warning}
Simple VLM is deprecated and remains available as a small browser demo and
legacy reference. For a new voice-and-vision application, start with
{doc}`/reference/conversation-example`, which is the recommended foundation.
The `run-demo` workflow still uses Simple VLM to provide a quick end-to-end
demo.
```

Legacy end-to-end voice + vision demo. Speak into the mic or type into the data
channel; both routes use the same VLM pipeline against the latest video frame.
Replies arrive as streaming Pocket TTS audio plus a `vlm.response` text message.

Uses the text-output Reasoner from `nvidia/Cosmos3-Nano` by default. Refer to
{doc}`AI services </components/ai-services>` for runtime-selection details.

The sample always reuses model services and never starts or stops them. Its
fixed `yaml/models.json` configures Cosmos3-Nano on port 8100 and Pocket TTS on
port 8105; `yaml/voice_gate.yaml` configures speaker ASR on port 8102.
From the repository root, start the model launcher first.

```bash
cd agent-samples/simple-vlm-example/model-servers
uv run --locked python main.py
```

If weights are missing, the services need a {ref}`model-hf-token` to
download them. The model services remain running across sample restarts.

### Step 1 — Start the server

Wait for model readiness, then run the sample in a second terminal.

```bash
cd agent-samples/simple-vlm-example
uv run --locked python main.py
```

The sample starts DeviceIOHub and runs its agent inline. For the startup warmup, refer
to {doc}`/reference/simple-vlm-example`. For readiness and required deployment
order, refer to {ref}`consumer-model-readiness`.
The hub prints:

```
[hub]   LiveKit URL : wss://localhost:8080
[hub]   Room        : xr-room
[hub]   Token       : eyJ…
[hub]   Web client  : https://localhost:8080
```

Clients can connect once the hub reports these connection details. The agent
answers queries after the application completes its own startup.

### Step 2 — Connect a client

Open `https://localhost:8080` in a browser. The samples ship with HTTPS on by
default (a development root CA and signed server leaf are generated on first
run under `~/.local/share/xr-ai/`), so you'll see a "Your connection is not
private" warning the first time — click **Advanced → Proceed** (Chrome or Edge) or
**Accept the Risk and Continue** (Firefox). Refer to the networking guide for
trusting the certificate permanently or running over plain HTTP instead.

Leave **Token URL** blank — the web client fetches a token from the server
automatically. Click **Connect**, then set **Camera Mode** to **Live video**
and allow camera access. For a spoken interaction, click **Start Microphone** and allow
microphone access.

### Step 3 — Meet the agent

First say “Start talking to me” and wait for
“I'm listening to you now.”

Try this first spoken interaction:

```text
You: What am I looking at?
Agent: [Answers from the current camera frame.]
```

- Type any question → sent verbatim to the VLM.
- Speak into your mic → speech is transcribed and sent as a query.

A successful round trip: your query appears in the log, the agent responds after
a moment, and you hear the reply through your speakers.

To use compatible services at different locations, edit their endpoints in
`yaml/models.json`:

```json
{
  "endpoint": {"base_url": "https://your-vlm.example.com"}
}
```

The sample does not offer deployment profiles; the referenced services remain
operator-owned regardless of endpoint.

Each sample has its own `device_io_hub.yaml` controlling the hub; refer to
`services/device-io-hub/device_io_hub.yaml` for the full option list.

## Lab instrument monitoring (marker-associated readings + foreground voice)

This sample offers one on-demand background visual observation task per
participant while a separate generic tool-calling agent answers voice or typed
queries and controls that task. A separate QR and ArUco instrument monitor tracks readings,
speaks only discovered, changed, or long-missing device updates, and persists
10-second full-state snapshots. The sample writes monitor, instrument,
final pre-gate transcript, foreground-turn, and Relay JSONL files under `artifacts/`
and intentionally serves no sample-specific monitoring web UI. Its fixed model
configuration uses Cosmos for visual inference.

From the repository root, start the model stack,
which includes Pocket TTS:

```bash
cd agent-samples/lab-instrument-monitoring/model-servers
uv run --locked python main.py
```

Wait for model readiness, then start the sample in a
second terminal.

```bash
cd agent-samples/lab-instrument-monitoring
uv run --locked python main.py
```

Connect an existing glasses or platform client using the authenticated URL,
room, and token printed by the hub. The token and signaling routes remain
available on port 8080 together with the shared connection web client. Refer to
the {doc}`lab instrument architecture guide </reference/lab-instrument-monitoring>`
for reusable agent patterns, marker setup, output contracts, and adaptation
recipes.

### Try the lab agent

Point the camera at instruments carrying the configured markers. Say
“Start talking to me” and wait for “I'm listening to you now.”
Then try this spoken interaction:

```text
You: Read the instruments.
Agent: [Reports the visible marker-associated readings or their availability.]
```

Inspect the JSONL artifacts while trying additional interactions.

## Tea-making guidance (voice + visual workflow)

This sample combines an interactive tea guide with optional background change,
transcript, and video observation. Nemotron-3 Nano Omni supplies both language
and visual inference. Records are written as JSON Lines under the sample's
`artifacts/` directory. A separate live event viewer presents selected runtime
events without replacing those durable records.

From the repository root, start the model services, including
Pocket TTS:

```bash
cd agent-samples/tea-making-sample/model-servers
uv run --locked python main.py
```

Wait for model readiness, then launch the sample in a
second terminal.

```bash
cd agent-samples/tea-making-sample
uv run --locked python main.py
```

Open the DeviceIOHub connection page at `https://localhost:8080`, accept the
development certificate on first use, allow camera and microphone access, and
connect. Say “Start talking to me” to open the conversation, then
speak naturally; say “Stop talking to me” to close it.
The Tea sample uses this `conversation` workflow. Set `mode: hybrid` with a wake
phrase to also ask addressed one-off questions while closed, or `always_on`
for an explicitly ungated microphone.

Open `http://127.0.0.1:8092` on the XR-AI host for the live event viewer. To
view it directly from another trusted machine, add `--expose-web-events` and
use `http://<xr-host>:8092`; restrict that unauthenticated port to the trusted
development network.

The tea workflow changes steps only after an explicit user command. Visual
observations can satisfy the current step's evidence requirements, but never
advance the workflow silently. Refer to the
{doc}`tea-making architecture guide </reference/tea-making-sample>` for
reusable workflow patterns, background-agent contracts, backend integration,
and adaptation recipes.

### Try the tea agent

Try this first spoken interaction:

```text
You: Hey Assistant, help me make tea.
Agent: [Starts the tea guide and presents the first step.]
```

## XR render demo (voice-driven sphere in CloudXR)

Speak to the web client and a sphere in the streamed scene tracks your voice —
radius follows loudness, colour and position follow spoken commands ("make it
red", "put it to my left", "where I'm looking"). Runs against a Quest 3 or Vision
Pro on the same LAN, or the IWER emulator built into the web client for desktop
dev.

The application launches the hub, CloudXR runtime, and typed capability
processes, then runs its agent inline. The agent calls those processes through Relay-managed native tools. The render
agent runs a Nemotron-3-Nano-Omni-30B-A3B-Reasoning tool-calling loop over
scene, tracking, spatial math, vision, and video-memory tools. Refer to the
{doc}`xr-render-demo reference </reference/xr-render-demo>` for the full process
map, agentic-loop details, and XR session lifecycle.

**Requires `model-servers` to be running first** — the demo does not start its
own model services.

### Step 1 — Start model servers

From the repository root, start the model launcher.

```bash
cd agent-samples/xr-render-demo/model-servers
uv run --locked python main.py
```

Keep the launcher in this terminal. When all model services are ready, start
the demo in a second terminal.

### Step 2 — Start the demo

Refer to the shared {doc}`Requirements <requirements>` first. This demo has two
additional host prerequisites:

- **Vulkan loader + headers** — the CloudXR compositor and LOVR render through
  Vulkan, so install them before running the demo: `sudo apt install libvulkan-dev`
- **Node.js 20.19.0+ with npm** on PATH for WebRTC profiles — the orchestrator
  builds the web vendor bundle on first run (skipped for native profiles and
  on subsequent runs).

Start XR Render:

```bash
cd agent-samples/xr-render-demo
uv run --locked python main.py
```

On Linux x86_64, the orchestrator downloads the pinned LÖVR build to
`deps/lovr/` at the repository root unless `LOVR_BIN` is set.
For WebRTC profiles, it also builds the web
vendor bundle in `client-samples/web-xr/vendor/` using npm and network access.
Later runs reuse both artifacts.

```{note}
On **DGX Spark** (aarch64), LOVR does not publish a prebuilt aarch64 Linux
binary, so the auto-download is not available: build LOVR from source and export
`LOVR_BIN`. Refer to {doc}`/guides/troubleshooting` for build instructions.
```

To use a custom LOVR build:

```bash
export LOVR_BIN=/path/to/your/lovr   # or set lovr_bin: in scene/scene_service.yaml
cd agent-samples/xr-render-demo
uv run --locked python main.py
```

**GPU pinning** for the XR side is controlled by `gpu_index` in
`yaml/cloudxr_runtime.yaml`. cloudxr-runtime applies
the pin to its own process and writes the selectors into `cloudxr.env`;
the scene process and LOVR inherit from that file. Refer to the
{doc}`xr-render-demo reference </reference/xr-render-demo>` for full details.

### Step 3 — Connect and meet the agent

Open the authenticated web-client URL printed by DeviceIOHub. Accept the
port-8080 development certificate on first use, leave **Token URL** blank, and
click **Connect**. Wait for the agent status to report ready, then click **Start
Microphone**. In the **XR Stream** section, follow the **accept the CloudXR
cert** link to accept the second development certificate, return to the client,
and click **Launch XR**.

After saying “Start talking to me,” ordinary finalized speech is
dispatched without a wake phrase; stop commands interrupt the response without
closing the conversation. Try this first spoken interaction:

```text
You: Make the sphere red.
Agent: [Changes the sphere's color or explains why it could not.]
```

Speak naturally: the agent accepts questions, commands, and follow-up requests.
The scene draws two shapes, boxes and spheres; ask for either by name. Refer to
{doc}`Connecting clients <clients>` for headset and native-client setup.

Press Ctrl+C in the agent terminal to stop the sample. When finished with the
models, press Ctrl+C in the model terminal.

XR Render uses the configured endpoints in `yaml/models.json`; it does
not select or own model deployment profiles.

## Hub only (standalone)

```bash
cd services/device-io-hub
uv run --locked device_io_hub --config device_io_hub.yaml
```

Useful for development or when running an agent in a separate terminal. The
explicit configuration is the repository reference copy with every field
documented beside its value.
