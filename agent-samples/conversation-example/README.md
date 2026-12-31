<!--
  SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
  SPDX-License-Identifier: Apache-2.0
-->

# Conversation example

This sample is a runnable voice-and-vision application in the repository. Its
reusable `xr_ai_routing.AgentRouter` routes each
turn through Clef to general conversation and direct visual observation. It
also includes an explicitly started one-shot visual alert and a
foreground note-taking session that can hold focus and share participant-
authored notes with general conversation. General conversation covers text
questions across subjects, including AR/VR knowledge.
The app uses an existing live video frame when the client is streaming;
otherwise it asks the client to take one picture for that turn.
Responses stream to Pocket TTS and the `vlm.response` data topic.

The sample starts DeviceIOHub and runs its agent inline. It can also launch opt-in
session recording. It reuses the shared speaker-conditioned multi-talker STT
service, Nemotron-3 Nano Omni for conversation, Clef for routing, Cosmos3 Nano
Reasoner for visual questions, and Pocket TTS from the sample's local model
stack. Before reporting ready, the app checks the configured LLM, router,
and VLM health endpoints; readiness does not send an inference request.

## Configure

The launcher reads the checked-in configuration automatically. Edit these
files before starting the sample:

| File | Common changes |
|---|---|
| `yaml/conversation_example.yaml` | Frame freshness, VAD sensitivity, idle timeout, optional route-aware acknowledgment delay, conversation-context and routing-history budgets, alert check intervals, or prompt override |
| `yaml/voice_gate.yaml` | Conversation controls, optional wake phrases, listening chime, and follow-up window |
| `yaml/models.json` | Reused model adapters, Clef router endpoint, and conversation generation defaults |
| `yaml/device_io_hub.yaml` | Room, ports, web client, and network behavior |
| `yaml/media_capture.yaml` | Opt-in session recording output, NVENC, audio, captions, and retention |
| `conversation_example/prompts/` | Separate conversation, current-view, alert, and note-taking instructions |

For example, change `followup_grace_s` in `yaml/voice_gate.yaml` to control how
long a second utterance can omit “Hey Assistant”:

```yaml
followup_grace_s: 10.0
```

Restart the sample after an edit. If you change a local model server rather
than only its sample endpoint, stop and restart that stack separately. Refer to
the [sample configuration guide](https://nvidia.github.io/xr-ai/latest/reference/conversation-example.html#configuration)
for the edit workflow and to the generated
[configuration reference](https://nvidia.github.io/xr-ai/latest/reference/configuration.html) for
every checked-in field and example value.

## Run

Configure model credentials, then start the local models in
`agent-samples/conversation-example/model-servers/`. Each service prepares its own environment with `uv`.

```bash
uv run python main.py
```

Wait for readiness and leave the launcher running. In a second terminal,
start the app in `agent-samples/conversation-example/`.

```bash
uv run python main.py
```

Session recording is disabled by default. To record participant video, bidirectional
audio, and data-channel traffic, opt in explicitly:

```bash
uv run python main.py --session-recording
```

Open the authenticated web-client URL printed by DeviceIOHub and select
**Connect**. Choose **Live video** or **On-demand images** under **Camera Mode**,
then select **Start Microphone** and grant camera and microphone access when
prompted. After the agent reports ready, say
“Start talking to me,” then speak questions without a wake phrase.
Say “Stop talking to me” to close the conversation. Typed questions
remain available without opening a voice conversation. With `--session-recording`, each connection is recorded under
`~/.local/share/xr-ai/captures/conversation-example/` and finalized when the
participant disconnects or the stack stops. The normal command writes no
session recording.

Press Ctrl+C in the agent terminal to stop the sample. When finished with the
models, press Ctrl+C in the model terminal.

<!-- Compatibility anchor for a heading consolidated into the documentation. -->
<a id="relay-visibility"></a>

Refer to the [sample reference](https://nvidia.github.io/xr-ai/latest/reference/conversation-example.html)
for architecture, configuration, readiness, voice gating, and Relay
output.

Speech benchmark inputs live in [`eval/speech/`](eval/speech/). See
[Measure sample speech performance](https://nvidia.github.io/xr-ai/latest/guides/evaluating-sample-models.html)
for the shared runner.
