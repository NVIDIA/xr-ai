<!--
  SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
  SPDX-License-Identifier: Apache-2.0
-->

# Simple VLM on the xr-ai-app core

The simple VLM example agent sample (`simple-vlm-example`)
rebuilt on the `xr_ai_app` core alone (no kit): the smallest complete
voice-and-vision application. A participant asks a spoken or typed question
about the current camera view. The app uses the newest video frame when the
client is streaming; otherwise it asks the client for one picture for that
turn (the web client's on-demand camera mode). The answer streams from the
vision model to Pocket TTS and to the web client.

`app.py` is the whole application: one turn handler,
`p.frames.current()` and `vlm.stream(frame, question)`. Everything else is the
SDK's job: it waits until the model servers answer (and warms the vision
model with one image) before it reports ready, shows "processing" while a
question is being answered, and asks for a picture when no frame is streamed.

## Configure

This folder holds only what is the sample's own. The model profile, the
hub, voice-gate and session-recording files are its group's, shared by every
sample in it (`../models.json`, `../yaml/`). Recordings go to the group's own
folder, `xr-ai-app-single-multimodal-model-examples`.

| File | Common changes |
|---|---|
| `app.yaml` | The model profile and voice-gate files, voice activity detection |
| `prompts/system.txt` | The vision model's instructions |
| `../models.json` | Model endpoints; the app's roles are its entry names, `vlm` and `tts`; `speaker_stt` selects speaker ASR |
| `../yaml/voice_gate.yaml` | Conversation controls, optional wake phrases, listening chime, follow-up window, speaker-ASR behaviour |
| `../yaml/device_io_hub.yaml` | Room, ports, web client, and network behavior |
| `../yaml/media_capture.yaml` | Opt-in session recording |

## Run

From the group folder (`app-samples/single-multimodal-model-examples/`),
start the [group's model servers](../model-servers/README.md), shared by
every sample in it, then the sample:

```bash
cd ..
uv run --project model-servers single_multimodal_model_servers
uv run single-multimodal-model-examples simple-vlm
```

The first command returns once every server is ready (servers that already
run with the same settings are reused). The second starts DeviceIOHub and
this sample's app (`simple_vlm_app`, from this folder's uv project).
Session recording is off; add `--session-recording` to turn it on
(recordings go to
`~/.local/share/xr-ai/captures/xr-ai-app-single-multimodal-model-examples`).
The local models keep running after the sample stops; stop them from the
group folder with `uv run --project model-servers single_multimodal_model_servers --stop`.

Open the authenticated web-client URL that DeviceIOHub prints, allow the
microphone and camera, and connect. After the agent reports ready, say "Start talking to
me", then ask questions without a wake phrase; say "Stop talking to me" to
close the conversation. Typed questions work without
opening a conversation. Choose "On-demand images" in the web client to stream
no video: each question then takes one picture. Stop with Ctrl+C.

## Test without a headset

`scenarios/` has three scenarios, each with scripted replies
(`<name>.fakes.yaml`) and small synthetic pictures in `scenarios/media/`
(made by `scenarios/make_images.py`):

| Scenario | Checks |
|---|---|
| `typed.yaml` | a typed question about a streamed frame (a sign that says EXIT) |
| `spoken.yaml` | two spoken questions about a streamed frame (a red ball); the local device has no microphone, so each is the text the voice pipeline hands the app |
| `on_demand.yaml` | no stream: the app asks for a picture and answers from it |

```bash
uv --config-file ../../../uv.toml run xr-ai-dev run app.py scenarios/ --out runs/
uv --config-file ../../../uv.toml run pytest
uv --config-file ../../../uv.toml run xr-ai-dev run app.py scenarios/ \
    --real-models --out runs/real/      # the model servers must be running
```
