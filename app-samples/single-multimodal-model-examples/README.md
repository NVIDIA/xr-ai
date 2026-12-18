<!--
  SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
  SPDX-License-Identifier: Apache-2.0
-->

# Single-multimodal-model samples

Apps that need one multimodal model (the Cosmos VLM) plus speech in (speaker
ASR) and speech out (Pocket TTS). The samples in this folder share those
servers and one of each thing a stack needs:

| Here | What it is |
|---|---|
| `models.json` | the shared model profile: roles `vlm` (Cosmos, :8100), `speaker_stt` (speaker ASR, :8102) and `tts` (Pocket TTS, :8105) |
| `model-servers/` | the one launcher for the group's model servers: speaker ASR (:8102), Pocket TTS and the VLM ([its README](model-servers/README.md)) |
| `yaml/` | DeviceIOHub, voice-gate and session-recording settings (recordings go to `~/.local/share/xr-ai/captures/xr-ai-app-single-multimodal-model-examples`) |
| `launch.py`, `pyproject.toml` | the one launcher for DeviceIOHub plus any sample's app: `uv run single-multimodal-model-examples <sample>` |
| `<sample>/` | the samples; each is its own uv project (`app.py`, `app.yaml`, `scenarios/`) |

| Sample | What it shows |
|---|---|
| [`simple-vlm/`](simple-vlm/README.md) | ask about what the camera sees, by voice or by typing: one handler on the `xr_ai_app` core, no kit |

## Run a sample

From this folder:

```bash
uv run --project model-servers single_multimodal_model_servers   # once, for every sample here
uv run single-multimodal-model-examples simple-vlm
```

The first command returns once every server is ready; servers that already
run with the same settings are reused. The second starts DeviceIOHub, then
the sample's app (`uv run --project simple-vlm simple_vlm_app`: its own uv
project, synced on first use), and prints the web client's URL. Stop with
Ctrl+C. `--session-recording` records the session (`yaml/media_capture.yaml`),
`--hub-config PATH` uses another hub file, and `--health-port PORT` serves
the stack's process health on loopback.

The model servers keep running after a sample stops. Stop them with
`uv run --project model-servers single_multimodal_model_servers --stop`, for
example before switching to a sample of another group.
