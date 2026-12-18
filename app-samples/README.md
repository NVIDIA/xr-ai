<!--
  SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
  SPDX-License-Identifier: Apache-2.0
-->

# App SDK samples

Apps on the `xr_ai_app` core (`../app-sdk/xr-ai-app`); the samples that also
use its kit (`xr_ai_kit`, `../app-sdk/xr-ai-kit`) say so below. Samples are
grouped by the model servers they need: a group folder has one model-server
launcher for all its samples, and one launcher for DeviceIOHub and any of
its samples' apps (a sample not grouped yet has its own); every sample runs on a headset or in the browser (the web client)
with the real models, and without a device on scripted or real models
(`scenarios/`). The core package README (`../app-sdk/xr-ai-app/README.md`)
lists every public name of the core classes.

| Folder | Samples | Model servers (its `model-servers/`) | Run on DeviceIOHub |
|---|---|---|---|
| [`single-multimodal-model-examples/`](single-multimodal-model-examples/README.md) | `simple-vlm/`: the simple-vlm-example agent sample on the core alone | the group's: Cosmos, Pocket TTS, speaker ASR | `uv run single-multimodal-model-examples simple-vlm` |

Each folder's README has its run commands: first its model servers
(`uv run --project model-servers <...>_model_servers`, which reuses servers
already running), then the launcher for DeviceIOHub and the app (the group's
or the sample's), which starts both and prints the web client's URL. Every sample is its own uv project: its `pyproject.toml` names the packages of this repository (by
path) and from PyPI that it needs.

| Sample | Needs from this repo | Needs from PyPI (beyond what those bring) |
|---|---|---|
| simple-vlm | `xr-ai-app` | none (`pytest`, `pytest-asyncio` as dev tools). Its group's launcher (`launch.py`: `xr-ai-launcher`, `xr-ai-logging`) and `model-servers/` are separate uv projects |

| Sample | Scenarios | Evaluates | Record for a real run |
|---|---|---|---|
| simple-vlm | `typed.yaml`, `spoken.yaml`, `on_demand.yaml` | a question about a streamed frame, typed and spoken; with no stream, the app asks for one picture | nothing (synthetic pictures, `scenarios/make_images.py`) |

`xr-ai-app` in turn brings the foundation packages it uses (`agent-sdk/`;
the earlier `xr-ai` layer was folded into it); see `DEPENDENCIES.md` at the
repository root for the full graph.

| Sample | Shape | What it shows |
|---|---|---|
| simple-vlm | one handler, the core only (no kit) | the simple-vlm-example agent sample on `xr_ai_app`: `app.on_turn`, `p.frames.current()` (a streamed frame, or one picture asked for), `role.stream` answered with `p.reply`; the group's shared `models.json` and `yaml/`, model servers and launcher (`uv run single-multimodal-model-examples simple-vlm`) for DeviceIOHub and the app |
