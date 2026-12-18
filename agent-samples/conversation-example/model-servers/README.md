<!--
  SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
  SPDX-License-Identifier: Apache-2.0
-->

# conversation-example model servers

This directory contains the convenience launcher and GPU tuning for this sample's
local inference stack, including speaker STT, TTS, Omni conversation, Cosmos
VLM, and the sample's Clef router. Refer to the
[model-server workflow](https://nvidia.github.io/xr-ai/latest/guides/customizing-model-servers.html)
for startup, shutdown, switching samples, and profile selection.

## Configure

`yaml/<gpu-profile>.yaml` contains the sample's service overrides.
Choose a profile with `--gpu-profile NAME` or let the launcher detect the GPU.
For example, set `speaker_stt.cuda_visible_devices` in
`yaml/dual_48G_ada.yaml` to change its GPU placement.
Each service applies its own defaults and validates the overrides.

Refer to the
[configuration reference](https://nvidia.github.io/xr-ai/latest/reference/configuration.html)
for checked-in settings.

## Run

Start the launcher in `agent-samples/conversation-example/model-servers/`.
Each service prepares its own environment with `uv`.

```bash
uv run --locked python main.py
```

Leave this terminal running after readiness. Press Ctrl+C here to stop the
model stack before switching samples or editing server settings.
