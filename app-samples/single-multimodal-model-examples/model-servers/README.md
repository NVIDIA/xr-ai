<!--
  SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
  SPDX-License-Identifier: Apache-2.0
-->

# Model servers of the single-multimodal-model samples

One launcher for every sample in this group. It starts speaker ASR (:8102),
Pocket TTS (:8105) and the Cosmos VLM (:8100), placed by
`yaml/<gpu-profile>.yaml` (`dual_48G_ada`, `blackwell_96G`, `spark_128G`):
exactly the services this group's samples ask for. A server that is already
running with the same settings is reused; stop servers another launcher
started with other settings first.

Refer to the
[model-server workflow](https://nvidia.github.io/xr-ai/latest/guides/customizing-model-servers.html)
for startup, shutdown, switching samples, and configuration composition.

## Run

Run all commands from `app-samples/single-multimodal-model-examples/`:

```bash
uv run --project model-servers single_multimodal_model_servers
```

Wait for the launcher to report that all processes are ready and return. Use
`--gpu-profile NAME` for an explicit profile on both start and stop. Stop the
servers before switching to a sample of another group or editing server
settings:

```bash
uv run --project model-servers single_multimodal_model_servers --stop
```
