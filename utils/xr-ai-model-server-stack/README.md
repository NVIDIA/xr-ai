<!--
  SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
  SPDX-License-Identifier: Apache-2.0
-->

# Sample model-server stack helpers

Public convenience API for sample-local model-server launchers. Import
`run_model_stack` from `xr_ai_model_server_stack`; configuration composition and
process-building helpers remain private.

Each service owns a packaged `default.yaml`. The sample launcher reads it
from the selected service project without loading its inference dependencies.
Starting a sample stack still requires the service projects for `uv run`.
Sample GPU profiles live in `agent-samples/<sample>/model-servers/yaml/`.
Refer to the
[Python API reference](https://nvidia.github.io/xr-ai/latest/reference/python/xr_ai_model_server_stack/index.html)
and the
[model-server workflow](https://nvidia.github.io/xr-ai/latest/guides/customizing-model-servers.html).
