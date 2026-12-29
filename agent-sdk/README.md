<!--
  SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
  SPDX-License-Identifier: Apache-2.0
-->

# Agent SDK

The [`xr-ai` core distribution](xr-ai/) installs the launcher, GPU inventory,
logging, service path functions and Hub client together. Each import stays in its own package.
Service runtimes and the other SDK packages are installed separately.

| Directory | Import | Distribution | Use it for |
|---|---|---|---|
| [`xr-ai-hub`](xr-ai-hub/) | `xr_ai_hub` | `xr-ai-hub-client` | Minimal IPC with DeviceIOHub using msgpack over ZMQ |
| [`xr-ai-interaction`](xr-ai-interaction/) | `xr_ai_interaction` | `xr-ai-interaction` | Transport-neutral query, response, presence, and interruption messages |
| [`xr-ai-models`](xr-ai-models/) | `xr_ai_models` | `xr-ai-models` | Typed model services and OpenAI-compatible clients |
| [`xr-ai-routing`](xr-ai-routing/) | `xr_ai_routing` | `xr-ai-routing` | Participant-scoped routing and typed destination contracts |
| [`xr-ai-conversation`](xr-ai-conversation/) | `xr_ai_conversation` | `xr-ai-conversation` | Routable conversation agent with direct response output, named context, and rolling-summary compaction |
| [`xr-ai-runtime`](xr-ai-runtime/) | `xr_ai_runtime` | `xr-ai-agent-runtime` | Agent registration and typed publish/fan-out |
| [`xr-ai-tools`](xr-ai-tools/) | `xr_ai_tools` | `xr-ai-tools` | Relay-managed tools and model tool-call helpers |
| [`xr-ai-voice`](xr-ai-voice/) | `xr_ai_voice` | `xr-ai-voice` | Voice agent, session, transport, and pipeline |
| [`xr-ai-web-events`](xr-ai-web-events/) | `xr_ai_web_events` | `xr-ai-web-events` | Bounded live browser views over selected application events |

Start with `xr_ai_hub` for raw media/data IPC, or compose `xr_ai_runtime`,
`xr_ai_tools`, `xr_ai_models`, and `xr_ai_voice` for a tool-using voice agent.
Refer to the [Agent SDK guide](https://nvidia.github.io/xr-ai/latest/components/agent-sdk.html) for the package
boundaries.

Refer to the [migration guide](https://nvidia.github.io/xr-ai/latest/reference/migrations.html) for
breaking-change replacements.

<!-- Compatibility anchor for a heading consolidated into the documentation. -->
<a id="removed-in-this-release"></a>
