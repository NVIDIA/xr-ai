<!--
  SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
  SPDX-License-Identifier: Apache-2.0
-->

# xr-ai-tools

## Overview

Tools let an agent call your application's functions, such as reading a
display, editing a scene, or checking task progress. They provide validated
inputs and results for actions invoked directly by another agent or selected
by a model.

## Tool contract

Finite `Tool` and streaming `AsyncTool` objects share one typed Pydantic
invocation contract, and every execution passes through NeMo Relay. Refer to
{doc}`python/index` for the exact public APIs.

(native-tools-and-model-tool-calls)=
## Bounded model tool loops

Install the `relay` extra for `ToolSet` adapters and `run_tool_loop()`:

```python
from pydantic import BaseModel
from xr_ai_models import ChatMessage
from xr_ai_tools import Tool, ToolSet
from xr_ai_tools.tool_calling import run_tool_loop

class LookupRequest(BaseModel):
    query: str

class LookupResult(BaseModel):
    answer: str

async def lookup(request: LookupRequest) -> LookupResult:
    return LookupResult(answer=request.query)

tools = ToolSet((Tool(
    "lookup", "Look up one answer.", LookupRequest, LookupResult, lookup
),))

async def call_model(messages, definitions):
    return await llm.chat(messages, tools=definitions, max_tokens=1024)

result = await run_tool_loop(
    [ChatMessage(role="user", content="look up the answer")],
    tools,
    call_model,
    max_iterations=4,
    max_tool_calls=8,
)
```

The runner is stateless and bounded. It validates tool IDs and arguments,
executes emitted calls sequentially, returns a resumable transcript and audit,
and reports unknown or invalid calls to the model for repair. Blank, non-string,
or duplicate tool-call IDs are rejected before any call in that batch executes.
Exhausted budgets, empty or truncated responses, and unsafe mixed
`return_direct` batches raise `ToolLoopError` with the partial audit. Its
`messages` field contains only a valid transcript that can resume; the rejected
model turn remains separate in `rejected_response` for diagnostics. The runner
never retries an already executed tool.

A unary side-effect tool declares `result_model=None`, returns `None`, and
produces `null` as its model-visible result. Applications retain prompts,
history, model parameters, retries, participant context, cancellation, and task
ownership. Preserve `ToolLoopError.messages` explicitly during recovery.

Use `ToolSet.namespaced()` when independently named groups share a model-visible
catalog. Aliasing changes only catalog names. Only finite tools belong in a
`ToolSet`; callers consume an `AsyncTool` explicitly with `stream()`.

## Agent-controlled recording

Install the `capture` extra to expose recording controls through the same
native `Tool` contract. `CaptureTools` takes its relative output namespace and
fixed metadata at application initialization, then binds tools to a participant:

```python
from xr_ai_tools.capture import CaptureTools

capture = CaptureTools(
    endpoint=endpoint,
    target="sop-capture/assembly-line",
    metadata={"workflow": "wheel-install", "station": 4},
)
tools = capture.participant_tools(participant_id)
```

The returned `start_recording` and `stop_recording` tools accept `{}` only.
The model cannot choose the participant, filesystem path, or metadata. Each
successful start command creates a new timestamped bundle beneath the configured
namespace. Run the media-capture service with `profile: raw` and
`session_mode: explicit`; the commands use reserved hub traffic and are not
forwarded to the XR client.

(typed-capability-services)=
## Capability services

The `services` extra provides typed msgpack over ZMQ RPC primitives plus tracking,
video-memory, text-memory, and spatial tool groups. Applications compose these
tools directly; the private transport is not an agent API and does not require
an HTTP or agent framework.

(image-selection-and-vlm-query-tools)=
## Image selection and inference

Install the `frames` extra for `CurrentFrameTool` and the `vision` extra for
VLM query tools. The XR AI SDK packages are not published to PyPI. Declare the
extras and their editable repository sources in the consuming project. This
example uses a sample project under
`agent-samples/<sample>/`; source paths are relative to that project's
`pyproject.toml`:

```toml
[project]
dependencies = [
    "xr-ai-hub-client",
    "xr-ai-models",
    "xr-ai-tools[frames,vision]",
]

[tool.uv.sources]
xr-ai-hub-client = { path = "../../agent-sdk/xr-ai-hub", editable = true }
xr-ai-models = { path = "../../agent-sdk/xr-ai-models", editable = true }
xr-ai-tools = { path = "../../agent-sdk/xr-ai-tools", editable = true }
```

