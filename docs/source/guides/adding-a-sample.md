<!--
  SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
  SPDX-License-Identifier: Apache-2.0
-->

# Adding a new sample

## Overview

Prepare an existing application for contribution to the repository's sample
catalog. Follow the naming, packaging, launcher, and configuration conventions
below so it works with repository tooling.

Build the application first with {doc}`building-your-app`; for a current
voice-and-vision sample foundation, refer to
{doc}`conversation-example </reference/conversation-example>`.
`simple-vlm-example` is a deprecated legacy sample; its names remain in
mechanical examples below. Hard rules and the checklist live in `AGENTS.md`.

## Naming conventions

Choose a kebab-case sample name (for example, `simple-vlm-example`).
Derive all other names from it mechanically:

| Thing | Convention | Example |
|---|---|---|
| Sample directory | `agent-samples/<kebab-name>/` | `simple-vlm-example/` |
| Orchestrator module | `main.py` | `main.py` |
| Orchestrator entry point | `<snake_name>` | `simple_vlm_example` |
| Worker package | `<snake_name>_worker/` | `simple_vlm_example_worker/` |
| Worker entry point | `<snake_name>_worker` | `simple_vlm_example_worker` |
| Agent class | `<CamelName>Agent` | `SimpleVlmAgent` |
| Logger name | `"<snake_name>"` | `"simple_vlm_example"` |
| pyproject name (orch) | `"<kebab-name>"` | `"simple-vlm-example"` |
| pyproject name (worker) | `"<kebab-name>-worker"` | `"simple-vlm-example-worker"` |

## Directory layout

Workers use a named Python package. This keeps imports unambiguous, includes
package resources in built wheels, and gives each worker an explicit module
entry point.

```
agent-samples/<name>/
├── pyproject.toml                  ← orchestrator project
├── main.py                         ← orchestrator (declare PROCESSES, call run_stack)
├── yaml/                           ← all YAML configs for this sample
│   ├── device_io_hub.yaml
│   ├── <command>.yaml              ← one per launchable process
│   ├── models.json                 ← adapter and endpoint specs; optional deployment metadata
│   └── …
└── worker/
    ├── pyproject.toml              ← worker project
    └── <snake_name>_worker/
        ├── __init__.py             ← package marker
        ├── __main__.py             ← entry point: parse arguments and run
        └── …                       ← cohesive workflow, transport, and config modules
```

`yaml/models.json` names the logical models the worker needs (`llm`,
`vlm`, `stt`, `tts`, or any sample-specific name). Each role composes an
adapter and endpoint spec, with optional deployment metadata. Consumer samples
omit `deployment` and connect to configured endpoints. A sample-local
`model-servers/` convenience launcher declares the required local servers
separately and owns small GPU-profile overrides; service defaults live in
`services/<service>/`. For startup probes, refer to
{py:class}`~xr_ai_voice.VoiceAgent` and {ref}`consumer-model-readiness`.
Worker-only profiles may remain in the legacy flat JSON or YAML shape; a profile
read through the generic launcher deployment loaders requires the
wrapped nested JSON shape including deployment metadata. The worker passes either form to
`load_models_config(...)` and constructs services with `make_llm`, `make_vlm`,
`make_stt`, or `make_tts` from `xr_ai_models`. Schema, preset
table, compatibility formats, and the profile contract are in
{doc}`/reference/agent-sdk-models`. To reuse a customized local stack, follow
{doc}`Customizing model servers <customizing-model-servers>`.

When the worker is small, keep its implementation in the package's
`__main__.py`. Split it once argument parsing, lifecycle, configuration, and
workflow composition become distinct responsibilities.

Suggested split (the `simple-vlm-example` worker is a legacy illustration):

| File | Responsibility |
|---|---|
| `__main__.py` | Argument parsing and delegation to the application lifecycle |
| `app.py` | Dependency construction and native function and runtime composition |
| `config.py` | Typed configuration loading and path resolution |
| `prompts/` | Package-owned prompt resources |

## Sample README and configuration guide

Give the sample README enough information for a first successful local edit:

- describe what the sample does and which processes or shared models it uses;
- state `agent-samples/<name>/` as the working directory and write every run
  command relative to it;
- add a compact **Configure** section that maps the sample-owned YAML and JSON
  files to their common settings and shows one representative YAML change;
- link to the sample's canonical guide and generated configuration reference.

Keep the corresponding `docs/source/` guide complete. The guide explains how
the launcher selects the files, path and environment precedence, restart
behavior, the responsibility of each configuration file, and the boundary
between a sample endpoint change and a persistent model-server change. Exact
field values and field-level guidance stay beside the checked-in YAML or JSON.
Refer to {doc}`/reference/configuration` for the rendered reference.

## Orchestrator `pyproject.toml`

```text
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"

[project]
name = "<kebab-name>"
version = "0.1.0"
description = "<One-line description of the sample experience>"
requires-python = ">=3.11,<3.15"
dependencies = [
    "xr-ai-launcher",
    "xr-ai-logging",
]

[tool.uv.sources]
xr-ai-launcher = { path = "../../utils/xr-ai-launcher", editable = true }
xr-ai-logging  = { path = "../../utils/xr-ai-logging", editable = true }

[project.scripts]
<snake_name> = "main:run"

[tool.hatch.build.targets.wheel]
only-include = ["main.py"]
```

## Worker `pyproject.toml`

```text
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"

[project]
name = "<kebab-name>-worker"
version = "0.1.0"
requires-python = ">=3.11,<3.15"
dependencies = [
    "xr-ai-hub-client",
    "xr-ai-logging",
    "xr-ai-models",
    # add task-specific deps here: numpy, torch, etc.
]

[tool.uv.sources]
xr-ai-hub-client  = { path = "../../../agent-sdk/xr-ai-hub", editable = true }
xr-ai-logging = { path = "../../../utils/xr-ai-logging", editable = true }
xr-ai-models = { path = "../../../agent-sdk/xr-ai-models", editable = true }

[project.scripts]
<snake_name>_worker = "<snake_name>_worker.__main__:run"

[tool.hatch.build.targets.wheel]
packages = ["<snake_name>_worker"]
```

## Orchestrator `main.py`

Exact boilerplate — do not add logic here:

```python
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
<Name> agent orchestrator.  Runs the process stack for this sample.

How to run (from agent-samples/<name>/):
    uv --config-file ../../uv.toml sync
    uv --config-file ../../uv.toml run <snake_name>
"""
import argparse
from pathlib import Path

from xr_ai_launcher import Process, run_stack
from xr_ai_logging import setup_logging

_BASE = Path(__file__).resolve().parent
_LIVEKIT_CONFIG = Path("../../services/livekit-server/sample_livekit_server.yaml")
_WEB_FRONTEND_CONFIG = Path("../../services/web-frontend/web_frontend.yaml")

PROCESSES = [
    Process(
        "hub",
        "../../services/device-io-hub",
        "device_io_hub",
        config="yaml/device_io_hub.yaml",
    ),
    Process(
        "worker",
        "worker",
        "<snake_name>_worker",
        config="yaml/<snake_name>_worker.yaml",
    ),
]


def run() -> None:
    parser = argparse.ArgumentParser()
    livekit = parser.add_mutually_exclusive_group()
    livekit.add_argument(
        "--livekit-config", metavar="PATH", type=lambda value: Path(value).expanduser().resolve(),
        help="launch LiveKit with this YAML (relative to launch directory)",
    )
    livekit.add_argument(
        "--no-local-livekit", dest="livekit_config", action="store_const", const=None,
        help="skip local LiveKit and use the hub YAML lk_internal_url and lk_token_url",
    )
    frontend = parser.add_mutually_exclusive_group()
    frontend.add_argument(
        "--frontend-config", metavar="PATH", type=lambda value: Path(value).expanduser().resolve(),
        help="launch the web frontend with this YAML (relative to launch directory)",
    )
    frontend.add_argument(
        "--no-web-frontend", dest="frontend_config", action="store_const", const=None,
        help="leave web frontend startup to the deployment",
    )
    parser.set_defaults(livekit_config=_LIVEKIT_CONFIG, frontend_config=_WEB_FRONTEND_CONFIG)
    args = parser.parse_args()
    setup_logging("orchestrator", namespace="<kebab-name>")
    processes = list(PROCESSES)
    if args.livekit_config is not None:
        processes.insert(0, Process(
            "livekit", "../../services/livekit-server", "livekit_server",
            config=args.livekit_config,
        ))
    if args.frontend_config is not None:
        processes.append(Process(
            "web-frontend", "../../services/web-frontend", "web_frontend",
            config=args.frontend_config,
        ))
    run_stack(processes, _BASE)


if __name__ == "__main__":
    run()
```

The orchestrator declares LiveKit before the hub and the web frontend last.
`--livekit-config` and `--frontend-config` replace the service YAML, and
`--no-local-livekit` and `--no-web-frontend` skip that process.

Copy the hub YAML from a stock sample and keep `enable_web_server: false`. For a
CloudXR browser sample, use frontend YAML that declares the CloudXR WebSocket
route and browser defaults.

## Raw-IPC worker `<snake_name>_worker/__main__.py`

Use this template when the worker talks directly to `ProcessorEndpoint`. Native
voice workers keep argument parsing in `__main__.py` and delegate composition
to sibling `app.py` and `config.py` modules. For current voice-and-vision
composition, refer to {doc}`conversation-example </reference/conversation-example>`;
the following linked worker is the deprecated Simple VLM implementation. Refer to
[`simple-vlm-example`](https://github.com/NVIDIA/xr-ai/tree/main/agent-samples/simple-vlm-example/worker/simple_vlm_example_worker/)
for that shape. Fill in the sections marked `# ← FILL IN`.

```text
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
<Name> agent worker — <one-line description>.

Launched as a subprocess by ``uv run <snake_name>`` (the orchestrator).
Do not run this directly.

Protocol                            # ← include only if the worker sends or receives data messages
--------
Client → agent  (topic "<in.topic>"):
    <description>

Agent → client  (topic "<out.topic>"):
    <description>

Environment                         # ← include only if env vars are read
-----------
    ENV_VAR   description (default: value)
"""
from __future__ import annotations

import argparse
import asyncio
import logging
import signal
from pathlib import Path

from xr_ai_hub import (          # ← import only what you use
    AudioChunk, DataMessage, FrameSignal, ParticipantEvent, ProcessorEndpoint,
    Subscribe,                     # ← only needed when scoping subscriptions
)
from xr_ai_logging import setup_logging

log = logging.getLogger("<snake_name>")

_HUB_PUB  = "ipc:///tmp/xr_hub_pub"
_HUB_PUSH = "ipc:///tmp/xr_hub_in"


class <CamelName>Agent:            # ← FILL IN agent logic

    def __init__(self) -> None:
        self._ep = ProcessorEndpoint(sub_addr=_HUB_PUB, push_addr=_HUB_PUSH)
        self._ep_task: asyncio.Task[None] | None = None
        self._ep.on_frame(self._on_frame)       # ← remove callbacks you don't use
        self._ep.on_audio(self._on_audio)
        self._ep.on_data(self._on_data)
        self._ep.on_participant(self._on_participant)

    # ── callbacks ─────────────────────────────────────────────────────────────

    async def _on_frame(self, sig: FrameSignal) -> None: ...
    async def _on_audio(self, chunk: AudioChunk) -> None: ...
    async def _on_data(self, msg: DataMessage) -> None: ...
    async def _on_participant(self, event: ParticipantEvent) -> None: ...

    # ── lifecycle ─────────────────────────────────────────────────────────────

    async def run(self, ready_file: Path | None = None) -> None:
        # ← start any application background tasks before the endpoint task
        self._ep_task = asyncio.create_task(self._ep.run(), name="hub-endpoint")
        try:
            await self._ep.wait_until_running()
            if ready_file:
                ready_file.touch()
            await self._ep_task
        except asyncio.CancelledError:
            if asyncio.current_task().cancelling():
                raise
            # ignored: shutdown cancelled the child receive loop.
        finally:
            self._ep_task.cancel()
            await asyncio.gather(self._ep_task, return_exceptions=True)
            self._ep_task = None
            # ← cancel and await application background tasks before closing IPC
            self._ep.stop()
            self._ep.close()

    def shutdown(self) -> None:
        # Closing sockets is deferred until the receive loop has unwound.
        if self._ep_task:
            self._ep_task.cancel()


async def main(ready_file: Path | None = None) -> None:
    setup_logging("worker")

    agent = <CamelName>Agent()

    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, agent.shutdown)

    log.info("<snake_name> connecting  sub=%s  push=%s", _HUB_PUB, _HUB_PUSH)
    try:
        await agent.run(ready_file=ready_file)
    finally:
        agent.shutdown()


def run() -> None:
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("--ready-file", type=Path, default=None)
    ns, _ = p.parse_known_args()
    asyncio.run(main(ready_file=ns.ready_file))


if __name__ == "__main__":
    run()
```
