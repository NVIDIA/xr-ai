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
| Application script | `main.py` | `simple-vlm-example/main.py` |
| Model launcher script | `model-servers/main.py` | `simple-vlm-example/model-servers/main.py` |
| Application code | `<snake_name>/` | `simple_vlm_example/` |
| Application settings | `yaml/<snake_name>.yaml` | `yaml/simple_vlm_example.yaml` |
| Agent class | `<CamelName>Agent` | `SimpleVlmAgent` |
| Log file | `app.log` | `app.log` |
| pyproject name (app) | `"<kebab-name>"` | `"simple-vlm-example"` |

## Directory layout

Keep the inline application in a named Python package beside `main.py`.
Generate and commit each project’s `uv.lock` with `uv lock` from the application
and model launcher directories after editing their dependencies.
Run the entry point directly from source with the sample's uv environment.

```
agent-samples/<name>/
├── pyproject.toml                  ← application dependencies
├── main.py                         ← manage dependencies and run the app
├── model-servers/
│   ├── pyproject.toml              ← model launcher development dependencies
│   ├── main.py                     ← select a hardware profile and start installed commands
│   └── yaml/<profile>.yaml         ← hardware overrides keyed by model command
├── yaml/                           ← all YAML configs for this sample
│   ├── device_io_hub.yaml
│   ├── <snake_name>.yaml           ← application settings
│   ├── <command>.yaml              ← one per launchable process
│   ├── models.json                 ← adapter and endpoint specs; optional deployment metadata
│   └── …
└── <snake_name>/
    ├── __init__.py                 ← package marker
    ├── app.py                      ← application coroutine
    ├── config.py                   ← AppConfig and configuration loading
    └── …                           ← workflow modules and prompts
```

`yaml/models.json` names the logical models the application needs (`llm`,
`vlm`, `stt`, `tts`, or any sample-specific name). Each role composes an
adapter and endpoint spec, with optional deployment metadata. Consumer samples
omit `deployment` and connect to configured endpoints. A sample-local
`model-servers/` convenience launcher declares the required local servers
separately. The sample selects a hardware profile, then passes each command
its own overrides. A built-in model service applies those overrides to
`services/<service>/<package>/default.yaml`. For startup probes, refer to
{py:class}`~xr_ai_voice.VoiceAgent` and {ref}`consumer-model-readiness`.
Application-only profiles may remain in the legacy flat JSON or YAML shape.
A profile read through the generic launcher deployment loaders requires
the wrapped nested JSON shape including deployment metadata. The application
passes either form to `load_models_config(...)` and constructs services with `make_llm`, `make_vlm`,
`make_stt`, or `make_tts` from `xr_ai_models`. Schema, preset
table, compatibility formats, and the profile contract are in
{doc}`/reference/agent-sdk-models`. To reuse a customized local stack, follow
{doc}`Customizing model servers <customizing-model-servers>`.

Put the application coroutine in `app.py` so the source entry point can
import it. Name the coroutine for the work it does, such as
`monitor_instruments` in the lab sample. Keep argument parsing in `main.py`.

| File | Responsibility |
|---|---|
| `main.py` | Argument parsing and delegation to the application lifecycle |
| `app.py` | Dependency construction and native function and runtime composition |
| `config.py` | Typed configuration loading and path resolution |
| `prompts/` | Package-owned prompt resources |

## Sample README and configuration guide

Give the sample README enough information for a first successful local edit:

- describe what the sample does and which processes or shared models it uses;
- show how to run `uv run --locked python main.py` in the model and app directories;
- add a compact **Configure** section that maps the sample-owned YAML and JSON
  files to their common settings and shows one representative YAML change;
- link to the sample's canonical guide and generated configuration reference.

Keep the corresponding `docs/source/` guide complete. The guide explains how
the launcher selects the files, path and environment precedence, restart
behavior, the responsibility of each configuration file, and the boundary
between a sample endpoint change and a model-server configuration change. Exact
field values and field-level guidance stay beside the checked-in YAML or JSON.
Refer to {doc}`/reference/configuration` for the rendered reference.

## Application `pyproject.toml`

Declare the SDK libraries and sample helpers the app imports in the sample's
`pyproject.toml`. Keep the application and model launcher as source scripts.
Checkout service commands prepare their own environments.

```text
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

[project]
name = "<kebab-name>"
version = "0.1.0"
description = "<One-line description of the sample experience>"
requires-python = ">=3.11,<3.15"
dependencies = [
    "xr-ai-launcher",
    "xr-ai-services",
    "xr-ai-logging",
    "xr-ai-hub-client",
    "xr-ai-sample-helpers",
]

[tool.uv.sources]
xr-ai-launcher = { path = "../../utils/xr-ai-launcher", editable = true }
xr-ai-services = { path = "../../services/xr-ai-services", editable = true }
xr-ai-logging  = { path = "../../utils/xr-ai-logging", editable = true }
xr-ai-hub-client = { path = "../../agent-sdk/xr-ai-hub", editable = true }
xr-ai-sample-helpers = { path = "../sample-helpers", editable = true }
```

## Shared sample helpers

`agent-samples/sample-helpers/pyproject.toml` defines the private
`xr-ai-sample-helpers` distribution. The application uses the editable
path `../sample-helpers`. In the model launcher's `model-servers/pyproject.toml`,
include `xr-ai-sample-helpers[profiles]` in `dependencies` to get YAML profile
support, and declare the helper source.

```toml
[tool.uv.sources]
xr-ai-sample-helpers = { path = "../../sample-helpers", editable = true }
```

Model launchers import `temporary_service_configs` from
`xr_ai_sample_helpers.service_config_overrides` and `run_with_signal_shutdown` from
`xr_ai_launcher`. Keep the CLI options first in `parse_args`. In
`run_model_servers`, select the hardware profile and declare the processes
beside the temporary overrides and `run_stack` scope. Have `main` parse the
arguments, await `run_model_servers` and report invalid profiles.
The helpers stay with the sample source.
Refer to {doc}`building-your-app` for carrying them into a standalone sample
that installs the SDK from wheels.

## Application `main.py`

Put the source entry point beside the sample's `yaml/` directory. Show CLI
options first in `parse_args`. Keep service declarations and the inline
application call together in `run_sample`. Use `main` for parsing, validation,
logging and readiness setup.

This example uses the Simple VLM application package. Adapt its configuration and
coroutine to the work your sample performs.

```python
import argparse
from pathlib import Path

import xr_ai_services
from xr_ai_launcher import Process, run_stack, run_with_signal_shutdown
from xr_ai_logging import setup_logging
from xr_ai_sample_helpers.readiness import serve_readiness

_BASE = Path(__file__).resolve().parent


def parse_args(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--health-port", type=int)
    parser.add_argument("--session-recording", action="store_true")
    return parser.parse_args(argv)


async def run_sample(args, log_file, app_ready):
    hub_config = _BASE / "yaml/device_io_hub.yaml"
    processes = [Process("hub", xr_ai_services.device_io_hub(), config=hub_config)]
    if args.session_recording:
        processes.append(Process("capture", xr_ai_services.device_io_capture(), config=_BASE / "yaml/media_capture.yaml"))
    async with run_stack(processes), app_ready() as ready_file:
        from simple_vlm_example.app import answer_visual_questions
        from simple_vlm_example.config import load_config

        config = load_config(_BASE / "yaml/simple_vlm_example.yaml")
        await answer_visual_questions(config, ready_file=ready_file, _log_file=log_file)


async def main(argv=None):
    args = parse_args(argv)
    log_file = setup_logging("app", namespace="simple-vlm-example")
    with serve_readiness(args.health_port) as app_ready:
        await run_sample(args, log_file, app_ready)


if __name__ == "__main__":
    run_with_signal_shutdown(main())
```

Both sample apps and model launchers use `run_with_signal_shutdown(main())`.
Ctrl+C and SIGTERM request shutdown once, allowing cleanup to finish even if
another signal arrives. Enter the app readiness scope after `run_stack` so it
clears readiness before the launcher stops the services. Refer to
{ref}`foreground-stack-health` for the sample's HTTP contract.

## Raw-IPC app `<snake_name>/app.py`

Use this template when the application talks directly to `ProcessorEndpoint`. Native
voice apps compose their runtime in `app.py` and load app settings through
`config.py`. For current voice-and-vision composition, refer to
{doc}`conversation-example </reference/conversation-example>`. Fill in the
sections marked `# ← FILL IN`.

```text
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
<Name> application — <one-line description>.

Imported by the sample entry point.

Protocol                            # ← include only if the application sends or receives data messages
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

import asyncio
import logging
from pathlib import Path

from xr_ai_hub import (          # ← import only what you use
    AudioChunk, DataMessage, FrameSignal, ParticipantEvent, ProcessorEndpoint,
    Subscribe,                     # ← only needed when scoping subscriptions
)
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


async def monitor_instruments(*, ready_file: Path | None = None) -> None:
    agent = <CamelName>Agent()
    log.info("<snake_name> connecting  sub=%s  push=%s", _HUB_PUB, _HUB_PUSH)
    await agent.run(ready_file=ready_file)
```
