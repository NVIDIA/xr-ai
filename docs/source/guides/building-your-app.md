<!--
  SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
  SPDX-License-Identifier: Apache-2.0
-->

# Build your application

## Overview

You can build an application in your own repository using installed packages.
Keep your source, service configurations and tests in that repository.
Provision service runtimes separately from the application SDK.

## Start from a sample

Use the {doc}`Conversation example </reference/conversation-example>` as a
starting point for voice and vision. Run it from the XR AI checkout using the
{doc}`quickstart </getting_started/quickstart>`, then move the workflow code,
application entry point, and configuration you need into your application
repository. Use `asyncio.run()` for an interactive entry point. If your
deployment stops the app with SIGTERM, give the entry point a handler that
cancels the main task so cleanup can finish.
Keep application-specific settings beside your source. If you run local models,
declare the services and select their configuration in your application.

If you carry over a sample entry point that imports `xr_ai_sample_helpers`, copy
`agent-samples/sample-helpers/` beside the sample directory, including its
`pyproject.toml`. The helper distribution, `xr-ai-sample-helpers`, stays
with the source. Resolve the SDK dependencies from the checkout or your own wheelhouse.

```text
my-project/
├── sample-helpers/
│   ├── pyproject.toml
│   └── xr_ai_sample_helpers/
└── my-sample/
    ├── pyproject.toml
    ├── main.py
    ├── my_sample/
    ├── yaml/
    └── model-servers/
        ├── pyproject.toml
        └── main.py
```

Use the editable source path `../sample-helpers` in the app's `pyproject.toml`
and `../../sample-helpers` in `model-servers/pyproject.toml`. For a model launcher
that uses the GPU profile helper, declare `xr-ai-sample-helpers[profiles]` in
its dependencies. When uv syncs each project, it makes the helpers available
through ordinary Python imports. Refer to {doc}`adding-a-sample` for the
dependency declarations.

## Install from a wheelhouse

The local prototype builds six first-party wheels from the checkout. On
Linux, run the first two commands from the repository root, then install
into your application's virtual environment.

```bash
WHEELHOUSE=$(mktemp -d)
python3 .github/scripts/build_service_wheels.py "$WHEELHOUSE"
python -m pip install --find-links "$WHEELHOUSE" 'xr-ai==0.1.0+hub'
python -m pip check
```

The local `xr-ai==0.1.0+hub` aggregate installs the launcher, GPU utilities,
logging, Hub client and the matching `xr-ai-services==0.1.0+hub` wheel.
The explicit version selects the bundle even if the ordinary package is
already installed. Import from the individual packages as usual. These
local versions are for the prototype wheelhouse. The Hub runtime requires
`uv`, a compatible installed Python and an index or populated cache for
third-party dependencies.

## Declare service runtimes

Install the SDK libraries your application imports into its environment.
In the checkout, declare editable source dependencies as the samples do.
Call `xr_ai_services.device_io_hub()` to locate the Hub in a checkout or installed bundle.
The path functions start no processes and report missing executables explicitly.
The ordinary `xr-ai-services` wheel contains path functions only. The local
wheelhouse builder adds the Hub command and its runtime dependencies to that wheel.

For services installed in separate environments, pass their absolute executable
paths. Provision credentials, drivers, weights and any container runtime required
by each service. Refer to the {doc}`system requirements </getting_started/requirements>`.

The application selects the service list and order, and can launch its own
source scripts with Python.
Each command must stay in the foreground,
create its ready file when usable and stop its own workers on shutdown.
The launcher monitors owned processes and stops them together on failure or
interruption. Leave external endpoints out of the list.

```python
import asyncio
import sys
from pathlib import Path

import xr_ai_services
from xr_ai_launcher import Process, run_stack


APP = Path(__file__).resolve().parent


async def start_services(profiles: Path, profile: str) -> None:
    folder = profiles / profile
    processes = [
        Process("hub", xr_ai_services.device_io_hub(), config=profiles / "hub.yaml"),
        Process("voice", "/opt/voice/bin/magpie_tts_server", config=folder / "voice.yaml"),
        Process(
            "intent",
            (sys.executable, str(APP / "model.py")),
            config=folder / "intent.yaml",
        ),
    ]
    async with run_stack(processes):
        await asyncio.Future()


if __name__ == "__main__":
    asyncio.run(start_services(APP / "profiles", "workstation"))
```

Replace the foreground wait with your agent coroutine when this process also
runs the application. Set application readiness after the stack enters and
your own initialization completes if your supervisor needs that signal.
Here `model.py` is a script supplied by the application.
Use a tuple of literal arguments for commands that need additional options.
Omit `config` to use a service's built-in defaults when available.
Refer to {doc}`/components/launcher-and-process-model` for readiness and shutdown.

Choose a hardware profile in the application. For example, select
`cpu/voice.yaml` or `workstation/voice.yaml` for the speech service and pass the
Hub its own `hub.yaml`. Pass absolute paths so launches are independent of the
working directory. The application can use the same protocol for an installed
custom model command. A built-in model service applies its YAML settings over
its packaged defaults. For example, `voice.yaml` can contain just `device: cpu`
when the default Magpie port and model are suitable. The application’s
`model.py` script defines its own file format. XR AI samples split a compact
YAML profile before calling `run_stack`. Customer applications can
pass their own files directly. Refer to {doc}`customizing-model-servers`.

## Run your application

Install the SDK libraries your code imports. Install separately
deployed service wheels into their target environments. With your SDK in
the app's `.venv`, run `uv run python main.py` from the application's source
directory. The application itself needs no wheel.

If uv needs to resolve the SDK from a local wheelhouse, set
`UV_FIND_LINKS` to its absolute path before running the app.

If you copied the sample's model launcher, start it in a separate terminal
with `uv run python main.py` from its `model-servers/` directory. Keep the checkout service executables available, or replace their declarations
with absolute paths to your separately provisioned runtimes.

In `model.py`, parse `--ready-file` and optionally `--config`. Initialize
inference and bind the listener before touching the ready file. Handle SIGINT and SIGTERM, close
owned resources on exit and fail startup if the requested address is busy.
For a new set of weights supported by an existing service, a dedicated YAML
file can suffice.

## Choose the layers your application needs

```{list-table}
:header-rows: 1
:widths: 35 65

* - Package
  - Use it for
* - {doc}`xr-ai-launcher </reference/python/xr_ai_launcher/index>`\
    Import: `xr_ai_launcher`\
    Source: `utils/xr-ai-launcher`
  - Process management for starting DeviceIOHub, workers, and application
    services in dependency order, with only `xr-ai-gpu` as a runtime dependency.
* - {doc}`xr-ai-services </reference/python/xr_ai_services/index>`\
    Import: `xr_ai_services`\
    Source: `services/xr-ai-services`
  - Absolute paths to built-in executables; missing service payloads fail explicitly.
* - {doc}`xr-ai-hub-client </reference/python/xr_ai_hub/index>`\
    Import: `xr_ai_hub`\
    Source: `agent-sdk/xr-ai-hub`
  - IPC with DeviceIOHub, participant events, data and audio messages, and live
    frame access.
* - {doc}`xr-ai-logging </reference/python/xr_ai_logging/index>`\
    Import: `xr_ai_logging`\
    Source: `utils/xr-ai-logging`
  - Shared logging setup used by the application and its services.
* - {doc}`xr-ai-models </reference/python/xr_ai_models/index>`\
    Import: `xr_ai_models`\
    Source: `agent-sdk/xr-ai-models`
  - Typed LLM, VLM, STT, TTS, and embedding clients selected from deployment
    profiles.
* - {doc}`xr-ai-agent-runtime </reference/python/xr_ai_runtime/index>`\
    Import: `xr_ai_runtime`\
    Source: `agent-sdk/xr-ai-runtime`
  - Typed agent lifecycle, registration, publication, and participant-scoped
    subscriptions.
* - {doc}`xr-ai-tools </reference/python/xr_ai_tools/index>`\
    Import: `xr_ai_tools`\
    Source: `agent-sdk/xr-ai-tools`
  - Typed `Tool` and `ToolSet` objects. Add `relay` for `run_tool_loop()`,
    `frames` for live-frame selection, and `vision` for VLM query tools.
* - {doc}`xr-ai-voice </reference/python/xr_ai_voice/index>`\
    Import: `xr_ai_voice`\
    Source: `agent-sdk/xr-ai-voice`
  - The `VoiceAgent` runtime for hub transport, STT, voice gating, TTS,
    interruption, readiness, and cleanup.
* - {doc}`xr-ai-voicegate </reference/python/xr_ai_voicegate/index>`\
    Import: `xr_ai_voicegate`\
    Source: `utils/xr-ai-voicegate`
  - Wake-phrase and follow-up-turn gating used by the copied voice application.
* - {doc}`xr-ai-web-events </reference/python/xr_ai_web_events/index>`\
    Import: `xr_ai_web_events`\
    Source: `agent-sdk/xr-ai-web-events`
  - A bounded browser view for compact application events explicitly selected
    by the application.
```

The distribution names, import names, and source directories are not always
identical. In particular, `xr-ai-hub-client` comes from
`agent-sdk/xr-ai-hub`, and `xr-ai-agent-runtime` comes from
`agent-sdk/xr-ai-runtime`. Refer to {doc}`/components/agent-sdk` for package
ownership boundaries and composition guidance.

## Verify without hardware

Install the SDK and services from non-editable wheels into a clean
environment. Clear `PYTHONPATH` and run the application script with local test
runtimes. Verify readiness,
a request for each endpoint, shutdown after Ctrl+C, and cleanup after an
occupied port or a child exit. Independently validate real models, drivers,
transport, containers and performance on the deployment machine.
