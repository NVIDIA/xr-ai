<!--
  SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
  SPDX-License-Identifier: Apache-2.0
-->

# Launcher and process model

## Overview

The sample's `main.py` runs its application logic in the foreground. It opens
one `async with run_stack(...)` scope for the services it needs. The application
runs after those services signal readiness and can finish its cleanup while
they are still available. A separately started model launcher keeps its own
scope open across application restarts.

## Declare the application stack

The sample's `pyproject.toml` declares the SDK dependencies and the private
editable helper project in `agent-samples/sample-helpers/`. Its application
package is a source directory beside `main.py`. The model launcher has its
own environment and imports the same local helper package. DeviceIOHub,
optional capture and capabilities such as the XR Render scene are separate
commands. The launcher does not install those runtimes into the application.

From a checkout, run these commands in separate terminals, starting models
first.

```bash
# First terminal, from the repository root
cd agent-samples/conversation-example/model-servers
uv run --locked python main.py

# Second terminal, from the repository root
cd agent-samples/conversation-example
uv run --locked python main.py --health-port 8093
```

Both entry points call `xr_ai_services` functions to locate built-in executables.

Each service entry, such as `services/device-io-hub/bin/device_io_hub`,
names its own project and console script. All entries share
`services/launch_service.py`. This standard-library helper prepares the
project's independent environment with `uv`, preserves extra packages already
installed there, then replaces itself with the
installed console command. Setup errors stop the launch. A separately
installed service console script needs neither this checkout nor `uv`.

Samples may add capability or eval sub-projects. Each sample's `model-servers/`
project is a separate inference launcher. The sample selects a GPU profile
and writes each nonempty service section to a temporary file. The generic
launcher only passes the file path. Each built-in model service loads and
validates its own settings. Refer to
{doc}`/guides/customizing-model-servers` for configuration and
startup, shutdown, and sample-switching workflows.

**Configuration convention** — the YAML configuration path for each process is declared
explicitly in the application's service list via the `config=` field of
`Process`. The launcher passes it as `--config <path>` to the subprocess.
Application and service configuration normally lives in the sample's `yaml/`
directory. A capability sub-project may keep its configuration beside that
project, such as `xr-render-demo/scene/scene_service.yaml`. Omit `config=` for
processes that use their own internal defaults.

Samples that support interchangeable local and hosted models may set
`models_config` in the application YAML. The SDK's `load_models_config()`
accepts omitted `deployment` metadata and defaults it to external ownership.
Consumer samples declare only application dependencies and connect to
the configured endpoints; their launchers do not read model profiles.

Launcher profile loaders require the wrapped JSON form with `adapter`,
`endpoint`, and `deployment` objects for each model. `load_model_deployment()`
reads the profile selected by the application YAML, while `load_deployment_profile()`
reads a profile path directly. Both use only the standard library and expose
deployment metadata and credential requirements. The sample-local model
launchers declare their service lists directly and do not use these loaders.
Explicit reused and external deployment entries remain accepted by the loaders. Refer to
{ref}`model profile formats <deployment-profiles>` for the application and launcher
requirements.

An independent application can launch an installed command and a custom
model together. This example receives the application's existing coroutine
function as `serve` and runs it directly in the application process.

```python
from pathlib import Path

import xr_ai_services
from xr_ai_launcher import Process, run_stack, run_with_signal_shutdown


async def main(serve):
    config = Path("/etc/my-app")
    services = [
        Process("hub", xr_ai_services.device_io_hub(), config=config / "hub.yaml"),
        Process("model", ("/opt/intent/bin/customer_model", "--device", "cuda"),
                config=config / "model.yaml"),
    ]
    async with run_stack(services):
        await serve()


def run(serve):
    run_with_signal_shutdown(main(serve))
```

The application calls `xr_ai_services` to locate a built-in executable in
the checkout. A missing service fails explicitly. For separately installed services,
pass an absolute executable path as a string or `Path`. If you need arguments,
pass a tuple starting with that path and followed by argument strings.
The launcher never searches `PATH`. A console script selects the interpreter
that installed it. The launcher inherits the
working directory and resolves relative config paths against an explicit
`base`. Each service decides which settings it requires, how to load defaults
and when it can accept requests.

## Rules

- Start dependencies in order. A `Parallel` group starts together and the next
  item waits for every member.
- Each child accepts `--ready-file PATH` and creates the file only after
  initialization. It stays in the foreground and owns its own resources.
- For a Unix CLI, call `run_with_signal_shutdown(main())` on the main thread
  outside a running event loop. SIGINT and SIGTERM cover setup as well as the
  stack. Signals and child failures request cancellation once on the same
  task. Put application cleanup inside the stack scope, while dependencies
  are available. Starting another stack on that task during shutdown raises
  `asyncio.CancelledError`.
- If you already manage the loop, use `run_stack` directly inside your
  coroutine. For example, `asyncio.run(main(serve))` leaves signal policy
  with the caller. The stack itself installs no signal handlers.
- Leave external endpoints out of the launch list or use
  `launch_mode="reuse"` to declare a dependency that the launcher leaves under
  operator control.

(consumer-model-readiness)=
## Consumer model readiness

Application readiness reports local initialization. Batch STT, TTS, LLM,
and VLM health checks require explicit probes. Start the
sample's foreground model launcher and wait for model readiness before starting
the sample in another terminal. For external endpoints, provision and validate
them before starting the sample.

`VoiceAgent` waits for explicitly supplied `probes`. It also selects the
configured speaker ASR backend; `speaker.backend: required` waits for that
service before reporting readiness. Endpoint `readiness` and `health_path` settings
control explicit `health()` calls.
Applications that need batch STT and TTS health checks can pass
`probes={"stt": stt.health, "tts": tts.health}` to `VoiceAgent`.

{doc}`Simple VLM </reference/simple-vlm-example>` performs a streaming image
warmup, and {doc}`XR Render </reference/xr-render-demo>` performs an LLM warmup,
including for hosted LLMs. Tea making checks its RAG capability and
{ref}`embedding health <rag-embedding-health>`. These application-specific
checks can delay readiness independently of the voice runtime.

## Serial and parallel items

Use `Process` for one service and `Parallel` for independent services. In a
checkout, the following dependencies start after the Hub.

```python
import xr_ai_services
from xr_ai_launcher import Parallel, Process

services = [
    Process("hub", xr_ai_services.device_io_hub()),
    Parallel([
        Process("video-memory", xr_ai_services.video_memory_service(), config="/etc/my-app/video.yaml"),
        Process("rag", xr_ai_services.rag_service(), config="/etc/my-app/rag.yaml"),
    ]),
]
```

## How `run_stack` works

The launcher starts each direct child in a separate session to isolate
terminal signals. It appends `--config PATH` when supplied and always passes
a fresh `--ready-file PATH`. While it waits, it reports pending names every five
seconds and watches every previously launched service for exits. Startup can
be bounded by the caller with `asyncio.timeout`.

### The `--ready-file` protocol

Each service creates its marker when usable, for example after a model
warm-up and listener startup. The launcher enters the application scope only
once every marker exists. Service exits during startup abort the launch.
An exit during application execution interrupts the scope through asyncio
cancellation. Use a `finally` block for app cleanup and allow cancellation to
propagate.

(foreground-stack-health)=
### Sample readiness endpoint

Pass the sample's `--health-port 8093` to expose
`http://127.0.0.1:8093/healthz`. The endpoint is disabled by default and binds
only to loopback. An invalid or occupied port fails before the sample starts
its services.

GET and HEAD return HTTP 503 during service startup and application
initialization. They return HTTP 200 after `run_stack` enters and the app
signals readiness. GET returns a JSON object with one field, `status`, set
to `ready` or `not_ready`. HEAD returns the same status code without a body.
The sample clears readiness when app execution unwinds, before the launcher
stops the supervised services.

The sample source owns this endpoint. When enabled, the sample passes a
readiness file to `VoiceAgent`, which creates it after the voice transport
starts. Applications using the SDK can report readiness through their own
mechanism. Entering `run_stack` confirms initialization of the services it
started.

### Ownership and shutdown

The default `launch_mode="own"` starts a new command. Reused commands remain
under operator control. Normal exit, cancellation and errors all stop owned
direct children with SIGTERM and allow up to 20 seconds before SIGKILL.
Each service must stop its own workers and containers. The launcher never
signals a listener based on its port, guesses descendants or kills a process
group. SIGKILL and crashes can prevent orderly cleanup.

To keep models running across app restarts, run the model launcher separately.
For an application that only hosts services, await `asyncio.Future()` inside
the scope until cancellation.

## Process failures

A failure summary identifies the command, service, supplied configuration,
exit status or spawn error and available run-log directory. The launcher
allows up to a second for pending child output before reporting a failure.
A spawn error preserves the original exception. A child exit raises
`subprocess.CalledProcessError`, even for an unexpected zero exit. At the CLI,
`run_with_signal_shutdown` maps zero to 1, preserves positive exit codes
and reports signal termination as 128 plus the signal number. A shutdown
signal alone returns normally. A child failure observed while the app
unwinds still determines the exit status.

## Adding a new managed process

Provide a foreground executable that implements the readiness protocol and
cleans up its own resources. Accept `--config PATH` if it takes configuration.
Declare the executable and its arguments in the application's ordered list.

## Shared `utils/` packages

The orchestrator's process management and several cross-cutting concerns live
in single-purpose packages under `utils/`. Each is small and narrowly scoped,
and most are deliberately dependency-light so they can be added to any
sub-project without dragging in a heavy dependency chain. Their public names,
signatures, types, defaults, fields, and method behavior are generated in the
{doc}`Python API reference </reference/python/index>`.

**`xr-ai-launcher`** — process management for the xr-ai stack: the `Process`,
`Parallel`, and `run_stack` API described above, plus helpers for CloudXR
environment setup, explicit credential checks, and GPU detection. Intentionally
based on the standard library and the dependency-free `xr-ai-gpu` utility so
it can be added to any sample without pulling in the dependency
chain of the processes it manages.

**`xr-ai-logging`** — shared loguru setup for the monorepo. Every process calls
`setup_logging()` once at startup to get a unified logging stack: a stderr sink
(level controlled by `XR_AI_VERBOSE`), a DEBUG file sink under
`/tmp/log_<namespace>_<timestamp>/`, and a stdlib bridge that routes records
emitted via `logging.getLogger(...)` into loguru. The launcher depends only on
`xr-ai-gpu` and uses standard-library logging; its records and the agent SDK's
records end up in the same sinks without either package importing loguru. The orchestrator
stamps namespace, timestamp, and root env vars so all spawned subprocesses write into
the same per-run folder.

**`xr-ai-vad`** — shared Silero-VAD utterance detector for agent workers. It
consumes int16 LE PCM audio and emits int16 PCM utterance bytes via an async
callback when speech ends, so workers get a single, consistent voice-activity
boundary without each re-implementing VAD.

**`xr-ai-voicegate`** — the speech-only opt-in gate shared by agent workers.
It owns the magic-phrase, follow-up, and STOP ladder, the lazy listening chime,
and the participant-joined greeting hook. Workers feed STT transcripts via
`feed` and register handlers for the events it emits (query, stop, phrase-only,
drop, participant-joined).

**`xr-ai-vllm`** supports two runtimes for inference services. The services use
Docker by default, with the image selected by `vllm_image`. Set
`vllm_backend: pip` in the service YAML to use the `vllm` CLI in the
wrapper's virtual environment. The Docker path works without a local
vLLM installation.

GPU hardware facts live in `xr-ai-gpu`, independently of application
orchestration. Launcher profile matching uses its strict full inventory with no
driver deadline. CloudXR uses its narrow PCI lookup with a five-second deadline
and continues without pinning on failure. vLLM retains its existing selected-GPU
queries and fallback behavior. Profile recommendations and environment
construction remain with their consuming packages.
