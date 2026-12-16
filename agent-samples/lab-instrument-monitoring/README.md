<!--
  SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
  SPDX-License-Identifier: Apache-2.0
-->

# Lab instrument monitoring

This sample combines foreground voice and text assistance with participant-
controlled background observation. A separate QR and ArUco monitor associates
camera readings with instruments, reports meaningful changes, and records
durable participant-scoped output.

Nemotron-3 Nano Omni handles foreground tool routing, while Cosmos3 Nano
Reasoner handles image inference. The sample launches its hub, worker, and
application-specific processes, but reuses STT, TTS, LLM, and VLM endpoints
from the sample's local model stack.

## Configure

Edit the sample-owned files before starting the stack; the launcher reads them
automatically:

| File | Common changes |
|---|---|
| `yaml/lab_instrument_monitoring_worker.yaml` | Monitor cadence, lost-device timeout, frame freshness, VAD, artifacts, and event-viewer port and history |
| `yaml/device_map.yaml` | QR or ArUco identifiers and their instrument names |
| `yaml/voice_gate.yaml` | Wake phrases, listening chime, and follow-up window |
| `yaml/models.json` | Reused model adapters and endpoint addresses |
| `yaml/media_capture.yaml` | Opt-in session recording output, NVENC, audio, captions, and retention |
| `yaml/device_io_hub.yaml` | Room, ports, web client, and network behavior |

For example, change the two monitoring intervals without changing worker code:

```yaml
monitor_interval_s: 2.0
instrument_monitor_interval_s: 2.0
```

Restart the sample after an edit. Use `--expose-web-events` to change the
event-viewer bind address; that option overrides the YAML host. Refer to the
[sample configuration guide](https://nvidia.github.io/xr-ai/latest/reference/lab-instrument-monitoring.html#configuration)
for how the files fit together and to the generated
[configuration reference](https://nvidia.github.io/xr-ai/latest/reference/configuration.html) for
every checked-in field and example value.

## Run

[Start LiveKit](https://nvidia.github.io/xr-ai/latest/getting_started/quickstart.html#start-livekit-server)
before launching the sample. For a local server, run
`uv run --project ../../services/livekit-server livekit_server --dev` from the
sample directory in a separate terminal. The shipped sample config uses the
local dev credentials and serves clients on loopback. For clients on another
machine, follow the
[configured LiveKit server setup](https://nvidia.github.io/xr-ai/latest/getting_started/quickstart.html#configured-livekit-server).
Start the bundled server without `--dev` and use its configured credentials in
the sample launch environment.

Run all commands from `agent-samples/lab-instrument-monitoring/`. Start the
local models first:

```bash
uv run --project model-servers lab_instrument_monitoring_model_servers
```

Wait for the launcher to report that all processes are ready and return. Then
start the sample from the same terminal:

```bash
uv sync
uv run lab_instrument_monitoring
```

Alternatively, run the source file directly after synchronization:

```bash
uv run main.py
```

To record a demo session, use:

```bash
uv run lab_instrument_monitoring --session-recording
```

Refer to the [session recording guide](https://nvidia.github.io/xr-ai/latest/reference/lab-instrument-monitoring.html#opt-in-session-capture)
for output and encoding requirements.

To make the unauthenticated event viewer reachable from a trusted private
network, use this alternative sample command:

```bash
uv run lab_instrument_monitoring --expose-web-events
```

Connect using the hub URL and a token from its `/token` endpoint. Durable
JSONL output is written below `artifacts/`, and the bounded live event viewer
is available at `http://127.0.0.1:8092` by default.

The local models remain running after the sample stops. From this directory,
stop them with `uv run --project model-servers lab_instrument_monitoring_model_servers --stop`.

<!-- Compatibility anchors for headings consolidated into the documentation. -->
<a id="file-outputs"></a><a id="foreground-routing-eval"></a>

Refer to the
[sample reference](https://nvidia.github.io/xr-ai/latest/reference/lab-instrument-monitoring.html)
for architecture, privacy and output contracts, marker setup, configuration,
and evaluation instructions.
