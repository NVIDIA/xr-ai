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
Reasoner handles image inference. The sample starts its hub and runs the monitor and event viewer inline. It
uses STT, TTS, LLM, and VLM endpoints from the separately launched model stack.

## Configure

Edit the sample-owned files before starting the stack; the launcher reads them
automatically:

| File | Common changes |
|---|---|
| `yaml/lab_instrument_monitoring.yaml` | Monitor cadence, lost-device timeout, frame freshness, VAD, artifacts, and event-viewer port and history |
| `yaml/device_map.yaml` | QR or ArUco identifiers and their instrument names |
| `yaml/voice_gate.yaml` | Wake phrases, listening chime, and follow-up window |
| `yaml/models.json` | Reused model adapters and endpoint addresses |
| `yaml/media_capture.yaml` | Opt-in session recording output, NVENC, audio, captions, and retention |
| `yaml/device_io_hub.yaml` | Room, ports, web client, and network behavior |

For example, change the two monitoring intervals without changing app code:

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

Configure model credentials, then start the local models in
`agent-samples/lab-instrument-monitoring/model-servers/`. Each service prepares its own environment with `uv`.

```bash
uv run python main.py
```

Wait for readiness and leave the launcher running. In a second terminal,
start the app in `agent-samples/lab-instrument-monitoring/`.

```bash
uv run python main.py
```

To record a demo session, use:

```bash
uv run python main.py --session-recording
```

Refer to the [session recording guide](https://nvidia.github.io/xr-ai/latest/reference/lab-instrument-monitoring.html#opt-in-session-capture)
for output and encoding requirements.

To make the unauthenticated event viewer reachable from a trusted private
network, use this alternative sample command:

```bash
uv run python main.py --expose-web-events
```

Connect with the authenticated URL and token printed by DeviceIOHub. Durable
JSONL output is written under `artifacts/`, and the bounded live event viewer
is available at `http://127.0.0.1:8092` by default.

Press Ctrl+C in the agent terminal to stop the sample. When finished with the
models, press Ctrl+C in the model terminal.

<!-- Compatibility anchors for headings consolidated into the documentation. -->
<a id="file-outputs"></a><a id="foreground-routing-eval"></a>

Refer to the
[sample reference](https://nvidia.github.io/xr-ai/latest/reference/lab-instrument-monitoring.html)
for architecture, privacy and output contracts, marker setup, configuration,
and evaluation instructions.

Speech benchmark inputs live in [`eval/speech/`](eval/speech/). See
[Measure sample speech performance](https://nvidia.github.io/xr-ai/latest/guides/evaluating-sample-models.html)
for the shared runner and required services.
