<!--
  SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
  SPDX-License-Identifier: Apache-2.0
-->

# Procedure capture and guidance

Record narrated demonstrations with spoken start and stop commands. The sample
saves sampled frames, visual captions, and narration as local evidence packets.
Guide mode provides spoken guidance and evidence checks for an approved local guide.

Guide mode is at an early stage of development. For a more comprehensive
example of procedural guidance, refer to the separate
[tea-making sample](https://nvidia.github.io/xr-ai/latest/reference/tea-making-sample.html).

To generate a guide from a captured packet, start with
`guide-generation-skills/SKILL.md`, which coordinates drafting, evaluation, and
revision. Refer to the
[guide-generation reference](https://nvidia.github.io/xr-ai/latest/reference/procedure-capture-guide.html#generate-a-draft-guide)
for the full request, the evaluation command, and the human-review checklist.

## Directory map

```text
main.py                         Sample launcher
worker/                         Capture and guide agents
yaml/                           Sample configuration
model-servers/                  Shared local model launcher
guide-generation-skills/        Coding-agent instructions and references
evaluation/
  capture/                      Caption evaluator and cases
  guide/                        Packet evaluator, shared harness, authoring probes
example-guides/tea-making/
  guide.yaml                    Maintained example procedure
  evaluation/                   Tea runners, fixtures/, and scenarios/
```

The skills invoke the checkout's evaluation tools; they do not contain a
separate implementation. Refer to the
[evaluation reference](https://nvidia.github.io/xr-ai/latest/reference/procedure-capture-guide.html#local-model-guide-evaluation)
for commands, coverage, and result interpretation.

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

Run all commands from `agent-samples/procedure-capture-guide/`. Start the sample's model
servers and wait for them to report ready:

```bash
uv run --project model-servers procedure_capture_guide_model_servers
```

Then start the sample from the same terminal:

```bash
uv sync
uv run main.py
```

Capture is the default mode; `--mode capture` selects it explicitly.
Alternatively, use the installed entry point:

```bash
uv run procedure_capture_guide --mode capture
```

Open the authenticated web-client URL printed by the hub and connect. Enable
the microphone and use live video or on-demand image capture. Say **start
capture**, narrate the demonstration, then say **stop capture**. Repeat
these commands to record another task without reconnecting. The worker announces
"Capture started." and "Capture stopped." Media-quality notifications can be
spoken during recording; finalization is silent.
Before recording, optionally say **check setup** for a spoken frame-rate
and resolution report. See the
[media-check reference](https://nvidia.github.io/xr-ai/latest/reference/procedure-capture-guide.html#optional-setup-check-and-recording-alerts).
On connection, the worker explains the commands once.
Other speech while idle does not trigger a reply.

Recorded procedures are saved under
`artifacts/sessions/<session-id>/` (frames, captions,
transcript, and summary). To choose another location, launch with
`uv run main.py --mode capture --output-root PATH`.

To test guide mode with the included chamomile tea example:

```bash
uv run main.py --mode guide example-guides/tea-making/guide.yaml
```

Use tea labeled chamomile, boiling water, a five-minute steep, and a kettle
or thermometer that shows the current water temperature. For another locally
reviewed guide, pass its YAML file path, such as `assemble-toy-guide/guide.yaml`,
or a directory containing exactly one top-level YAML file.
Relative paths resolve from this sample directory; absolute paths are also
supported. Quote paths containing spaces. Generated guides and their review
artifacts stay in local `<name>-guide/` directories; checked-in examples live
under `example-guides/`.
The guide must have `task.status: approved`. Guide mode uses the same model servers;
say **start guide** to begin and **stop guide** to cancel. Say **start guide**
again to begin a fresh run of the same command-line-selected guide.
Refer to the [guide reference](https://nvidia.github.io/xr-ai/latest/reference/procedure-capture-guide.html#follow-an-approved-guide)
for verification and step-advance controls. Capture mode and guide mode run separately.

To also record the whole participant session in either mode, independently of
spoken capture or guide commands, use:

```bash
uv run main.py --mode capture --session-recording
uv run main.py --mode guide example-guides/tea-making/guide.yaml --session-recording
```

In capture mode, this flag can also be combined with `--output-root PATH`. Refer to the
[session recording guide](https://nvidia.github.io/xr-ai/latest/reference/procedure-capture-guide.html#session-recording)
for output locations and encoding requirements.

Stop the sample with Ctrl+C. The shared models remain running; stop them with:

```bash
uv run --project model-servers procedure_capture_guide_model_servers --stop
```

## Configure

| File | Common settings |
|---|---|
| `yaml/worker.yaml` | Shared frame and speech detection settings; capture configuration path |
| `yaml/capture-agent-config.yaml` | Task output directory, sampling rate, caption interval, and media-alert repeat interval |
| `yaml/guide-agent-config.yaml` | Visual verification timeout |
| `yaml/media_capture.yaml` | Opt-in session recording output and rendering profile |
| `yaml/models.json` | Client adapters and endpoints for batch STT, LLM, VLM, and acknowledgement TTS |
| `model-servers/yaml/<gpu-profile>.yaml` | Local model-server GPU placement and workload budgets |
| `yaml/voice_gate.yaml` | Shared wake-word-free speech input for capture and guide |
| `yaml/device_io_hub.yaml` | Room, ports, and web client |

For example, change the minimum interval between audio alerts for the same media
condition in `yaml/capture-agent-config.yaml`:

```yaml
quality:
  repeat_interval_s: 10
```

Restart the sample after configuration changes. Refer to the
[sample configuration guide](https://nvidia.github.io/xr-ai/latest/reference/procedure-capture-guide.html#composition-and-configuration)
for recording boundaries, output files, prerequisites, and limitations.
Refer to the generated
[configuration reference](https://nvidia.github.io/xr-ai/latest/reference/configuration.html)
for every checked-in field.
