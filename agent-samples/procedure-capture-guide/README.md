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
procedure_capture_guide/        Capture and guide agents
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

Configure model credentials, then start the local models in
`agent-samples/procedure-capture-guide/model-servers/`. Each service prepares its own environment with `uv`.

```bash
uv run python main.py
```

Wait for readiness and leave the launcher running. In a second terminal,
start the app in `agent-samples/procedure-capture-guide/`.

```bash
uv run python main.py --mode capture
```

Capture is the default mode.

Open the authenticated web-client URL printed by the hub and connect. Enable
the microphone and use live video or on-demand image capture. Say **start
capture**, narrate the demonstration, then say **stop capture**. Repeat
these commands to record another task without reconnecting. The app announces
"Capture started." and "Capture stopped." Media-quality notifications can be
spoken during recording; finalization is silent.
Before recording, optionally say **check setup** for a spoken frame-rate
and resolution report. See the
[media-check reference](https://nvidia.github.io/xr-ai/latest/reference/procedure-capture-guide.html#optional-setup-check-and-recording-alerts).
On connection, the app explains the commands once.
Other speech while idle does not trigger a reply.

The capture YAML’s `artifacts_dir` sets the output root. By default, the app
saves frames, captions, transcript and summary in `artifacts/sessions/<session-id>/`.
To override the location for a run, launch with
`uv run python main.py --mode capture --output-root PATH`.

From the sample directory, test guide mode with the included chamomile tea example.

```bash
uv run python main.py --mode guide example-guides/tea-making/guide.yaml
```

Use tea labeled chamomile, boiling water, a five-minute steep, and a kettle
or thermometer that shows the current water temperature. For another locally
reviewed guide, pass its YAML file path, such as `assemble-toy-guide/guide.yaml`,
or a directory containing exactly one top-level YAML file.
Relative guide paths resolve from the sample directory. Relative `--output-root`
paths resolve from the launch directory. Use an absolute path to select a file elsewhere. Quote paths
containing spaces.
Generated guides and their review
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
uv run python main.py --mode capture --session-recording
uv run python main.py --mode guide example-guides/tea-making/guide.yaml --session-recording
```

In capture mode, this flag can also be combined with `--output-root PATH`. Refer to the
[session recording guide](https://nvidia.github.io/xr-ai/latest/reference/procedure-capture-guide.html#session-recording)
for output locations and encoding requirements.

Press Ctrl+C in the agent terminal to stop the sample. When finished with the
models, press Ctrl+C in the model terminal.

## Configure

| File | Common settings |
|---|---|
| `yaml/procedure_capture_guide.yaml` | Shared frame and speech detection settings; capture configuration path |
| `yaml/capture-agent-config.yaml` | Sampling rate, caption interval, and media-alert repeat interval |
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

Speech benchmark inputs live in [`evaluation/speech/`](evaluation/speech/). See
[Measure sample speech performance](https://nvidia.github.io/xr-ai/latest/guides/evaluating-sample-models.html)
for the shared runner.
