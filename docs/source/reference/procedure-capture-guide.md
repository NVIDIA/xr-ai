<!--
  SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
  SPDX-License-Identifier: Apache-2.0
-->

(task-capture)=
# Procedure capture and guidance

## Overview

Use this reference for applications that record task demonstrations and guide
users through approved procedures. It shows how to capture images and
narration, author a guide from the saved evidence, and run that guide with
spoken instructions and progress checks.

Guide mode is at an early stage of development. For a more comprehensive
example of procedural guidance, refer to the separate {doc}`tea-making-sample`.

## Run a demonstration

Run commands from `agent-samples/procedure-capture-guide/`:

```bash
uv run --locked --project model-servers procedure_capture_guide_model_servers
uv run --locked main.py --mode capture
```

The sample's `model-servers` launcher starts batch Parakeet STT on port 8103,
Pocket TTS on 8105, Nemotron Omni LLM on 8108, and Cosmos VLM on 8100.
Batch STT accepts narration without speaker enrollment. The capture worker uses
STT, TTS, and Cosmos; the LLM is available but does not participate in capture
or generate guides automatically. Guide mode uses Omni for guide questions and
model-driven observations, alongside the same STT, TTS, and Cosmos services.
The launcher combines shared server defaults with
`model-servers/yaml/<gpu-profile>.yaml`; use `--gpu-profile NAME` to select a
profile explicitly. The worker's `yaml/models.json` configures its client
adapters and endpoints, not server deployment. Keep those endpoints aligned
with server ports when changing configuration. Refer to
{doc}`/guides/customizing-model-servers` for the shared launch workflow.

Wait for the shared models to be ready before starting the sample. Open the
authenticated web-client URL printed by DeviceIOHub, enable the microphone,
and connect. Say **start capture**, demonstrate and narrate, then say
**stop capture**. Say **start capture** again for another task packet without
reconnecting. The worker logs each finalized packet's path and status.

Use live video or on-demand image capture. Speak commands directly, without a
wake phrase. After **start capture**, the worker says "Capture started."
and speaks media-quality notifications during recording when needed. After **stop capture**, it says
"Capture stopped." The evidence packet, transcript, and summary then finish
saving silently; processing errors are logged. Disconnecting finalizes the packet
without announcements.

On connection, capture mode offers **check setup**, **start capture**, and
**stop capture**. This welcome is only sent on connection. Other speech while idle does not trigger a reply,
and the welcome is not repeated after "Capture stopped."

To stop the sample, press Ctrl+C. The shared model servers remain running.
To stop the services selected by this sample's deployment:

```bash
uv run --locked --project model-servers procedure_capture_guide_model_servers --stop
```

Stop the model stack before changing server settings, switching samples, or
updating the checkout. If you changed ports in a GPU profile, pass the same
`--gpu-profile NAME` on stop.

## Output destination

Recorded procedures are saved under
`agent-samples/procedure-capture-guide/artifacts/sessions/<session-id>/` (frames, captions,
transcript, and summary).

Choose an output root at launch without editing configuration:

```bash
uv run --locked main.py --mode capture --output-root /path/to/task-evidence
```

Packets are saved under `PATH/sessions/<session-id>/`. Relative command-line
paths resolve against the launch directory; `~` is expanded. Without this option,
`artifacts_dir` from `yaml/capture-agent-config.yaml` is used, relative to that YAML. The override
does not relocate model or voice configuration and does not edit the YAML.

The sample saves JPEG snapshots and text evidence. Audio is transcribed by STT;
captions use the configured VLM, and recording acknowledgements use TTS. Refer to
{doc}`/getting_started/requirements` for model and hub deployment. The sample
does not require NVENC for its snapshots. Session recording is a separate opt-in
feature described below.

## Session recording

To record the whole participant connection in either mode, run:

```bash
uv run --locked main.py --mode capture --session-recording
uv run --locked main.py --mode guide example-guides/tea-making/guide.yaml --session-recording
```

The shared recorder starts immediately after DeviceIOHub and records participant
video, device and agent audio, and data-channel traffic from join to leave.
Recording continues while the selected agent is idle, capturing a demonstration,
or following a guide. **start capture** and **stop capture** control only procedure
packets; **start guide** and **stop guide** control only guided execution.
Neither pair starts or stops session recording, and enabling session recording
does not start either procedure mode's work. Guide mode still waits for **start guide**
and retains its verification and timer rules. Disconnecting closes the raw bundle
and then starts rendering while the recorder remains running.

`yaml/media_capture.yaml` selects `session_mode: participant` and the `demo`
profile. It saves recordings under
`~/.local/share/xr-ai/captures/procedure-capture-guide/` (not the capture
packets in `artifacts/sessions/`), retaining raw media and
rendering a captioned MP4 after disconnect. This option requires an NVIDIA GPU with NVENC support
and `ffmpeg` on `PATH`. Refer to {doc}`../components/server-runtime` for the shared
recorder's output and encoding contract.

For a captioned video, disconnect the client first and wait for the bundle's
`video/session.mp4` and its `renderings.captioned_mp4` manifest entry before
pressing Ctrl+C. Stack shutdown commits active raw bundles without starting new
renders. A render already running can also exceed the launcher's 20-second
shutdown timeout and be interrupted. For a completed raw-only bundle, use
[device_io_capture_render](../components/server-runtime.md#media-hub-session-capture)
to render it separately after the stack stops.

Session recordings have a separate retention policy: the shared recorder
automatically prunes the oldest completed bundles under `out_dir` to meet its
default **10 GiB** limit. Set `max_total_bytes` in `yaml/media_capture.yaml` to
change that limit; `0` disables automatic pruning. Copy recordings you need to
keep outside that directory, and monitor disk usage if pruning is disabled.
This policy does not prune procedure evidence packets.

The flag does not enable the client camera or microphone. Enable live video for
continuous camera recording. In capture mode, `--output-root` can be combined with this flag and
changes only the procedure-packet destination; configure session recording output
through `out_dir` in `yaml/media_capture.yaml`.

## Optional setup check and recording alerts

Before **start capture**, optionally say **check setup**. The worker reports the
latest received video frame rate, image resolution and estimated audio SNR as soon as earlier commands
are processed. For example, "Received video is 30.0 frames per second. Image
resolution is 1280 by 720 pixels. Estimated audio signal-to-noise ratio is 20 decibels."

Measurements use the existing `FrameSignal` callbacks: local arrival times give
frame rate, and the latest frame supplies dimensions. Setup does not wait for a
new sampling period, request snapshots, or create a recording. One recent frame
is enough for resolution; frame rate requires at least two. When frames have not
arrived for `quality.stall_s`, both setup measurements are reported as unavailable.
On-demand snapshots are not a continuous video stream and do not supply these
measurements. Enable live video to use the checks.

While capture is active, a separate monitor speaks these conditions:

| Condition | Default detection |
| --- | --- |
| Low frame rate | Received FPS is at or below 50% of a stable initial rate, measured over a 5-second window |
| Video stalled | A previously observed stream delivers no frames for 3 seconds. The warning says “Video frames have stopped arriving. Check the camera connection.” |
| Low resolution | A recent frame has a pixel count at or below 50% of the initial resolution; portrait rotation alone is not a drop |

There is no absolute minimum FPS or image dimension. A stable low-rate or
low-resolution stream does not trigger a drop warning. The initial FPS baseline
is the mean of three stable window estimates; resolution uses the first frame received after capture starts.
Both baselines persist across camera-track replacements within the recording.
The FPS window supports up to 120 seconds. At unusually high incoming rates,
the most recent 28,801 frames bound the measurement history. Warnings say the frame rate or resolution pixel
count has dropped by at least 50 percent (following the corresponding threshold if changed).

No frame-rate failure is inferred before the first frame arrives. Once a stream
has been observed, stopping it intentionally also produces a stall warning
while recording. These checks measure video delivery; they do not diagnose a
network condition.

Audio SNR uses the existing batch-STT Silero VAD windows, without additional
inference or a LiveKit status message. The worker keeps bounded power summaries,
not raw audio. Estimates finalize at the voice pipeline's actual utterance boundary,
including its length limit, and use the resulting transcript timestamp for matching.
If several utterances share a packet timestamp, their SNR is unavailable for setup
and narration. A later accepted utterance with a unique match can supply a fresh estimate.
Monitoring does not change narration timestamps. An accepted **check setup** utterance establishes the audio
baseline from speech power and preceding non-speech power. A brief quiet pause
before the command helps supply the noise reference. Setup replies immediately;
insufficient speech, missing noise, or a zero noise floor produces an unavailable
result instead of a numeric estimate. Speaker-ASR deployments do not provide
these VAD observations and therefore report audio SNR as unavailable.

During capture, accepted speech is compared against that setup baseline using a
fresh noise estimate. The default warning needs at least 3 seconds of accepted
speech at or below half the baseline signal-to-noise power ratio. A 50% drop in
this **linear ratio** is about 3 decibels, not half the baseline dB reading.
For example, a 20 dB baseline triggers at approximately 17 dB. The warning says
"Your audio signal-to-noise ratio has dropped by at least 50 percent since setup,
a decrease of 3 decibels. Move the microphone closer or reduce background noise."
The decibel decrease reflects the measured drop, rounded to a whole number.

Each threshold is independently configurable in `yaml/capture-agent-config.yaml`:

```yaml
quality:
  frame_rate_drop_ratio: 0.5
  resolution_drop_ratio: 0.5
  audio_snr_drop_ratio: 0.5
  repeat_interval_s: 10
```

These ratios specify the fraction remaining relative to the baseline: `0.25`
requires a 75% decrease, while `0.75` requires a 25% decrease. Video baselines
reset at capture start; the audio baseline persists from setup until a new setup
command, microphone change or participant reconnect. Without a valid setup audio
baseline there are no SNR warnings. Silence and unaccepted speech do not activate
an audio warning; measurements older than `audio_max_age_s` withdraw it. The
estimate describes received audio after any microphone processing, not calibrated
acoustic SNR or guaranteed transcription quality.

Conditions are evaluated once per second by default. Notifications never stop,
pause, or restart recording, change camera mode, or alter captioning. They wait
for ongoing speech, including the capture acknowledgement. Repeats replace an
unheard copy of the same warning batch; unrelated pending notices remain queued.
Recovery withdraws pending warnings about recovered conditions. Spoken feedback
uses the existing TTS and return-audio path.

`quality.repeat_interval_s` in `yaml/capture-agent-config.yaml` sets the minimum
interval between submissions for each condition independently, defaulting to
10 seconds:

- Resolution drops at 10 seconds: alerts at 10, 20, 30 seconds while it stays low.
- Frame rate drops at 15 seconds: alerts at 15, 25, 35 seconds independently.
- Both appear at 10 seconds: one combined announcement, repeated at 20 seconds.

Detection windows and TTS playback add their normal latency. `quality.enabled:
false` disables the setup command and monitoring; recording remains available.
Disconnect and shutdown drain the monitor. A new recording gets fresh warning
clocks and video baselines. The optional `quality.jsonl` records condition changes and submitted
alerts. Use each event’s `timestamp_us` for chronology. During cancellation, a pending
append can finish after the `monitor_stopped` line. Packet finalization waits for
outstanding writes. If the diagnostic file cannot be written, recording and spoken alerts continue. Wording lives in `procedure_capture_guide/capture/messages.yaml`.

## Recording boundaries

- After connecting, the worker waits for **start capture** to open a packet.
  **stop capture** finalizes it. Repeat the pair to record another demonstration
  on the same connection; duplicate starts during recording are ignored.
- Say each command as a standalone utterance. Matching ignores case, surrounding
  whitespace, and trailing sentence punctuation. Other speech is saved as
  narration while recording, including phrases such as “stop” or “stop recording.”
  The two control commands are excluded from narration.
- Recording and narration continue while the camera is off or images are
  unavailable. When a fresh live frame is unavailable, the worker requests a
  still from clients supporting on-demand capture; this can briefly activate
  the camera. Captioning resumes when a distinct image is saved.
- Disconnect or graceful shutdown finalizes the active packet. Reconnecting
  returns the worker to waiting for **start capture**.

Commands take effect after speech recognition finishes. Keep the microphone
enabled and pause after the final narration before saying **stop capture** or
disconnecting. A late transcript can miss the recording boundary; source audio
is retained only when session recording is enabled.

A new recording waits for the preceding packet to finish saving. Narration after
its start command is queued in order, but snapshots during this brief restart
gap are not buffered.

## Outputs

Generated data remains local and Git-ignored. Defaults are relative to the sample:

Frame, caption, and transcript logs append during recording. Packet counts and
the summary are sealed at stop after pending writes drain; they are not live
progress indicators.

| Location | Contents |
|---|---|
| `artifacts/sessions/<session-id>/packet.json` | Recording status, participant, timestamps, counts, and activity hierarchy |
| `artifacts/sessions/<session-id>/frames/` | JPEG samples targeting 2 fps and timestamped `index.jsonl` |
| `artifacts/sessions/<session-id>/captions.jsonl` | Timestamped captions, activities, phases, and visible changes |
| `artifacts/sessions/<session-id>/transcript.jsonl` | Final user transcripts inside the task recording boundary |
| `artifacts/sessions/<session-id>/summary.md` | Human-readable activity and phase summary, plus a combined timeline of narration (**Heard**) and captions (**Saw**) in time order |
| `artifacts/sessions/<session-id>/quality.jsonl` | Media monitor conditions, metrics, and audio-notification submissions |
| `artifacts/sessions/<session-id>/errors.jsonl` | Frame, caption, or persistence errors, when present |

### Evidence-packet contract

`packet.json` uses `schema_version: 1`. A finalized `complete` packet contains
`packet.json`, `summary.md`, and `transcript.jsonl` (which can be empty). The
`frames/` directory exists, but `frames/index.jsonl` and `captions.jsonl` are
created only when records are appended. An absent log with a zero corresponding
count means no observations of that kind were saved. A missing log with a
nonzero count is inconsistent and must not be silently interpreted as empty.
`errors.jsonl` is optional; its absence is not proof of sufficient evidence.
Cancelled startup or failed storage can leave an `incomplete` packet with fewer
files; consumers must check status and file availability before conversion.

JSONL files contain one object per nonempty line. `files` paths in the packet,
image `path` values in the frame index, and caption `frame_path` values are
relative to the packet directory. Preserve these paths when copying a packet.
Frame IDs and caption reference IDs are local to that packet. Timestamps ending
in `_us` are Unix microseconds; human-readable timestamps are UTC ISO 8601.

`started_at` is the accepted start command's transcript timestamp. During a
recording, `ended_at` is `null`. At finalization it records the effective end,
after recording producers stop and further evidence admission closes, before
pending writes and derived summaries finish draining. `stop_command.timestamp_us`
preserves the accepted stop utterance's transcript timestamp, which can precede
the last captured frames because speech recognition takes time. `stop_command`
is `null` when no spoken stop was accepted. Neither
timestamp is a claim that the demonstrated task itself finished successfully.

Activity/phase grouping, captions, and `summary.md` are fallible model-derived
interpretations. Use the frame index and saved images to inspect their evidence.
Downstream coding-agent conversion consumes the packet as immutable input and
writes generated guide material separately. A guide capability consumes that
generated package rather than importing capture internals.

The captioner starts when the first sampled frame is available, then waits
5 seconds after each caption attempt before checking for a new frame. Each
request compares two saved images in chronological order: the previous
successfully captioned frame, then the current frame. The first caption of each
recording uses only the initial image. Requests describe visible actions, object
details, and changes, and run when a distinct saved image is available. Model
latency adds to the caption interval; on-demand sampling also depends on client
response time. Review captions against the images: they are model observations,
not verified procedural steps.

`caption` describes the current image; `delta` compares earlier and current
states. Previous activity and phase names are supplied only to stabilize summary
grouping, not as visual evidence. Grouping is a navigation aid, not a step list.
Malformed responses are recorded as `caption_error` in `errors.jsonl`, including
the raw response, and are excluded from captions and summaries. The next request
still compares against the last successfully captioned image.

Each saved caption includes pipeline-generated `delta_reference_frame_id` and
`delta_reference_timestamp_us` for the earlier image actually supplied to the
model. Both are `null` on the first observation. Resolve the reference ID through
`frames/index.jsonl`; it need not be the preceding sampled frame, especially
after slow or failed inference. Current-image provenance remains in `frame_id`,
`frame_timestamp_us`, and `frame_path`. These references identify the evidence
pair; they do not verify the model's interpretation or establish intervening
actions. Older packets without the reference fields do not explicitly record
that comparison provenance.

The transcript contains admitted narration between the spoken commands. The
commands themselves are recorded as boundaries rather than narration.

`packet.json.stop_command` records an accepted spoken stop. Packet status
`complete` means local writes finished; evidence can still be missing or
incorrect. Review the counts, errors, and source images before using the packet.
Persistence failures mark a packet `incomplete` when storage permits saving that
status; otherwise the process log reports the failure. Failed packets are closed
so subsequent recording commands create separate packets.
Procedure packets are retained until manually removed, so monitor disk usage.

## Caption evaluation

With the configured VLM running, run the synthetic visual controls from the
sample directory. Choose a new output directory for each evaluation:

```bash
