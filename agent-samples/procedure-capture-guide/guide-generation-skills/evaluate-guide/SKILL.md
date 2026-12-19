---
name: evaluate-guide
description: Test a draft SOP against recorded camera input using the XR-AI guide runtime and local models, then report observed failures for guide revision and human review.
---

<!--
  SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
  SPDX-License-Identifier: Apache-2.0
-->

# Evaluate Guide

Run the fixed draft through XR-AI, observe its outputs, and write
`evaluation.md` beside its `guide.yaml`. Do not edit the guide; the
[orchestration skill](../SKILL.md) owns revisions. Do not approve
the source guide or modify the recording, runner, runtime, models, or skills to
make a test pass.

## Inputs and roles

Read the guide, original packet, and
[shared contract](../draft-guide/references/packet-and-guide-schema.md).
Read the [visual example](../draft-guide/references/example.yaml),
[timer example](../draft-guide/references/timer.yaml) for waits,
and [blocked example](../draft-guide/references/review-blocked.yaml)
for unresolved requirements. These links are relative to this skill.

The authoring LLM, including GPT Luna, is the **observer**, not the runtime VLM,
conversation model, or tool executor. It may inspect source images to establish
expected actions and assess a false positive, but its own answer to a completion
question is never a measured tool result. Interpret narration, captions,
summaries, and original images together as complementary, fallible evidence
of the intended task; none is proof that the runtime observed success.

Use the actual guide checkout, its configured local models, runtime prompts,
tool implementations, evidence thresholds, state transitions, and clock.
If these are unavailable, report runtime evaluation blocked. Do not substitute
Luna, fabricated tool responses, mock commits, or a mental walkthrough.

## Run the recorded-camera test

Ensure the target checkout's configured local LLM and VLM servers are running;
the evaluator never starts, stops, or substitutes model servers. Validate the
YAML, then run the target checkout's
`agent-samples/procedure-capture-guide/evaluation/guide/evaluate_recorded_packet.py`
from the repository root, replacing the packet and guide paths and choosing a
new output directory:

```bash
