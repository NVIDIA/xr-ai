<!--
  SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
  SPDX-License-Identifier: Apache-2.0
-->

# Clef-Flash local decision server

## Overview

Use Clef-Flash for decisions among choices defined by your application, such
as routing a request to an agent or checking a visible condition. This local
service exposes those decisions through the SDK's decision interface.

## Service contract

The Clef-Flash 9B service exposes the upstream joint-schema model over the
typed SystemOne HTTP contract used by `make_decision`. It loads the pinned release's
`joint_schema_model.py` directly from the model directory and calls its native
`load_release_model` and `systemone` functions rather than a generation endpoint.

The service supports choice questions about text and ordered images. A request
must name the configured model, include state, and provide at least one question with a
string instruction and two or more named choices. An empty instruction uses
the upstream question-ID fallback. The service rejects videos, invalid image
data, unsupported question types, model-name mismatches, oversized bodies, and
tokenized inputs above `max_length`. This length check uses the release
multimodal processor before inference so state is never silently truncated by
the upstream encoder.

The server loads weights once, runs a two-choice warmup, and signals launcher
readiness only after the model and HTTP listener are ready. Inference executes
one request at a time on a dedicated worker thread; HTTP health and model
metadata remain responsive while requests wait. Client cancellation, including
repeated cancellation, does not release the inference lock until the running
worker call finishes. `GET /health` and
`GET /v1/models` include model and `model_revision` provenance.
`POST /v1/systemone` returns the standard answers and usage object with the
same provenance fields.

## Launching

Select `clef` in a sample's model-server stack, or start the service from the
repository root:

```bash
