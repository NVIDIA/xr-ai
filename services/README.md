<!--
  SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
  SPDX-License-Identifier: Apache-2.0
-->

# Services

Reusable runtime, model-serving, and typed capability processes live here as
direct child projects. A common depth keeps process declarations, editable
dependency paths, operational ownership, and standalone commands predictable.

| Service | Responsibility | Default port or endpoint |
|---|---|---|
| `device-io-hub/` | DeviceIOHub and its internal LiveKit transport | 8080 (HTTPS and WSS proxy) |
| `cloudxr-runtime/` | CloudXR OpenXR runtime and WebRTC signaling proxy | 49100 (native), 48322 (WSS) |
| `vlm-server/` | Cosmos vision-language inference | 8100 |
| `speaker-stt/` | Speaker-conditioned streaming speech recognition | 8102 |
| `stt-server/` | Parakeet speech recognition | 8103 |
| `magpie-tts/` | Magpie speech synthesis | 8104 |
| `pocket-tts/` | Pocket TTS speech synthesis | 8105 |
| `nemotron3-nano-llm/` | Nemotron 3 Nano text generation | 8107 |
| `nemotron-omni-llm/` | Nemotron Omni multimodal generation | 8108 |
| `clef-server/` | Clef-Flash SystemOne choice decisions | 8120 |
| `embedding-server/` | Nemotron text embeddings | 8109 |
| `ocr-server/` | Operator-managed Nemotron OCR container | 8000 (inside container) |
| `video-memory-service/` | Recorded-video queries and historical frame decoding | `tcp://localhost:8310` |
| `openxr-service/` | Headless OpenXR session and current head pose | `tcp://localhost:8330` |
| `rag-service/` | Dense document retrieval | `tcp://localhost:8340` |

Local batch STT, TTS, chat, vision, and embedding wrappers expose
OpenAI-compatible HTTP. Speaker STT uses a private WebSocket contract. The
operator-managed OCR container exposes `POST /v1/ocr`. A generic NIM exposes the
protocol of its selected image: LLM and VLM NIMs use OpenAI-compatible HTTP,
while speech NIMs use Riva gRPC. Workers consume both through `xr-ai-models`.
XR capability services expose typed RPC and are consumed by native tools in
`xr-ai-tools`.

## Service commands

The [xr-ai-services](xr-ai-services/xr_ai_services/__init__.py) package
provides an absolute path for each built-in executable. For example,
`xr_ai_services.device_io_hub()` locates the Hub in the checkout or the
installed bundle. It raises an error if that bundle lacks the executable.
The path functions depend only on Python's standard library and start no
processes. Apps pass their results to `Process` alongside the absolute
paths of any separately installed commands.

Run a checkout command directly from the repository root, for example
`services/device-io-hub/bin/device_io_hub --help`. Each `bin/<command>`
entry names its project and console script. It forwards arguments literally
to [launch_service.py](launch_service.py), a single Python standard-library
helper shared by the service projects. The helper syncs only that project's
environment with `uv` and replaces itself with its installed command.
An interrupted setup stops and reaps the provisioner.

The [Hub wheel prototype](../utils/xr-ai-launcher/WHEEL_PROTOTYPE.md) bundles
the same entry and helper. It prepares a writable cache outside the installed
SDK. A service console script installed separately can run directly.

## Repository dependencies

The [generated dependency map](../DEPENDENCIES.md) lists the exact Python
dependencies and extras for each service. Each project installs the subset
it declares. The table groups direct local dependencies by consumer.

| Local dependency | Service projects |
|---|---|
| `xr-ai-logging` | All 14 Python service projects |
| `xr-ai-service-config` | Clef, embedding, Magpie, Nemotron Omni, Nemotron Nano, Pocket TTS, speaker STT, batch STT and VLM |
| `xr-ai-vllm` | Embedding, Nemotron Omni, Nemotron Nano and VLM |
| `xr-ai-tools` | OpenXR, RAG and video memory |
| `xr-ai-launcher` | CloudXR and OpenXR |
| `xr-ai-gpu` | CloudXR |
| `xr-ai-hub-client` | DeviceIOHub and capture share this project |
| `xr-ai-models` | RAG |
| `xr-ai-voicegate` | Speaker STT |

The OCR container is operator-managed. Sample app code lives in
`agent-samples/`.

Refer to [AI inference servers](https://nvidia.github.io/xr-ai/latest/components/ai-services.html) for model
deployment, lifecycle, NIM, caches, and per-service operational guidance.
