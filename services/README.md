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
| `device-io-hub/` | Agent transport with optional web client serving | 8080 (when its web server is enabled) |
| `web-frontend/` | Static browser files, public TLS, and configurable HTTP and WebSocket forwarding | 8080 (stock sample HTTPS) |
| `livekit-server/` | Independent local LiveKit server | 7880 (signaling), 7881/TCP and 7882/UDP (WebRTC), 7883 (client HTTPS and WSS), 7884 (loopback hub tokens) |
| `cloudxr-runtime/` | CloudXR OpenXR runtime and WebRTC signaling proxy | 49100 (CloudXR Runtime signaling), 48322 (standalone WSS) |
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

Sample-specific orchestrators and workers remain together under
`agent-samples/`; they are application processes rather than reusable
services.

Refer to [AI inference servers](https://nvidia.github.io/xr-ai/latest/components/ai-services.html) for model
deployment, persistence, NIM, caches, and per-service operational guidance.
