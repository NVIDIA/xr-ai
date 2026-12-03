<!--
  SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
  SPDX-License-Identifier: Apache-2.0
-->

# Trying NeMo-Speech.cpp

Use [NeMo-Speech.cpp v0.3.1](https://github.com/NVIDIA/NeMo-Speech.cpp/releases/tag/v0.3.1)
as an independently started STT endpoint through XR AI's existing typed HTTP
client. This trial uses Q8 Parakeet-TDT v3; it does not qualify a replacement
for Python NeMo, Magpie TTS, or the enrolled-speaker streaming service.
NeMo-Speech.cpp 0.3.1 and Python `nemo-toolkit` 3.1 are separate projects.

## Build the ASR HTTP server

Install Git, CMake 3.26+, Ninja, a C++17 compiler, and SentencePiece development
files. CUDA builds need a compatible compiler and CUDA 12.8+; refer to the
[versioned build guide](https://github.com/NVIDIA/NeMo-Speech.cpp/blob/v0.3.1/docs/build.md)
for platform prerequisites. On macOS, SentencePiece may also require Abseil.

Clone outside the XR AI checkout. Pin the release commit and initialize only
the submodules this build uses:

```bash
git clone --branch v0.3.1 https://github.com/NVIDIA/NeMo-Speech.cpp.git /tmp/nemo-speech-cpp-031
cd /tmp/nemo-speech-cpp-031
git checkout --detach abb0523d8c9cd47737ebf0f6cbe389e5537ff0f8
git submodule update --init llama.cpp third_party/cpp-httplib
scripts/configure.sh cuda-asr \
  -DNEMO_SPEECH_BUILD_HTTP=ON \
  -DNEMO_SPEECH_BUILD_DIAR=OFF \
  -DNEMO_SPEECH_WITH_FLASHLIGHT=OFF
cmake --build --preset cuda-asr
```

Use `cpu-asr` or `metal-asr` in both commands for CPU or Apple Silicon.
Retain the explicit feature flags. From the XR AI repository root, start the
resulting binary in the foreground in a separate terminal:

```bash
/tmp/nemo-speech-cpp-031/build/cuda-asr/bin/nemo-speech serve \
  --config deployment/nemo-speech-cpp/server.yaml
```

Adjust the binary path for the chosen preset. The server binds to loopback
port 8113, separate from the existing Python STT service on 8103. The
`parakeet-tdt` indexed name downloads the approximately 714 MB Q8 GGUF on
first use. The v0.3.1 index pins Hugging Face revision
`541d1f99c6b0c3cd0b11a95167540bb8edefd82b` and SHA-256
`e3880d0aaaaf2c308ea2c35016b2b895c423eb3fda924c1b463d1c19b7f4d32e`.
For an existing file, override `--asr.model.path /absolute/path/model.gguf`.
Stop this foreground process with Ctrl-C; XR AI does not own it.

## Verify inference and try a worker

From the repository root, use a recording with a known spoken phrase:

```bash
uv --config-file uv.toml run --project agent-sdk/xr-ai-models python \
  deployment/nemo-speech-cpp/smoke_test.py \
  --audio /absolute/path/known-speech.wav --expected "known spoken phrase"
```

The check uses `make_stt`, probes `/ready`, uploads the recording to
`/v1/audio/transcriptions`, and fails unless the response contains the expected
phrase, ignoring punctuation and case. A health response alone does not pass.
No new HTTP adapter or Python NeMo inference installation is required.

For an application trial, copy the `stt` entry from
`deployment/nemo-speech-cpp/models.yaml` into the worker's consumer model
profile, preserving its other roles. HTTP base URLs exclude `/v1`.
Keep `deployment.ownership: external`; do not pass this profile to a
`model-servers/` launcher. Refer to {doc}`customizing-model-servers` for
consumer profile selection.

To exercise this batch STT path in a voice worker, set `speaker.enabled: false`
in its voice-gate configuration. Otherwise the enrolled-speaker backend can
continue using its separate streaming ASR service and bypass this endpoint.
This trial does not implement speaker enrollment, overlap selection, reset,
or reconnection through NeMo-Speech.cpp. Restore the original STT entry and
voice-gate settings to return to the existing speech path.

Compare a fixed speech corpus against the Python service before considering
a switch. Record transcription accuracy, cold startup, first request and
steady latency, GPU memory, concurrent requests, and voice interruption
behavior on the target GPU. Quantization and the serving implementation can
change results. CUDA/Blackwell/Thor qualification and a fresh security scan
remain separate requirements; a macOS smoke does not establish them.

## License boundaries

The [runtime license](https://github.com/NVIDIA/NeMo-Speech.cpp/blob/v0.3.1/LICENSE)
is Apache 2.0. That covers NVIDIA-authored runtime code, not every component
of every binary or downloaded model. The v0.3.1
[third-party notices](https://github.com/NVIDIA/NeMo-Speech.cpp/blob/v0.3.1/THIRD_PARTY_NOTICES.md)
and [CMake options](https://github.com/NVIDIA/NeMo-Speech.cpp/blob/v0.3.1/CMakeLists.txt)
identify these boundaries:

| Component | Terms and trial consequence |
|---|---|
| Runtime | Apache 2.0; retain license, copyright, and applicable NOTICE attribution when distributing. |
| llama.cpp / ggml, HTTP library | MIT; retain applicable notices. |
| Flashlight + KenLM | KenLM runtime is primarily LGPL 2.1 or later. Explicitly disabled in this source build; using another preset or a prebuilt archive requires inspecting its actual contents and linkage. |
| Parakeet v3 GGUF | The pinned [model card](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3/blob/541d1f99c6b0c3cd0b11a95167540bb8edefd82b/README.md) and upstream index identify CC-BY-4.0, matching the existing model family. Retain attribution and indicate conversion/modification when redistributing; GGUF conversion does not replace the weight license. |
| Other models | Magpie, NanoCodec, diarization, and Nemotron weights have their own model terms. Check each selected artifact rather than applying the runtime's Apache license. |
| CUDA / platform libraries | CUDA redistribution terms and any bundled system-library obligations still apply. A container or binary is not wholly permissive just because its first-party source is Apache. |

The profile and instructions do not bundle upstream binaries or weights.
A source build with KenLM excluded avoids that optional LGPL dependency, but
does not establish that every possible deployment artifact is permissive.
Review the actual binary/container dependency inventory and preserve upstream
license/NOTICE files before distributing it. Moving inference to a separate
process does not remove obligations for binaries or models you distribute.
