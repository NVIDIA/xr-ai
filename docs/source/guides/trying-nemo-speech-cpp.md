<!--
  SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
  SPDX-License-Identifier: Apache-2.0
-->

# Conversational sample with NeMo-Speech.cpp

The conversational sample uses [NeMo-Speech.cpp v0.3.1](https://github.com/NVIDIA/NeMo-Speech.cpp/releases/tag/v0.3.1)
for both Parakeet recognition and Magpie synthesis. Its normal model-server
command starts one native speech process, Omni, Cosmos, and Clef. No Python
NeMo inference environment or Pocket TTS process is started by this sample.
Other samples retain their existing backends. NeMo-Speech.cpp 0.3.1 and Python
`nemo-toolkit` 3.1 are separate projects.

## Install the native runtime

Install Git, CMake 3.26+, Ninja, a C++17 compiler, and SentencePiece development
files. CUDA builds need a compatible compiler and CUDA 12.8+; refer to the
[versioned build guide](https://github.com/NVIDIA/NeMo-Speech.cpp/blob/v0.3.1/docs/build.md)
for platform prerequisites. macOS SentencePiece may also require Abseil.

Build outside the XR AI checkout. Enable ASR, TTS, and HTTP while excluding the
optional KenLM decoder. Install the result so its pinned model index and
license files are available beside the executable:

```bash
git clone --branch v0.3.1 https://github.com/NVIDIA/NeMo-Speech.cpp.git /tmp/nemo-speech-cpp-031
cd /tmp/nemo-speech-cpp-031
git checkout --detach abb0523d8c9cd47737ebf0f6cbe389e5537ff0f8
git submodule update --init llama.cpp third_party/cpp-httplib
scripts/configure.sh cuda-asr \
  -DNEMO_SPEECH_BUILD_TTS=ON \
  -DNEMO_SPEECH_BUILD_HTTP=ON \
  -DNEMO_SPEECH_BUILD_DIAR=OFF \
  -DNEMO_SPEECH_WITH_FLASHLIGHT=OFF
cmake --build --preset cuda-asr
cmake --install build/cuda-asr --prefix /tmp/nemo-speech-cpp-031/install
export NEMO_SPEECH_CPP_BIN=/tmp/nemo-speech-cpp-031/install/bin/nemo-speech
```

Use `cpu-asr` or `metal-asr` consistently in configure, build, and install
paths for CPU or Apple Silicon. Keep the explicit feature flags. Export the
binary path in the terminal that will launch XR AI. CPU and Apple Silicon
builds are useful for speech-only checks; the full sample model stack and
ownership-based reuse/stop require a Linux NVIDIA host. For a standalone
macOS speech check, run the service wrapper in the foreground and stop it
with Ctrl-C instead of the shared model-stack stop command. An installed official
v0.3.1 release archive with ASR, TTS, and HTTP support can also be used; verify
its published checksum and inspect its included third-party licenses. A
prebuilt archive can contain additional dependencies excluded by this recipe.

The wrapper requires version 0.3.1. `NEMO_SPEECH_CPP_BIN` overrides the `binary`
setting in `services/nemo-speech-cpp/nemo_speech_cpp_server.yaml`; otherwise the
configured executable is resolved on PATH. Edit that service YAML for native
model settings, device, port, startup deadline, or cache location. GPU placement
comes from the sample's selected hardware profile.

## Launch the conversational sample

Stop the old model stack **before updating** from a checkout that starts
speaker STT and Pocket TTS. The replacement does not manage their old ports.
Then, from `agent-samples/conversation-example/` in the updated checkout:

```bash
uv run --project model-servers conversation_example_model_servers
uv sync
uv run conversation_example
```

The model-server command waits for native ASR and TTS readiness before returning.
The native process serves both roles on loopback port 8113. Models are fetched
by the installed runtime's pinned index and cached under
`models/nemo-speech-cpp/` in the repository's configured model cache. The first
speech start downloads approximately 714 MB of Parakeet GGUF, 569 MB of Magpie,
31 MB of tokenizer assets, and 79 MB of NanoCodec. Native downloads require
`curl` on PATH. The native downloader does not implement `HF_HUB_OFFLINE`;
pre-provision assets and configure local model paths for offline deployments.

Open the authenticated URL printed by DeviceIOHub, connect, and opt into the
microphone. Say “Start talking to me,” ask a question, interrupt a response with
“stop,” and ask another question. Say “Stop talking to me” to close the
conversation. Typed input and the existing visual/note-taking/alert routes
continue to use the same worker and model clients. Refer to
{doc}`/reference/conversation-example` for client and sample configuration.

The native speech process remains running after the sample exits. Stop it and
the sample's other model servers with:

```bash
uv run --project model-servers conversation_example_model_servers --stop
```

Stop before editing the speech service or hardware profile. Reuse requires the
same owned native configuration; an unrelated listener is rejected.

## Check both speech directions

From the repository root, run the supplied check against the sample's actual
consumer profile:

```bash
uv --config-file uv.toml run --project agent-sdk/xr-ai-models python \
  deployment/nemo-speech-cpp/smoke_test.py \
  --models agent-samples/conversation-example/yaml/models.json \
  --output /tmp/nemo-speech.wav
```

The check uses `make_tts` and `make_stt`, synthesizes a fixed sentence, validates
mono PCM16 WAV output, transcribes it, and requires the expected words. Listen
to the saved WAV as a separate quality check. Add `--audio /path/to/speech.wav
--expected "known spoken phrase"` to also check an independent recording.
Readiness alone does not pass the check. For a separately started compatible
server, `deployment/nemo-speech-cpp/models.yaml` contains the same speech roles
with external ownership.

Before relying on this replacement, compare a fixed corpus and the whole voice
workflow against the old sample on the target GPU. Check transcription accuracy,
cold startup, first and steady response latency, GPU memory, concurrent turns,
conversation controls, interruption, and reconnection. CPU inference and local
lifecycle tests do not establish CUDA/Blackwell/Thor performance or a fresh
security scan.

## Behavior changes

The sample deliberately uses ordinary microphone STT with
`speaker.enabled: false`. NeMo-Speech.cpp's diarization tags do not implement
XR AI's enrolled-speaker selection protocol. There is no acoustic owner
isolation or overlap filtering in this sample configuration; all recognized
microphone speech can reach its conversation gate. Start/stop phrases, wake
rules, participant isolation, and playback interruption remain in XR AI.

Native HTTP TTS returns each complete sentence before playback. It does not
provide Pocket's PCM streaming protocol. Cancelling playback or a client request
does not guarantee the native sentence synthesis stops. Global TTS preemption
is not enabled because it could cancel another sentence or participant's
request. The sample's `nemo_speech_cpp` TTS adapter allows only one synthesis
request at a time per shared client, preserving that slot until a cancelled
call's HTTP operation completes. Cancelled queued sentences are dropped before
they are sent. This keeps a long response from occupying all HTTP workers
needed for microphone recognition and readiness. Native work can outlive a
timeout, transport failure, or closing the client; the admission limit applies
to each live client, not globally across worker replacements. Do not interpret
this sample migration as enrolled-speaker or
streaming-TTS parity for the other samples.

## Licenses

The [first-party runtime](https://github.com/NVIDIA/NeMo-Speech.cpp/blob/v0.3.1/LICENSE)
is Apache 2.0. Third-party and model terms still apply to the actual selected
artifact; see the pinned
[third-party notices](https://github.com/NVIDIA/NeMo-Speech.cpp/blob/v0.3.1/THIRD_PARTY_NOTICES.md)
and XR AI's `THIRD_PARTY_NOTICES.md` provenance records.

| Component | Terms and consequence |
|---|---|
| Runtime, llama.cpp/ggml, HTTP library | Apache 2.0 or MIT; retain applicable license, copyright, and NOTICE attribution when distributing. |
| Optional KenLM | Primarily LGPL 2.1 or later. Explicitly disabled in the source recipe; inspect prebuilt archives independently. |
| Parakeet v3 GGUF | CC-BY-4.0; retain attribution and indicate conversion/modification when redistributing. |
| Magpie and NanoCodec | NVIDIA Open Model License. These replace the conversational sample's CC-BY-4.0 Pocket TTS weights, so the sample's model terms change. |
| CUDA and bundled system libraries | CUDA redistribution terms and any bundled library obligations still apply. |

XR AI does not bundle upstream binaries or model weights. Review the binary or
container you distribute and retain its applicable licenses and notices.
Separate processes and GGUF conversion do not remove distribution obligations
or replace the models' licenses.
