<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Third-Party Notices

This file lists the third-party software distributed with or
required by `xr-ai`. Each entry gives the upstream project, version, SPDX
license identifier, and a link to the upstream source repository. Complete
license and attribution texts for the components noted below are bundled
under [`third_party_licenses/`](third_party_licenses/).

`xr-ai` itself is licensed under Apache-2.0 — see [`LICENSE`](LICENSE).

## Python (server-side and AI services)

Used by `agent-sdk/`, `utils/`, `services/`,
`agent-samples/` and `tests/`.
For the per-package dependency mapping, see [`DEPENDENCIES.md`](DEPENDENCIES.md).

The versions below follow the dependency declarations where a package is
listed with a minimum or range. Exact transitive versions are taken from the
qualified lock; the reciprocal-license table records exact resolved versions.

| Package        | Version  | License       | Upstream |
|---             |---       |---            |---|
| `msgpack`      | 1.0.0    | Apache-2.0    | https://github.com/msgpack/msgpack-python |
| `certifi`      | 2026.10.19 | MPL-2.0      | https://github.com/certifi/python-certifi |
| `pyzmq`        | 27.2.0   | BSD-3-Clause  | https://github.com/zeromq/pyzmq |
| `uvicorn`      | 0.29.0   | BSD-3-Clause  | https://github.com/encode/uvicorn |
| `fastapi`      | 0.111.0  | MIT           | https://github.com/fastapi/fastapi |
| `httpx`        | 0.27.0   | BSD-3-Clause  | https://github.com/encode/httpx |
| `livekit`      | 0.17.0   | Apache-2.0    | https://github.com/livekit/python-sdks |
| `livekit-api`  | 0.7.0    | Apache-2.0    | https://github.com/livekit/python-sdks |
| `numpy`        | 1.24.0   | BSD-3-Clause  | https://github.com/numpy/numpy |
| `nemo-relay`   | >=0.10.0,<0.11 | Apache-2.0  | https://github.com/NVIDIA/NeMo-Relay |
| `Pillow`       | >=13.0.0 | MIT-CMU          | https://github.com/python-pillow/Pillow |
| `pipecat-ai`   | >=1.14.0    | BSD-2-Clause  | https://github.com/pipecat-ai/pipecat |
| `pocket-tts`   | 4.0.1    | MIT           | https://github.com/kyutai-labs/pocket-tts |
| `num2words`    | 0.5.14   | LGPL-2.1-or-later | https://github.com/savoirfairelinux/num2words |
| `pycountry`    | 26.2.16  | LGPL-2.1-only | https://github.com/pycountry/pycountry |
| `soxr`         | 1.0.0 / 1.1.0 | LGPL-2.1-or-later | https://github.com/dofuuz/python-soxr |
| `soundfile`    | 0.13.1 / 0.14.0 | BSD-3-Clause  | https://github.com/bastibe/python-soundfile |
| `text-unidecode` | 1.3    | Artistic-1.0-Perl (elected) | https://github.com/kmike/text-unidecode |
| `tqdm`         | 4.70.1   | MPL-2.0 AND MIT | https://github.com/tqdm/tqdm |
| `opencv-python-headless` | 5.0.0.93 | Apache-2.0 and MIT packaging terms (wheel includes other licenses) | https://github.com/opencv/opencv-python |
| `pydantic`     | >=2.14.4   | MIT           | https://github.com/pydantic/pydantic |
| `python-multipart` | >=0.0.9 | Apache-2.0 | https://github.com/Kludex/python-multipart |
| `websockets`   | 12.0     | BSD-3-Clause  | https://github.com/python-websockets/websockets |

### Validation, DNS, and telemetry security releases

The targeted security refresh qualifies Pydantic 2.14.4 and pydantic-core
2.50.5 (MIT), dnspython 2.9.2 (ISC), OpenTelemetry API and SDK 1.45.2,
and semantic conventions 0.66b2 (Apache-2.0). Unmodified license texts and
SHA-256 artifact provenance are bundled under `third_party_licenses/`.

### Nemotron OCR v2

The local OCR container downloads source and multilingual weights from
`nvidia/nemotron-ocr-v2` at revision
`0e83e83f17943524b90afa6c0fd82ac2bc1a40ca`. Source is Apache-2.0; binary model
files are governed by the NVIDIA Open Model License Agreement. The upstream
[license](https://huggingface.co/nvidia/nemotron-ocr-v2/blob/0e83e83f17943524b90afa6c0fd82ac2bc1a40ca/LICENSE)
is retained in the built container. XR AI does not redistribute the weights.
The source package compiles its CUDA extension locally. Its PyTorch,
torchvision, Pillow, NumPy, Shapely, and Hugging Face Hub dependencies are
installed only in the OCR container; the host launcher does not import them.
The alternative OCR NIM image carries NVIDIA's container and model terms.

### Qualified voice and image security refresh

The qualified lock resolves Pipecat 1.14.0 (BSD-2-Clause), Pillow 13.0.0
(MIT-CMU), and ONNX Runtime 1.31.0 (MIT). Their unmodified license texts and
artifact provenance are bundled in
[`pipecat-ai-1.14.0`](third_party_licenses/pipecat-ai-1.14.0/),
[`pillow-13.0.0`](third_party_licenses/pillow-13.0.0/), and
[`onnxruntime-1.31.0`](third_party_licenses/onnxruntime-1.31.0/).

Pillow's full Linux wheel notices include its native-library terms. XR AI
elects the **FTL** option for FreeType: portions of this software are copyright
© The FreeType Project (www.freetype.org). All rights reserved. Optional
libimagequant (GPL) and FriBiDi (LGPL) are absent from the inspected official
CPython 3.12 macOS arm64 and Linux x86_64 and aarch64 wheels; custom builds enabling
these libraries require a separate review.

ONNX Runtime's complete third-party notices include the Apache-2.0 election
for Mbed TLS, Apache-2.0 C++ client telemetry, and MIT DeepGEMM notices. The
license records cover the inspected wheels; other platform artifacts and
optional execution providers require their own review.

### Qualified HTTP and JWT security releases

The release security refresh resolves `urllib3` 2.8.0 and `PyJWT` 2.15.1,
both under the MIT license. Unmodified upstream license texts are bundled in
[`urllib3-2.8.0`](third_party_licenses/urllib3-2.8.0/) and
[`pyjwt-2.15.1`](third_party_licenses/pyjwt-2.15.1/), including PyJWT's author
attributions. Each directory records the SHA-256-verified artifact URL and
copied-file hashes.

### vLLM security dependency refresh

The four pip-mode service environments pin upstream vLLM 0.33.0, matching
the base release of NVIDIA NGC 26.11. Their dependencies resolve separately
from NVIDIA's container builds. License and attribution texts from the
resolved wheels are preserved without modification; each directory records
the artifact URL, published artifact hash, copied-file hashes, and whether
the whole artifact or only its license resources were inspected.

| Component | Resolved version | License and notices |
|---|---|---|
| `vllm` | 0.33.0 | Apache-2.0; [upstream notices](third_party_licenses/vllm-0.33.0/) |
| `torch` | 2.14.0 | BSD-3-Clause and bundled third-party terms; [complete wheel license resources](third_party_licenses/torch-2.14.0/) |
| `torchvision` | 0.29.0 | BSD-3-Clause; [upstream license](third_party_licenses/torchvision-0.29.0/) |
| `transformers` | 5.20.2 | Apache-2.0; [upstream license](third_party_licenses/transformers-5.20.2/) |
| `huggingface-hub` | 2.2.0 | Apache-2.0; [upstream license](third_party_licenses/huggingface-hub-2.2.0/) |
| `flashinfer-python` | 0.7.2.post1 | Apache-2.0 and bundled third-party terms; [upstream notices](third_party_licenses/flashinfer-python-0.7.2.post1/) |
| `humming-kernels` | 0.1.19 | Apache-2.0; [upstream license](third_party_licenses/humming-kernels-0.1.19/) |
| `tokenspeed-mla` | 2.0.3 | MIT, BSD-3-Clause, Apache-2.0, and referenced NVIDIA CUTLASS DSL terms; [upstream license and attribution](third_party_licenses/tokenspeed-mla-2.0.3/) |
| `xgrammar` | 0.2.8 | Apache-2.0 and bundled third-party terms; [upstream notices](third_party_licenses/xgrammar-0.2.8/) |
| `triton-windows` | 3.8.0.post29 | MIT; [upstream license](third_party_licenses/triton-windows-3.8.0.post29/) |
| `orjson` | 3.13.0 | MPL-2.0 AND MIT (elected); [license texts](third_party_licenses/orjson-3.13.0/) |
| `nvidia-cudnn-cu13` | 9.24.0.43 | NVIDIA SDK license; [upstream terms](third_party_licenses/nvidia-cudnn-cu13-9.24.0.43/) |
| `nvidia-nccl-cu13` | 2.30.7 | BSD-3-Clause for the bundled wheel license; Apache-2.0 and BSD-3-Clause in upstream source; [license texts and provenance](third_party_licenses/nvidia-nccl-cu13-2.30.7/) |
| `oss-harmony` | 0.0.11 | Apache-2.0; [upstream license](third_party_licenses/oss-harmony-0.0.11/) |
| `nccl-extensions` | 0.1.0 | Apache-2.0; [upstream license](third_party_licenses/nccl-extensions-0.1.0/) |
| `instanttensor` | 0.2.2 | Apache-2.0; [upstream license](third_party_licenses/instanttensor-0.2.2/) |
| `quack-kernels` | 0.6.5 | Apache-2.0; [upstream license](third_party_licenses/quack-kernels-0.6.5/) |
| `protobuf` | 7.36.2 (non-s390x), 7.36.1 (s390x) | BSD-3-Clause; [7.36.2 license](third_party_licenses/protobuf-7.36.2/), [7.36.1 license](third_party_licenses/protobuf-7.36.1/) |
| `nvidia-cutlass-dsl` | 4.8.0 | NVIDIA Software License Agreement; [upstream EULA](third_party_licenses/nvidia-cutlass-dsl-4.8.0/) |

`nccl-extensions` is an Apache-2.0 dependency of FlashInfer. CUTLASS DSL is
proprietary software downloaded by users, rather than part of XR AI's source
release. Its `libs-base`, `libs-core`, `libs-cu12`, and `libs-cu13` packages
resolve to 4.8.0. Their upstream license texts and package provenance are
preserved in their corresponding versioned directories. The BSD license of
CUTLASS C++ does not replace the DSL EULA. cuDNN is governed by its NVIDIA SDK
license, recorded separately from the PyTorch and NCCL license resources.

[vLLM 0.33.0's requirements](https://github.com/vllm-project/vllm/blob/v0.33.0/requirements/common.txt)
pin protobuf to 7.36.1 only when `platform_machine == "s390x"`. The service
environments require 7.36.2 elsewhere; the aggregate inventory retains
6.33.5 for a separate dependency branch.

NCCL's bundled wheel license supplies BSD-3-Clause terms and an NVTX
reference; the matching source tag includes Apache-2.0 and BSD-3-Clause
terms. XR AI records these permissive license terms. The versioned provenance
directory separately records the wheel metadata discrepancy, which is also
present in the previous 2.29.7 wheel.

### Speaker enrollment runtime and models

The optional `services/speaker-stt` inference environment uses NVIDIA NeMo
Speech at commit `1688cc3d6a9ade854f544987810c53f605dc86fc` under Apache-2.0,
and its required Lhotse `2.0.0a6` release under Apache-2.0. The Lhotse wheel
SHA-256 is `15145bd072a3d6c5f6b52b07e40f0425f7189ec3a409fedd416c04331422cac3`.
No upstream implementation source or model weights are redistributed in XR AI.

The inference process downloads
[`nvidia/Nemotron-3-Diarization`](https://huggingface.co/nvidia/Nemotron-3-Diarization)
under OpenMDW-1.1 and
[`nvidia/multitalker-parakeet-streaming-0.6b-v1`](https://huggingface.co/nvidia/multitalker-parakeet-streaming-0.6b-v1)
under the NVIDIA Open Model License. Refer to the corresponding model
repositories for their license texts and download terms.

### Pocket TTS model and voice

Pocket TTS 4.0.1 pins the following downloaded artifacts for the default
English configuration. XR AI does not redistribute them.

- Gated weights from `kyutai/pocket-tts` at revision
  `db04f0e653473e5c7333c69686ac92b7460b0c1d`.
- Ungated fallback weights from `kyutai/pocket-tts-without-voice-cloning`
  at revision `a7056f505a4a8ca72d8b5fb1440071d6f1a35739`.
- The JSON tokenizer from `kyutai/pocket-tts-without-voice-cloning`
  at revision `00eac05ed3d16bdc3f6b5d598874019c34a89214`.
- The predefined `bill_boerst` voice embedding from
  `kyutai/pocket-tts-without-voice-cloning` at revision
  `a7056f505a4a8ca72d8b5fb1440071d6f1a35739`.

Both model repositories are licensed under CC-BY-4.0. The `bill_boerst`
embedding derives from the CC0-1.0 Voice-Zero recording identified in the
[`kyutai/tts-voices` model card](https://huggingface.co/kyutai/tts-voices), but
the default service downloads the precomputed embedding rather than that
recording.

The model records reviewed at repository revisions
`492522650173a0653b7575cdc25ae09810e5d741` (`kyutai/pocket-tts`) and
`e81d79e8194ad4c7ce879c87a4258ef20cbf2487`
(`kyutai/pocket-tts-without-voice-cloning`) carried the following
acceptable-use text on 2026-09-09:

> Prohibited use: Use of our model must comply with all applicable laws and
> regulations and must not result in, involve, or facilitate any illegal,
> harmful, deceptive, fraudulent, or unauthorized activity. Prohibited uses
> include, without limitation, voice impersonation or cloning without explicit
> and lawful consent; misinformation, disinformation, or deception (including
> fake news, fraudulent calls, or presenting generated content as genuine
> recordings of real people or events); and the generation of unlawful,
> harmful, libelous, abusive, harassing, discriminatory, hateful, or
> privacy-invasive content. We disclaim all liability for any non-compliant use.

The exact UTF-8 text, without a trailing newline, has SHA-256
`8febd058c61bdeebf64b22d5a7bd3a78081e9b136a845fd98a2daf1de9d6381e`.
Review the live [gated model record](https://huggingface.co/api/models/kyutai/pocket-tts)
before accepting the terms because upstream may revise them. This release
accepts only the reviewed `bill_boerst` voice; it does not expose Pocket TTS's
other predefined voices or arbitrary voice-cloning inputs.

### Reciprocal licenses and bundled native libraries

The resolved Python environment contains the following reciprocal-license
components. They are unmodified upstream dependencies; no source from them is
copied into XR AI. Their complete license and attribution texts are bundled in
this repository.

| Component | How it is used | License and notices | Corresponding source |
|---|---|---|---|
| `num2words` 0.5.14 | Python dependency of `pipecat-ai` | LGPL-2.1-or-later; [`COPYING`](third_party_licenses/num2words-0.5.14/COPYING) | [0.5.14 source distribution](https://pypi.org/project/num2words/0.5.14/#files) |
| `pycountry` 26.2.16 | Transitive dependency through `vllm` → `mistral-common` → `pydantic-extra-types[pycountry]` | LGPL-2.1-only; [`LICENSE.txt` and data attributions](third_party_licenses/pycountry-26.2.16/) | [26.2.16 source distribution](https://pypi.org/project/pycountry/26.2.16/#files) |
| `tqdm` 4.70.1 | Progress reporting used by AI dependencies | MPL-2.0 AND MIT; [`LICENCE`](third_party_licenses/tqdm-4.70.1/LICENCE) | [4.70.1 source distribution](https://pypi.org/project/tqdm/4.70.1/#files) |
| `soxr` 1.0.0 / 1.1.0 / libsoxr 0.1.3 / PFFFT | Python extension used through `pipecat-ai` and `librosa`; its wheel includes PFFFT and Python-SoXR's modified libsoxr fork | LGPL-2.1-or-later for libsoxr and permissive PFFFT terms; [`1.0.0 license files`](third_party_licenses/soxr-1.0.0/), [`1.1.0 license files`](third_party_licenses/soxr-1.1.0/) | [`soxr` 1.0.0 source distribution](https://pypi.org/project/soxr/1.0.0/#files) and [1.1.0 source distribution](https://pypi.org/project/soxr/1.1.0/#files); its `libsoxr/` directory is the applicable fork source |
| `soundfile` 0.13.1 / 0.14.0 / libsndfile 1.2.2 | Platform wheels include libsndfile, which statically includes libmp3lame 3.100 and libmpg123 | LGPL-2.1-or-later for libsndfile, LGPL-2.0-or-later for libmp3lame, and LGPL-2.1 for libmpg123; [`COPYING`](third_party_licenses/libsndfile-1.2.2/COPYING), [0.13.1 wrapper license and native-library source notes](third_party_licenses/soundfile-0.13.1/), [0.14.0 notices](third_party_licenses/soundfile-0.14.0/) | [libsndfile 1.2.2 source](https://github.com/libsndfile/libsndfile/releases/tag/1.2.2) and [SoundFile 0.13.1 source distribution](https://pypi.org/project/soundfile/0.13.1/#files) and [0.14.0 source distribution](https://pypi.org/project/soundfile/0.14.0/#files) |
| `opencv-python-headless` 5.0.0.93 / FFmpeg | Platform wheels include FFmpeg shared libraries | LGPL-2.1-or-later; [`OpenCV wheel and bundled-library notices`](third_party_licenses/opencv-python-headless-5.0.0.93/) | [5.0.0.93 source distribution](https://pypi.org/project/opencv-python-headless/5.0.0.93/#files) and [FFmpeg source](https://ffmpeg.org/download.html) |
| `orjson` 3.13.0 | vLLM HTTP serialization | MPL-2.0 AND MIT (elected); [license texts](third_party_licenses/orjson-3.13.0/) | [3.13.0 source distribution](https://pypi.org/project/orjson/3.13.0/#files) |
| `certifi` 2026.10.19 | CA certificate bundle used by HTTP clients | MPL-2.0; [`LICENSE`](third_party_licenses/certifi-2026.10.19/LICENSE) | [2026.10.19 source distribution](https://pypi.org/project/certifi/2026.10.19/#files) |
| `pyzmq` 27.2.0 / libzmq 4.3.5 / libsodium 1.0.22 | Platform wheels include libzmq and libsodium shared libraries | MPL-2.0 for libzmq and ISC for libsodium; [`PyZMQ and bundled-library notices`](third_party_licenses/pyzmq-27.2.0/) | [libzmq 4.3.5 source](https://github.com/zeromq/libzmq/releases/tag/v4.3.5), [libsodium 1.0.22 source](https://github.com/jedisct1/libsodium/releases/tag/1.0.22-RELEASE), and [PyZMQ 27.2.0 source distribution](https://pypi.org/project/pyzmq/27.2.0/#files) |

These obligations apply to downstream redistributors of installed environments,
containers, or other binary bundles; they do not change XR AI's Apache-2.0
license. The standard Python installation keeps the LGPL native components in
replaceable shared-library or extension files rather than incorporating them
into XR AI source files. Anyone redistributing a built environment, container,
or other binary bundle must preserve these notices, permit replacement and
reverse engineering for debugging modifications as required by LGPL-2.1, and
accompany the LGPL components with their complete corresponding source. A
redistributor that modifies an LGPL or MPL component must also publish the
applicable modified source under that component's license. The source links
above identify the unmodified versions resolved for this release; artifact
URLs and SHA-256 hashes are pinned in the committed project locks, including
[`services/stt-server/uv.lock`](services/stt-server/uv.lock). The historical
[`dependency-manifest/uv.lock`](dependency-manifest/uv.lock) records the versions
from its earlier qualification snapshot.

### Additional transitive package notices

The qualified lock also resolves the following packages. XR AI uses them as
unmodified dependencies installed by users; their implementation is not copied
into XR AI source. Each notice directory includes the exact inspected upstream
artifact and SHA-256 hashes for the copied texts.

| Package | Version | License and notices | Dependency path |
|---|---|---|---|
| `llvmlite` | 0.47.0 | BSD-2-Clause AND Apache-2.0 WITH LLVM-exception; [license texts](third_party_licenses/llvmlite-0.47.0/) | AI and audio dependencies → `numba` → `llvmlite` |
| `nvtx` | 0.2.15 | Apache-2.0 WITH LLVM-exception; [license text](third_party_licenses/nvtx-0.2.15/) | Model services → `vllm` → `nvtx` |
| `matplotlib` | 3.11.2 | Matplotlib License 1.3+ and additional font/library terms; [license texts](third_party_licenses/matplotlib-3.11.2/) | Magpie TTS → `nemo-toolkit[tts]` → `matplotlib` |
| `regex` | 2026.9.29 | Apache-2.0 AND CNRI-Python; [license text](third_party_licenses/regex-2026.9.29/) | Voice SDK → `nltk`; model dependencies → `transformers` / `nemo-text-processing` |
| `supervisor` | 4.3.0 | BSD-derived Repoze license, including its modification notice clause; [license text](third_party_licenses/supervisor-4.3.0/) | Model services → `vllm` → `model-hosting-container-standards` → `supervisor` |
| `humming-kernels` | 0.1.19 | Apache-2.0; [license text](third_party_licenses/humming-kernels-0.1.19/) | Model services → `vllm` → `humming-kernels` |
| `quack-kernels` | 0.6.5 | Apache-2.0; [license text](third_party_licenses/quack-kernels-0.6.5/) | Model services → `vllm` → `quack-kernels` |
| `torchcodec` | 0.17.0 | BSD-3-Clause and platform-specific bundled-library terms, including NVIDIA CUDA EULA for Linux nvJPEG; [license texts and platform scope](third_party_licenses/torchcodec-0.17.0/) | Model services → `vllm` → `torchcodec` |

`AND` license expressions retain all listed terms; they are not alternative
license elections. XR AI elects the permissive FreeType License (FTL) option
for Matplotlib's FreeType dependency. Portions of this software are copyright
© The FreeType Project (https://www.freetype.org/). All rights reserved.
The complete upstream FreeType license notice, including its alternatives,
is preserved in the Matplotlib notice directory.

### OpenXR bindings

`services/openxr-service` reads head tracking through `pyopenxr`, whose
platform-independent wheel bundles the Khronos OpenXR loader (with jsoncpp
statically linked) and OpenXR API layers. `pyopenxr` also requires `glfw`,
whose Linux wheels bundle the GLFW library, and `PyOpenGL`; the service uses
neither. XR AI uses these packages unmodified; their implementation is not
copied into XR AI source.

| Package | Version | License and notices | Dependency path |
|---|---|---|---|
| `pyopenxr` | 1.1.5301 | Apache-2.0; bundled OpenXR loader and API layers Apache-2.0; bundled jsoncpp public domain or MIT; [license texts](third_party_licenses/pyopenxr-1.1.5301/) | OpenXR service → `pyopenxr` |
| `glfw` | 2.10.2 | MIT; bundled GLFW 3.4 Zlib; [license texts](third_party_licenses/glfw-2.10.2/) | OpenXR service → `pyopenxr` → `glfw` |
| `PyOpenGL` | 3.1.10 | BSD-style PyOpenGL and OpenGL-ctypes licenses; [license text](third_party_licenses/PyOpenGL-3.1.10/) | OpenXR service → `pyopenxr` → `PyOpenGL` |


### NVIDIA CUTLASS DSL packages

The following packages are covered by the NVIDIA CUTLASS DSL EULA. They are
separate from the BSD-licensed CUTLASS C++ project. Users download these
packages during installation; XR AI does not redistribute their binaries.

| Package | Version | Terms |
|---|---|---|
| `nvidia-cutlass-dsl` | 4.8.0 | NVIDIA proprietary CUTLASS DSL EULA |
| `nvidia-cutlass-dsl-libs-base` | 4.8.0 | NVIDIA proprietary CUTLASS DSL EULA |
| `nvidia-cutlass-dsl-libs-core` | 4.8.0 | NVIDIA proprietary CUTLASS DSL EULA |
| `nvidia-cutlass-dsl-libs-cu12` | 4.8.0 | NVIDIA proprietary CUTLASS DSL EULA |
| `nvidia-cutlass-dsl-libs-cu13` | 4.8.0 | NVIDIA proprietary CUTLASS DSL EULA |

The [upstream license page](https://docs.nvidia.com/cutlass/latest/media/docs/pythonDSL/license.html)
and [copied EULA with artifact provenance](third_party_licenses/nvidia-cutlass-dsl-4.8.0/)
record the applicable terms. The permissive license elections elsewhere in
this file do not apply to these proprietary packages.

### NVIDIA CloudXR Runtime SDK

`services/cloudxr-runtime` downloads the NVIDIA CloudXR Runtime SDK 6.2.0 from
public NGC on first run, verifies its pinned SHA-256, and loads its libraries
unmodified. The SDK is covered by the NVIDIA CloudXR license agreement, which
the service asks the operator to accept before starting the runtime. XR AI
does not redistribute the SDK. The SDK archive ships only this agreement; it
contains no separate notice files for the libraries it bundles, including Poco,
the CUDA runtime, and vendored OpenSSL. Both pinned architecture archives were
checked for these components and notice files.

| Component | Version | Terms |
|---|---|---|
| NVIDIA CloudXR Runtime SDK | 6.2.0 | NVIDIA CloudXR license agreement |

The [copied agreement with artifact provenance](third_party_licenses/nvidia-cloudxr-runtime-6.2.0/)
records the applicable terms. The permissive license elections elsewhere in
this file do not apply to this proprietary SDK.

The Web-XR build obtains the separate CloudXR.js client as the exact
`@nvidia/cloudxr` 6.2.0 package from the public npm registry. Its artifact
integrity is recorded in `dependency-manifest/web-xr-build/package-lock.json`;
the artifact is unchanged from the previously used NGC client tarball. This
package also carries the NVIDIA CloudXR software license agreement, not an
open-source license. The generated browser bundle remains gitignored.

orjson includes MPL-2.0-covered code in addition to its Apache-2.0 OR MIT
license choice. XR AI elects MIT for that choice; MPL-2.0 continues to apply.
Its matching source is available from the linked upstream source distribution.

### `text-unidecode` license election

`text-unidecode` 1.3 is available under the Artistic License or GPLv2+. XR AI
elects the **Artistic-1.0-Perl** option and does not rely on the GPL grant. The
package is an unmodified transitive dependency of NeMo Toolkit. Its complete
dual-license notice and Artistic License text are bundled as
[`third_party_licenses/text-unidecode-1.3/LICENSE`](third_party_licenses/text-unidecode-1.3/LICENSE),
and its corresponding source is the
[`text-unidecode` 1.3 source distribution](https://pypi.org/project/text-unidecode/1.3/#files).

## Swift (iOS / visionOS client)

Used by `client-samples/ios-visionos/`. Resolved via Swift Package Manager.

| Package | Version | License | Upstream |
|---|---|---|---|
| `LiveKitClient` (`livekit/client-sdk-swift`)            | 2.16.0       | Apache-2.0   | https://github.com/livekit/client-sdk-swift |
| `livekit/webrtc-xcframework`                            | 144.7559.3   | MIT          | https://github.com/livekit/webrtc-xcframework |
| `livekit/livekit-uniffi-xcframework`                    | 0.0.5        | Apache-2.0   | https://github.com/livekit/livekit-uniffi-xcframework |
| `swift-protobuf` (`apple/swift-protobuf`)               | 1.37.0       | Apache-2.0   | https://github.com/apple/swift-protobuf |

## Android build toolchain (`client-samples/android/`)

The bundled Gradle wrapper files are generated by
[Gradle](https://github.com/gradle/gradle):
[`gradlew`](client-samples/android/gradlew),
[`gradlew.bat`](client-samples/android/gradlew.bat),
[`gradle-wrapper.jar`](client-samples/android/gradle/wrapper/gradle-wrapper.jar),
and [`gradle-wrapper.properties`](client-samples/android/gradle/wrapper/gradle-wrapper.properties).
The properties file selects Gradle 8.9 through its `distributionUrl`.
The scripts retain their upstream copyright notices:
"Copyright © 2015-2021 the original authors" in `gradlew` and
"Copyright 2015 the original author or authors" in `gradlew.bat`.
The wrapper files are licensed under
[Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0).
The JAR contains compiled Gradle Wrapper classes and its own license text in
`META-INF/LICENSE`; the Apache-2.0 text is also bundled in [`LICENSE`](LICENSE).

The Android build uses Kotlin Gradle plugin 2.4.21 (Apache-2.0), Commons IO
2.14.0 (Apache-2.0), and Protobuf Java 3.25.9 (BSD-3-Clause). Their upstream
license and attribution texts are preserved under `third_party_licenses/`,
including the Kotlin plugin's bundled third-party notices. Commons IO and
Protobuf Java are build/test tooling dependencies; the APK uses the separately
resolved Protobuf Java Lite artifact.

Building the Android sample with the Android Gradle Plugin (declared in
`client-samples/android/gradle/libs.versions.toml`) places dual-licensed
artifacts on the build classpath, including the following, for which `xr-ai`
records a license election:

| Package | Version | Dual license | Elected | Upstream |
|---|---|---|---|---|
| Java Native Access (`net.java.dev.jna:jna`, `jna-platform`) | 5.6.0 | LGPL-2.1-or-later OR Apache-2.0 | Apache-2.0 | https://github.com/java-native-access/jna |
| `javax.annotation:javax.annotation-api`                 | 1.3.2 | CDDL-1.1 OR GPL-2.0-with-classpath-exception | CDDL-1.1 | https://github.com/eclipse-ee4j/common-annotations-api |

Neither artifact is bundled into the APK produced by the current build
configuration (verified against the resolved `releaseRuntimeClasspath`), and
`xr-ai` does not redistribute them; the election records the terms under
which each artifact is used at build time.

## License texts

The full text of each SPDX license identifier that applies to `xr-ai`'s use
of the software above (for dual-licensed artifacts, the elected license) is
available at:

- **Apache-2.0**: https://www.apache.org/licenses/LICENSE-2.0 — also bundled
  with this repository as [`LICENSE`](LICENSE).
- **BSD-3-Clause**: https://opensource.org/license/bsd-3-clause
- **BSD-2-Clause**: https://opensource.org/license/bsd-2-clause
- **HPND**: https://opensource.org/license/historical-ntu-disclaimer
- **MIT**: https://opensource.org/license/mit
- **CC-BY-4.0**: https://creativecommons.org/licenses/by/4.0/
- **CC0-1.0**: https://creativecommons.org/publicdomain/zero/1.0/
- **CDDL-1.1**: https://spdx.org/licenses/CDDL-1.1.html
- **LGPL-2.1-or-later**: bundled with the applicable components under
  [`third_party_licenses/`](third_party_licenses/)
- **LGPL-2.1-only** and **LGPL-2.0-or-later**: bundled with the applicable
  components under [`third_party_licenses/`](third_party_licenses/)
- **MPL-2.0**: bundled with the applicable components under
  [`third_party_licenses/`](third_party_licenses/)
- **Artistic-1.0-Perl**: bundled as
  [`third_party_licenses/text-unidecode-1.3/LICENSE`](third_party_licenses/text-unidecode-1.3/LICENSE)

Each upstream project repository linked above includes its own canonical
license file (typically `LICENSE`, `LICENSE.txt`, or `COPYING`).

## Bundled license file index

The following index links all preserved license files under
`third_party_licenses/`, including licenses for bundled native libraries, fonts,
and other upstream components. The upstream texts are preserved unchanged;
refer to the component disclosures above for applicable license elections.

| Component | Preserved license file |
|---|---|
| `certifi-2026.10.19` | [`LICENSE`](third_party_licenses/certifi-2026.10.19/LICENSE) |
| `glfw-2.10.2` | [`LICENSE.glfw`](third_party_licenses/glfw-2.10.2/LICENSE.glfw) |
| `glfw-2.10.2` | [`LICENSE.txt`](third_party_licenses/glfw-2.10.2/LICENSE.txt) |
| `instanttensor-0.2.2` | [`LICENSE`](third_party_licenses/instanttensor-0.2.2/LICENSE) |
| `libsndfile-1.2.2` | [`COPYING`](third_party_licenses/libsndfile-1.2.2/COPYING) |
| `llvmlite-0.47.0` | [`LICENSE`](third_party_licenses/llvmlite-0.47.0/LICENSE) |
| `llvmlite-0.47.0` | [`LICENSE.thirdparty`](third_party_licenses/llvmlite-0.47.0/LICENSE.thirdparty) |
| `matplotlib-3.11.2` | [`FTL.TXT`](third_party_licenses/matplotlib-3.11.2/FTL.TXT) |
| `matplotlib-3.11.2` | [`LICENSE`](third_party_licenses/matplotlib-3.11.2/LICENSE) |
| `matplotlib-3.11.2` | [`LICENSE_AMSFONTS`](third_party_licenses/matplotlib-3.11.2/LICENSE_AMSFONTS) |
| `matplotlib-3.11.2` | [`LICENSE_BAKOMA`](third_party_licenses/matplotlib-3.11.2/LICENSE_BAKOMA) |
| `matplotlib-3.11.2` | [`LICENSE_COLORBREWER`](third_party_licenses/matplotlib-3.11.2/LICENSE_COLORBREWER) |
| `matplotlib-3.11.2` | [`LICENSE_COURIERTEN`](third_party_licenses/matplotlib-3.11.2/LICENSE_COURIERTEN) |
| `matplotlib-3.11.2` | [`LICENSE_DEJAVU`](third_party_licenses/matplotlib-3.11.2/LICENSE_DEJAVU) |
| `matplotlib-3.11.2` | [`LICENSE_FONT_AWESOME`](third_party_licenses/matplotlib-3.11.2/LICENSE_FONT_AWESOME) |
| `matplotlib-3.11.2` | [`LICENSE_FREETYPE`](third_party_licenses/matplotlib-3.11.2/LICENSE_FREETYPE) |
| `matplotlib-3.11.2` | [`LICENSE_HARFBUZZ`](third_party_licenses/matplotlib-3.11.2/LICENSE_HARFBUZZ) |
| `matplotlib-3.11.2` | [`LICENSE_JSXTOOLS_RESIZE_OBSERVER`](third_party_licenses/matplotlib-3.11.2/LICENSE_JSXTOOLS_RESIZE_OBSERVER) |
| `matplotlib-3.11.2` | [`LICENSE_LAST_RESORT_FONT`](third_party_licenses/matplotlib-3.11.2/LICENSE_LAST_RESORT_FONT) |
| `matplotlib-3.11.2` | [`LICENSE_LIBRAQM`](third_party_licenses/matplotlib-3.11.2/LICENSE_LIBRAQM) |
| `matplotlib-3.11.2` | [`LICENSE_QT4_EDITOR`](third_party_licenses/matplotlib-3.11.2/LICENSE_QT4_EDITOR) |
| `matplotlib-3.11.2` | [`LICENSE_SHEENBIDI`](third_party_licenses/matplotlib-3.11.2/LICENSE_SHEENBIDI) |
| `matplotlib-3.11.2` | [`LICENSE_SOLARIZED`](third_party_licenses/matplotlib-3.11.2/LICENSE_SOLARIZED) |
| `matplotlib-3.11.2` | [`LICENSE_STIX`](third_party_licenses/matplotlib-3.11.2/LICENSE_STIX) |
| `matplotlib-3.11.2` | [`LICENSE_YORICK`](third_party_licenses/matplotlib-3.11.2/LICENSE_YORICK) |
| `matplotlib-3.11.2` | [`copying`](third_party_licenses/matplotlib-3.11.2/copying) |
| `num2words-0.5.14` | [`COPYING`](third_party_licenses/num2words-0.5.14/COPYING) |
| `nvidia-cloudxr-runtime-6.2.0` | [`LICENSE.txt`](third_party_licenses/nvidia-cloudxr-runtime-6.2.0/LICENSE.txt) |
| `nvtx-0.2.15` | [`LICENSE.txt`](third_party_licenses/nvtx-0.2.15/LICENSE.txt) |
| `opencv-python-headless-5.0.0.93` | [`LICENSE-3RD-PARTY.txt`](third_party_licenses/opencv-python-headless-5.0.0.93/LICENSE-3RD-PARTY.txt) |
| `opencv-python-headless-5.0.0.93` | [`LICENSE.txt`](third_party_licenses/opencv-python-headless-5.0.0.93/LICENSE.txt) |
| `pycountry-26.2.16` | [`LICENSE.txt`](third_party_licenses/pycountry-26.2.16/LICENSE.txt) |
| `pyjwt-2.15.1` | [`LICENSE`](third_party_licenses/pyjwt-2.15.1/LICENSE) |
| `PyOpenGL-3.1.10` | [`license.txt`](third_party_licenses/PyOpenGL-3.1.10/license.txt) |
| `pyopenxr-1.1.5301` | [`LICENSE`](third_party_licenses/pyopenxr-1.1.5301/LICENSE) |
| `pyopenxr-1.1.5301` | [`LICENSE.jsoncpp`](third_party_licenses/pyopenxr-1.1.5301/LICENSE.jsoncpp) |
| `pyopenxr-1.1.5301` | [`LICENSE.openxr-sdk`](third_party_licenses/pyopenxr-1.1.5301/LICENSE.openxr-sdk) |
| `pyzmq-27.2.0` | [`LICENSE`](third_party_licenses/pyzmq-27.2.0/LICENSE) |
| `pyzmq-27.2.0` | [`LICENSE.libsodium`](third_party_licenses/pyzmq-27.2.0/LICENSE.libsodium) |
| `pyzmq-27.2.0` | [`LICENSE.tornado`](third_party_licenses/pyzmq-27.2.0/LICENSE.tornado) |
| `pyzmq-27.2.0` | [`LICENSE.zeromq`](third_party_licenses/pyzmq-27.2.0/LICENSE.zeromq) |
| `quack-kernels-0.6.5` | [`LICENSE`](third_party_licenses/quack-kernels-0.6.5/LICENSE) |
| `regex-2026.9.29` | [`LICENSE.txt`](third_party_licenses/regex-2026.9.29/LICENSE.txt) |
| `soundfile-0.13.1` | [`COPYING.libsndfile`](third_party_licenses/soundfile-0.13.1/COPYING.libsndfile) |
| `soundfile-0.13.1` | [`LICENSE`](third_party_licenses/soundfile-0.13.1/LICENSE) |
| `soxr-1.0.0` | [`COPYING.LGPL`](third_party_licenses/soxr-1.0.0/COPYING.LGPL) |
| `soxr-1.0.0` | [`LICENSE`](third_party_licenses/soxr-1.0.0/LICENSE) |
| `soxr-1.0.0` | [`LICENSE-PFFFT`](third_party_licenses/soxr-1.0.0/LICENSE-PFFFT) |
| `soxr-1.0.0` | [`LICENSE-libsoxr`](third_party_licenses/soxr-1.0.0/LICENSE-libsoxr) |
| `soundfile-0.14.0` | [`LICENSE`](third_party_licenses/soundfile-0.14.0/LICENSE) |
| `soundfile-0.14.0` | [`COPYING.libsndfile`](third_party_licenses/soundfile-0.14.0/COPYING.libsndfile) |
| `soxr-1.1.0` | [`COPYING.LGPL`](third_party_licenses/soxr-1.1.0/COPYING.LGPL) |
| `soxr-1.1.0` | [`LICENSE-PFFFT`](third_party_licenses/soxr-1.1.0/LICENSE-PFFFT) |
| `soxr-1.1.0` | [`LICENSE-libsoxr`](third_party_licenses/soxr-1.1.0/LICENSE-libsoxr) |
| `soxr-1.1.0` | [`LICENSE`](third_party_licenses/soxr-1.1.0/LICENSE) |
| `supervisor-4.3.0` | [`LICENSES.txt`](third_party_licenses/supervisor-4.3.0/LICENSES.txt) |
| `text-unidecode-1.3` | [`LICENSE`](third_party_licenses/text-unidecode-1.3/LICENSE) |
| `torchcodec-0.17.0` | [`COPYING.dav1d`](third_party_licenses/torchcodec-0.17.0/COPYING.dav1d) |
| `torchcodec-0.17.0` | [`LICENSE`](third_party_licenses/torchcodec-0.17.0/LICENSE) |
| `torchcodec-0.17.0` | [`LICENSE.libavif`](third_party_licenses/torchcodec-0.17.0/LICENSE.libavif) |
| `torchcodec-0.17.0` | [`LICENSE.libjpeg-turbo`](third_party_licenses/torchcodec-0.17.0/LICENSE.libjpeg-turbo) |
| `torchcodec-0.17.0` | [`LICENSE.libnvjpeg-NVIDIA-CUDA-EULA.txt`](third_party_licenses/torchcodec-0.17.0/LICENSE.libnvjpeg-NVIDIA-CUDA-EULA.txt) |
| `torchcodec-0.17.0` | [`LICENSE.libpng`](third_party_licenses/torchcodec-0.17.0/LICENSE.libpng) |
| `torchcodec-0.17.0` | [`LICENSE.libwebp`](third_party_licenses/torchcodec-0.17.0/LICENSE.libwebp) |
| `torchcodec-0.17.0` | [`LICENSE.libyuv`](third_party_licenses/torchcodec-0.17.0/LICENSE.libyuv) |
| `torchcodec-0.17.0` | [`LICENSE.zlib`](third_party_licenses/torchcodec-0.17.0/LICENSE.zlib) |
| `tqdm-4.70.1` | [`LICENCE`](third_party_licenses/tqdm-4.70.1/LICENCE) |
| `urllib3-2.8.0` | [`LICENSE.txt`](third_party_licenses/urllib3-2.8.0/LICENSE.txt) |
| `pipecat-ai-1.14.0` | [`LICENSE`](third_party_licenses/pipecat-ai-1.14.0/LICENSE) |
| `pillow-13.0.0` | [`LICENSE`](third_party_licenses/pillow-13.0.0/LICENSE) |
| `onnxruntime-1.31.0` | [`LICENSE`](third_party_licenses/onnxruntime-1.31.0/LICENSE) |
| `onnxruntime-1.31.0` | [`LICENSE.thirdparty`](third_party_licenses/onnxruntime-1.31.0/LICENSE.thirdparty) |
| `protobuf-7.36.1` | [`LICENSE`](third_party_licenses/protobuf-7.36.1/LICENSE) |
| `nccl-extensions-0.1.0` | [`LICENSE.txt`](third_party_licenses/nccl-extensions-0.1.0/LICENSE.txt) |
| `oss-harmony-0.0.11` | [`LICENSE`](third_party_licenses/oss-harmony-0.0.11/LICENSE) |
| `protobuf-7.36.2` | [`LICENSE`](third_party_licenses/protobuf-7.36.2/LICENSE) |
| `pydantic-2.14.4` | [`LICENSE`](third_party_licenses/pydantic-2.14.4/LICENSE) |
| `pydantic-core-2.50.5` | [`LICENSE`](third_party_licenses/pydantic-core-2.50.5/LICENSE) |
| `dnspython-2.9.2` | [`LICENSE`](third_party_licenses/dnspython-2.9.2/LICENSE) |
| `opentelemetry-api-1.45.2` | [`LICENSE`](third_party_licenses/opentelemetry-api-1.45.2/LICENSE) |
| `opentelemetry-sdk-1.45.2` | [`LICENSE`](third_party_licenses/opentelemetry-sdk-1.45.2/LICENSE) |
| `opentelemetry-semantic-conventions-0.66b2` | [`LICENSE`](third_party_licenses/opentelemetry-semantic-conventions-0.66b2/LICENSE) |
| `flashinfer-python-0.7.2.post1` | [`LICENSE.kda-for-kda.txt`](third_party_licenses/flashinfer-python-0.7.2.post1/licenses/LICENSE.kda-for-kda.txt) |
| `flashinfer-python-0.7.2.post1` | [`LICENSE`](third_party_licenses/flashinfer-python-0.7.2.post1/licenses/LICENSE) |
| `flashinfer-python-0.7.2.post1` | [`LICENSE.kda-for-kda`](third_party_licenses/flashinfer-python-0.7.2.post1/licenses/licenses/LICENSE.kda-for-kda) |
| `huggingface-hub-2.2.0` | [`LICENSE`](third_party_licenses/huggingface-hub-2.2.0/licenses/LICENSE) |
| `humming-kernels-0.1.19` | [`LICENSE`](third_party_licenses/humming-kernels-0.1.19/licenses/LICENSE) |
| `nvidia-cudnn-cu13-9.24.0.43` | [`License.txt`](third_party_licenses/nvidia-cudnn-cu13-9.24.0.43/licenses/License.txt) |
| `nvidia-cutlass-dsl-4.8.0` | [`LICENSE`](third_party_licenses/nvidia-cutlass-dsl-4.8.0/licenses/LICENSE) |
| `nvidia-cutlass-dsl-libs-base-4.8.0` | [`LICENSE`](third_party_licenses/nvidia-cutlass-dsl-libs-base-4.8.0/licenses/LICENSE) |
| `nvidia-cutlass-dsl-libs-core-4.8.0` | [`LICENSE`](third_party_licenses/nvidia-cutlass-dsl-libs-core-4.8.0/licenses/LICENSE) |
| `nvidia-cutlass-dsl-libs-cu12-4.8.0` | [`LICENSE`](third_party_licenses/nvidia-cutlass-dsl-libs-cu12-4.8.0/licenses/LICENSE) |
| `nvidia-cutlass-dsl-libs-cu13-4.8.0` | [`LICENSE`](third_party_licenses/nvidia-cutlass-dsl-libs-cu13-4.8.0/licenses/LICENSE) |
| `nvidia-nccl-cu13-2.30.7` | [`License.txt`](third_party_licenses/nvidia-nccl-cu13-2.30.7/licenses/License.txt) |
| `nvidia-nccl-cu13-2.30.7` | [`LICENSE.upstream.txt`](third_party_licenses/nvidia-nccl-cu13-2.30.7/licenses/LICENSE.upstream.txt) |
| `orjson-3.13.0` | [`LICENSE-APACHE`](third_party_licenses/orjson-3.13.0/licenses/LICENSE-APACHE) |
| `orjson-3.13.0` | [`LICENSE-MPL-2.0`](third_party_licenses/orjson-3.13.0/licenses/LICENSE-MPL-2.0) |
| `orjson-3.13.0` | [`LICENSE-MIT`](third_party_licenses/orjson-3.13.0/licenses/LICENSE-MIT) |
| `tokenspeed-mla-2.0.3` | [`LICENSE`](third_party_licenses/tokenspeed-mla-2.0.3/licenses/LICENSE) |
| `torch-2.14.0` | [`LICENSE`](third_party_licenses/torch-2.14.0/licenses/LICENSE) |
| `torch-2.14.0` | [`LICENSE`](third_party_licenses/torch-2.14.0/torch/_vendor/packaging/LICENSE) |
| `torch-2.14.0` | [`LICENSE.APACHE`](third_party_licenses/torch-2.14.0/torch/_vendor/packaging/LICENSE.APACHE) |
| `torch-2.14.0` | [`LICENSE.BSD`](third_party_licenses/torch-2.14.0/torch/_vendor/packaging/LICENSE.BSD) |
| `torch-2.14.0` | [`LICENSE`](third_party_licenses/torch-2.14.0/torch/_vendor/quack/LICENSE) |
| `torch-2.14.0` | [`LICENSE`](third_party_licenses/torch-2.14.0/licenses/third_party/benchmark/LICENSE) |
| `torch-2.14.0` | [`LICENSE`](third_party_licenses/torch-2.14.0/licenses/third_party/composable_kernel/LICENSE) |
| `torch-2.14.0` | [`LICENSE`](third_party_licenses/torch-2.14.0/licenses/third_party/NNPACK/LICENSE) |
| `torch-2.14.0` | [`LICENSE`](third_party_licenses/torch-2.14.0/licenses/third_party/miniz-3.0.2/LICENSE) |
| `torch-2.14.0` | [`LICENSE`](third_party_licenses/torch-2.14.0/licenses/third_party/perfetto/LICENSE) |
| `torch-2.14.0` | [`LICENSE`](third_party_licenses/torch-2.14.0/licenses/third_party/pthreadpool/LICENSE) |
| `torch-2.14.0` | [`LICENSE`](third_party_licenses/torch-2.14.0/licenses/third_party/ideep/LICENSE) |
| `torch-2.14.0` | [`LICENSE`](third_party_licenses/torch-2.14.0/licenses/third_party/onnx/LICENSE) |
| `torch-2.14.0` | [`LICENSE`](third_party_licenses/torch-2.14.0/licenses/third_party/pybind11/LICENSE) |
| `torch-2.14.0` | [`LICENSE`](third_party_licenses/torch-2.14.0/licenses/third_party/fmt/LICENSE) |
| `torch-2.14.0` | [`LICENSE`](third_party_licenses/torch-2.14.0/licenses/third_party/gloo/LICENSE) |
| `torch-2.14.0` | [`LICENSE.txt`](third_party_licenses/torch-2.14.0/licenses/third_party/tensorpipe/LICENSE.txt) |
| `torch-2.14.0` | [`LICENSE`](third_party_licenses/torch-2.14.0/licenses/third_party/mimalloc/LICENSE) |
| `torch-2.14.0` | [`LICENSE`](third_party_licenses/torch-2.14.0/licenses/third_party/fbgemm/LICENSE) |
| `torch-2.14.0` | [`LICENSE`](third_party_licenses/torch-2.14.0/licenses/third_party/kineto/LICENSE) |
| `torch-2.14.0` | [`LICENSE.rst`](third_party_licenses/torch-2.14.0/licenses/third_party/python-peachpy/LICENSE.rst) |
| `torch-2.14.0` | [`LICENSE.txt`](third_party_licenses/torch-2.14.0/licenses/third_party/VulkanMemoryAllocator/LICENSE.txt) |
| `torch-2.14.0` | [`LICENSE`](third_party_licenses/torch-2.14.0/licenses/third_party/FXdiv/LICENSE) |
| `torch-2.14.0` | [`LICENSE`](third_party_licenses/torch-2.14.0/licenses/third_party/aiter/LICENSE) |
| `torch-2.14.0` | [`LICENSE`](third_party_licenses/torch-2.14.0/licenses/third_party/XNNPACK/LICENSE) |
| `torch-2.14.0` | [`LICENSE.txt`](third_party_licenses/torch-2.14.0/licenses/third_party/cudnn_frontend/LICENSE.txt) |
| `torch-2.14.0` | [`LICENSE`](third_party_licenses/torch-2.14.0/licenses/third_party/googletest/LICENSE) |
| `torch-2.14.0` | [`LICENSE.txt`](third_party_licenses/torch-2.14.0/licenses/third_party/sleef/LICENSE.txt) |
| `torch-2.14.0` | [`LICENSE`](third_party_licenses/torch-2.14.0/licenses/third_party/flatbuffers/LICENSE) |
| `torch-2.14.0` | [`LICENSE`](third_party_licenses/torch-2.14.0/licenses/third_party/psimd/LICENSE) |
| `torch-2.14.0` | [`LICENSE`](third_party_licenses/torch-2.14.0/licenses/third_party/flash-attention/LICENSE) |
| `torch-2.14.0` | [`LICENSE.txt`](third_party_licenses/torch-2.14.0/licenses/third_party/cutlass/LICENSE.txt) |
| `torch-2.14.0` | [`LICENSE`](third_party_licenses/torch-2.14.0/licenses/third_party/cpp-httplib/LICENSE) |
| `torch-2.14.0` | [`LICENSE.txt`](third_party_licenses/torch-2.14.0/licenses/third_party/llvm-openmp/LICENSE.txt) |
| `torch-2.14.0` | [`LICENSE`](third_party_licenses/torch-2.14.0/licenses/third_party/cpuinfo/LICENSE) |
| `torch-2.14.0` | [`LICENSE`](third_party_licenses/torch-2.14.0/licenses/third_party/FP16/LICENSE) |
| `torch-2.14.0` | [`LICENSE`](third_party_licenses/torch-2.14.0/licenses/third_party/mslk/LICENSE) |
| `torch-2.14.0` | [`LICENSE`](third_party_licenses/torch-2.14.0/licenses/third_party/protobuf/LICENSE) |
| `torch-2.14.0` | [`LICENSE.txt`](third_party_licenses/torch-2.14.0/licenses/third_party/NVTX/LICENSE.txt) |
| `torch-2.14.0` | [`LICENSE.txt`](third_party_licenses/torch-2.14.0/licenses/third_party/NVTX/python/LICENSE.txt) |
| `torch-2.14.0` | [`LICENSE`](third_party_licenses/torch-2.14.0/licenses/third_party/NVTX/rust/LICENSE) |
| `torch-2.14.0` | [`LICENSE.txt`](third_party_licenses/torch-2.14.0/licenses/third_party/NVTX/docs/LICENSE.txt) |
| `torch-2.14.0` | [`LICENSE`](third_party_licenses/torch-2.14.0/licenses/third_party/protobuf/third_party/benchmark/LICENSE) |
| `torch-2.14.0` | [`LICENSE`](third_party_licenses/torch-2.14.0/licenses/third_party/protobuf/third_party/utf8_range/LICENSE) |
| `torch-2.14.0` | [`LICENSE`](third_party_licenses/torch-2.14.0/licenses/third_party/protobuf/third_party/googletest/LICENSE) |
| `torch-2.14.0` | [`LICENSE`](third_party_licenses/torch-2.14.0/licenses/third_party/protobuf/third_party/googletest/googletest/LICENSE) |
| `torch-2.14.0` | [`LICENSE`](third_party_licenses/torch-2.14.0/licenses/third_party/protobuf/third_party/googletest/googlemock/LICENSE) |
| `torch-2.14.0` | [`LICENSE`](third_party_licenses/torch-2.14.0/licenses/third_party/protobuf/third_party/googletest/googlemock/scripts/generator/LICENSE) |
| `torch-2.14.0` | [`LICENSE`](third_party_licenses/torch-2.14.0/licenses/third_party/mslk/mslk/attention/flash_attn/LICENSE) |
| `torch-2.14.0` | [`LICENSE`](third_party_licenses/torch-2.14.0/licenses/third_party/mslk/external/composable_kernel/LICENSE) |
| `torch-2.14.0` | [`LICENSE.txt`](third_party_licenses/torch-2.14.0/licenses/third_party/mslk/external/hipify_torch/LICENSE.txt) |
| `torch-2.14.0` | [`LICENSE`](third_party_licenses/torch-2.14.0/licenses/third_party/mslk/external/googletest/LICENSE) |
| `torch-2.14.0` | [`LICENSE.txt`](third_party_licenses/torch-2.14.0/licenses/third_party/mslk/external/cutlass/LICENSE.txt) |
| `torch-2.14.0` | [`LICENSE.txt`](third_party_licenses/torch-2.14.0/licenses/third_party/mslk/external/cutlass/python/LICENSE.txt) |
| `torch-2.14.0` | [`LICENSE`](third_party_licenses/torch-2.14.0/licenses/third_party/cpuinfo/deps/clog/LICENSE) |
| `torch-2.14.0` | [`LICENSE.txt`](third_party_licenses/torch-2.14.0/licenses/third_party/cutlass/python/LICENSE.txt) |
| `torch-2.14.0` | [`LICENSE`](third_party_licenses/torch-2.14.0/licenses/third_party/flash-attention/flash_attn/cute/LICENSE) |
| `torch-2.14.0` | [`LICENSE`](third_party_licenses/torch-2.14.0/licenses/third_party/flash-attention/third_party/aiter/LICENSE) |
| `torch-2.14.0` | [`LICENSE`](third_party_licenses/torch-2.14.0/licenses/third_party/flash-attention/third_party/aiter/3rdparty/composable_kernel/LICENSE) |
| `torch-2.14.0` | [`LICENSE`](third_party_licenses/torch-2.14.0/licenses/third_party/flash-attention/csrc/composable_kernel/LICENSE) |
| `torch-2.14.0` | [`LICENSE.txt`](third_party_licenses/torch-2.14.0/licenses/third_party/flash-attention/csrc/cutlass/LICENSE.txt) |
| `torch-2.14.0` | [`LICENSE.txt`](third_party_licenses/torch-2.14.0/licenses/third_party/flash-attention/csrc/cutlass/python/LICENSE.txt) |
| `torch-2.14.0` | [`LICENSE`](third_party_licenses/torch-2.14.0/licenses/third_party/flatbuffers/dart/LICENSE) |
| `torch-2.14.0` | [`LICENSE`](third_party_licenses/torch-2.14.0/licenses/third_party/flatbuffers/swift/LICENSE) |
| `torch-2.14.0` | [`LICENSE`](third_party_licenses/torch-2.14.0/licenses/third_party/aiter/3rdparty/composable_kernel/LICENSE) |
| `torch-2.14.0` | [`LICENSE`](third_party_licenses/torch-2.14.0/licenses/third_party/kineto/libkineto/third_party/fmt/LICENSE) |
| `torch-2.14.0` | [`LICENSE`](third_party_licenses/torch-2.14.0/licenses/third_party/kineto/libkineto/third_party/dynolog_headers/LICENSE) |
| `torch-2.14.0` | [`LICENSE`](third_party_licenses/torch-2.14.0/licenses/third_party/kineto/libkineto/third_party/googletest/LICENSE) |
| `torch-2.14.0` | [`LICENSE`](third_party_licenses/torch-2.14.0/licenses/third_party/fbgemm/external/composable_kernel/LICENSE) |
| `torch-2.14.0` | [`LICENSE.txt`](third_party_licenses/torch-2.14.0/licenses/third_party/fbgemm/external/hipify_torch/LICENSE.txt) |
| `torch-2.14.0` | [`LICENSE`](third_party_licenses/torch-2.14.0/licenses/third_party/fbgemm/external/googletest/LICENSE) |
| `torch-2.14.0` | [`LICENSE.txt`](third_party_licenses/torch-2.14.0/licenses/third_party/fbgemm/external/cutlass/LICENSE.txt) |
| `torch-2.14.0` | [`LICENSE`](third_party_licenses/torch-2.14.0/licenses/third_party/fbgemm/external/cpuinfo/LICENSE) |
| `torch-2.14.0` | [`LICENSE`](third_party_licenses/torch-2.14.0/licenses/third_party/fbgemm/external/cpuinfo/deps/clog/LICENSE) |
| `torch-2.14.0` | [`LICENSE.txt`](third_party_licenses/torch-2.14.0/licenses/third_party/fbgemm/external/cutlass/python/LICENSE.txt) |
| `torch-2.14.0` | [`LICENSE`](third_party_licenses/torch-2.14.0/licenses/third_party/fbgemm/fbgemm_gpu/src/quantize_ops/mx/LICENSE) |
| `torch-2.14.0` | [`LICENSE`](third_party_licenses/torch-2.14.0/licenses/third_party/fbgemm/fbgemm_gpu/test/quantize/mx/LICENSE) |
| `torch-2.14.0` | [`LICENSE`](third_party_licenses/torch-2.14.0/licenses/third_party/fbgemm/fbgemm_gpu/experimental/hstu/LICENSE) |
| `torch-2.14.0` | [`LICENSE`](third_party_licenses/torch-2.14.0/licenses/third_party/tensorpipe/third_party/libuv/LICENSE) |
| `torch-2.14.0` | [`LICENSE`](third_party_licenses/torch-2.14.0/licenses/third_party/tensorpipe/third_party/pybind11/LICENSE) |
| `torch-2.14.0` | [`LICENSE`](third_party_licenses/torch-2.14.0/licenses/third_party/tensorpipe/third_party/googletest/LICENSE) |
| `torch-2.14.0` | [`LICENSE`](third_party_licenses/torch-2.14.0/licenses/third_party/tensorpipe/third_party/libnop/LICENSE) |
| `torch-2.14.0` | [`LICENSE`](third_party_licenses/torch-2.14.0/licenses/third_party/tensorpipe/third_party/googletest/googletest/LICENSE) |
| `torch-2.14.0` | [`LICENSE`](third_party_licenses/torch-2.14.0/licenses/third_party/tensorpipe/third_party/googletest/googlemock/LICENSE) |
| `torch-2.14.0` | [`LICENSE`](third_party_licenses/torch-2.14.0/licenses/third_party/tensorpipe/third_party/googletest/googlemock/scripts/generator/LICENSE) |
| `torch-2.14.0` | [`LICENSE`](third_party_licenses/torch-2.14.0/licenses/third_party/gemmlowp/gemmlowp/LICENSE) |
| `torch-2.14.0` | [`LICENSE`](third_party_licenses/torch-2.14.0/licenses/third_party/onnx/third_party/pybind11/LICENSE) |
| `torch-2.14.0` | [`LICENSE`](third_party_licenses/torch-2.14.0/licenses/third_party/ideep/mkl-dnn/LICENSE) |
| `torch-2.14.0` | [`LICENSE`](third_party_licenses/torch-2.14.0/licenses/third_party/ideep/mkl-dnn/third_party/opencl/LICENSE) |
| `torch-2.14.0` | [`LICENSE`](third_party_licenses/torch-2.14.0/licenses/third_party/ideep/mkl-dnn/third_party/gtest/LICENSE) |
| `torchvision-0.29.0` | [`LICENSE`](third_party_licenses/torchvision-0.29.0/LICENSE) |
| `transformers-5.20.2` | [`LICENSE`](third_party_licenses/transformers-5.20.2/licenses/LICENSE) |
| `triton-windows-3.8.0.post29` | [`LICENSE`](third_party_licenses/triton-windows-3.8.0.post29/licenses/LICENSE) |
| `vllm-0.33.0` | [`LICENSE`](third_party_licenses/vllm-0.33.0/licenses/LICENSE) |
| `vllm-0.33.0` | [`LICENSE`](third_party_licenses/vllm-0.33.0/vllm/third_party/flash_linear_attention/LICENSE) |
| `xgrammar-0.2.8` | [`LICENSE`](third_party_licenses/xgrammar-0.2.8/licenses/LICENSE) |
| `tokenspeed-mla-2.0.3` | [`THIRDPARTYNOTICES`](third_party_licenses/tokenspeed-mla-2.0.3/licenses/THIRDPARTYNOTICES) |
| `commons-io-2.14.0` | [`META-INF/LICENSE.txt`](third_party_licenses/commons-io-2.14.0/META-INF/LICENSE.txt) |
| `protobuf-java-3.25.9` | [`LICENSE`](third_party_licenses/protobuf-java-3.25.9/LICENSE) |
| `kotlin-gradle-plugin-2.4.21` | [`LICENSE`](third_party_licenses/kotlin-gradle-plugin-2.4.21/LICENSE) |
| `kotlin-gradle-plugin-2.4.21` | [`META-INF/LICENSE`](third_party_licenses/kotlin-gradle-plugin-2.4.21/META-INF/LICENSE) |
| `kotlin-gradle-plugin-2.4.21` | [`META-INF/LICENSE.txt`](third_party_licenses/kotlin-gradle-plugin-2.4.21/META-INF/LICENSE.txt) |
| `kotlin-gradle-plugin-2.4.21` | [`driver/package/LICENSE`](third_party_licenses/kotlin-gradle-plugin-2.4.21/driver/package/LICENSE) |
| `kotlin-gradle-plugin-2.4.21` | [`META-INF/COPYRIGHT`](third_party_licenses/kotlin-gradle-plugin-2.4.21/META-INF/COPYRIGHT) |

## Updating this file

When adding, removing, or upgrading a third-party dependency:

1. Update the relevant manifest — `pyproject.toml` (Python),
   `Package.swift` (Swift), `gradle/libs.versions.toml` (Android), or the
   web client's manifest.
2. Update [`DEPENDENCIES.md`](DEPENDENCIES.md) — the internal/external
   dependency map.
3. Inspect the resolved wheel and source metadata, including bundled native
   libraries and their native versions, for license and attribution terms.
4. Update this file and copy the exact upstream license, attribution, and
   native-library source notices into [`third_party_licenses/`](third_party_licenses/).
5. Run `uv run --locked --project tests pytest tests/test_third_party_notices.py`
   from the repository root to verify that the
   notice versions and bundled texts cover the committed project locks and historical snapshot.

All updates belong in the same commit.
