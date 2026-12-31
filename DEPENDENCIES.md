<!--
  SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
  SPDX-License-Identifier: Apache-2.0
-->

# Dependency Map

The exact Python project inventory below is generated from the repository's
`pyproject.toml` files. Do not edit that section by hand. After adding, removing,
renaming, or changing a Python project, run:

```bash
uv run --script .github/scripts/generate_dependency_map.py
```

The local pre-commit hook normally regenerates it automatically, and CI rejects
drift with the same command in its failure message. Package responsibilities and
usage guidance live in the package READMEs and under `docs/source/`; the curated
rules at the end of this file record only dependency boundaries that cannot be
derived from project metadata.

## Python version

Most repository Python projects require Python 3.11 through 3.14. CloudXR
runtime, OpenXR service, and Magpie TTS stop at Python 3.13 because their
native dependencies do not publish Python 3.14 wheels. The generated inventory
records each declaration, while `.github/workflows/lock-check.yml` runs
`uv lock --check` on each independent environment and
`uv lock --dry-run --upgrade` on each library to check resolution without writing a lock.
Each lock covers the project's declared Python range. Lock resolution does not
prove that installable artifacts exist
for every interpreter and platform.

The non-GPU pytest matrix in `.github/workflows/tests.yml` covers Python 3.11
through 3.14. GPU qualification remains on Python 3.12. Loosening a project's
upper bound requires coordinated qualification, even when an individual
dependency publishes newer Python wheels.

## Dependency qualification

Commit a separate `uv.lock` for each sample application, model launcher,
standalone service, evaluation environment and the test suite. Shared libraries
declare dependency ranges in `pyproject.toml`. Their consuming environments
lock the resolved versions, including transitive dependencies.
Repository sample and test commands use uv's
`--locked` mode to install from these locks without resolving new versions.
Pre-commit and CI run `.github/scripts/check_project_locks.py` to reject missing
or stale project locks. Commit affected locks with dependency declaration changes.

The canonical [dependency workflow](docs/source/guides/contributing-and-conventions.md#dependency-qualification)
describes targeted upgrades, fresh resolution, and validation. Universal locks
retain each project's Python/platform range; they do not guarantee GPU, driver,
or model compatibility without runtime qualification.
Build-system requirements remain separate from runtime locks.

`dependency-manifest/qualification.toml` retains the package-index cutoff and
exceptions for the historical qualification snapshot. It is an explicit input to inventory refresh tooling,
not a configuration that sample launches need to inherit. `dependency-manifest/`
contains the aggregate Python dependency inventory at that qualification point.
It excludes the projects listed in the generator's `EXCLUDED_PROJECTS`, including
Speaker STT because its NeMo sources conflict with other ASR sources.

Regenerate that snapshot only for a qualification or targeted security refresh
with `uv run --script .github/scripts/generate_dependency_manifest.py`; commit
its generated project and lock together. Pre-commit and CI re-resolve changed
Python snapshots and compare both files. Ordinary per-project lock updates do
not regenerate it. The manifest generator pins its uv version and divides
incompatible vLLM and other dependencies into mutually exclusive extras.
Nothing installs runtime environments from that aggregate directory.

The same directory holds the client lockfiles. Refresh an affected client lock
with a targeted exact SDK pin, and refresh all of them when the cutoff moves;
the `dependency-manifest` workflow repeats each step and fails on drift:

- `dependency-manifest/android/*.lockfile`: delete the existing files, then from
  `client-samples/android/` run `./gradlew dependencies :app:dependencies
  --write-locks`. Gradle merges into an existing lockfile, and it has no
  publish-date bound: its selection rules see version strings, not upload
  times. The snapshot is a function of the catalog, the plugin versions, and
  their published transitive metadata; the workflow regenerates it from
  nothing and fails on any difference, which is what catches a floating version.
- `dependency-manifest/web-xr-build/package-lock.json`: run
  `.github/scripts/refresh_web_lock.sh`; it uses the historical qualification cutoff
  and a pinned npm. This is a point-in-time snapshot: `build.sh` in the real
  sample resolves unbounded and may install newer versions. An exact transitive
  pin published after the cutoff fails the resolve rather than floating.

For machine-readable SPDX and CycloneDX inventories of the committed snapshots,
refer to [Software bill of materials](docs/source/guides/sbom.md).

## Generated Python project inventory

<!-- BEGIN GENERATED PYTHON DEPENDENCY MAP -->

<!-- Generated by .github/scripts/generate_dependency_map.py; do not edit. -->

### Agent SDK

#### `xr-ai-conversation` — [`agent-sdk/xr-ai-conversation/`](agent-sdk/xr-ai-conversation/)

- Python: `>=3.11,<3.15`
- Build dependencies:
  - `hatchling`
- Runtime dependencies:
  - `nemo-relay>=0.10.0,<0.11`
  - `pydantic>=2.14.4`
  - `xr-ai-models` → [`xr-ai-models`](agent-sdk/xr-ai-models/) (local, editable)
  - `xr-ai-agent-runtime` → [`xr-ai-agent-runtime`](agent-sdk/xr-ai-runtime/) (local, editable)
  - `xr-ai-interaction` → [`xr-ai-interaction`](agent-sdk/xr-ai-interaction/) (local, editable)
  - `xr-ai-routing` → [`xr-ai-routing`](agent-sdk/xr-ai-routing/) (local, editable)
- Optional dependency groups: none
- Commands: none

#### `xr-ai-hub-client` — [`agent-sdk/xr-ai-hub/`](agent-sdk/xr-ai-hub/)

- Python: `>=3.11,<3.15`
- Build dependencies:
  - `hatchling`
- Runtime dependencies:
  - `pyzmq>=27.0`
  - `msgpack>=1.0`
- Optional dependency groups: none
- Commands: none

#### `xr-ai-interaction` — [`agent-sdk/xr-ai-interaction/`](agent-sdk/xr-ai-interaction/)

- Python: `>=3.11,<3.15`
- Build dependencies:
  - `hatchling`
- Runtime dependencies:
  - `pydantic>=2.14.4`
- Optional dependency groups: none
- Commands: none

#### `xr-ai-models` — [`agent-sdk/xr-ai-models/`](agent-sdk/xr-ai-models/)

- Python: `>=3.11,<3.15`
- Build dependencies:
  - `hatchling`
- Runtime dependencies:
  - `xr-ai-logging` → [`xr-ai-logging`](utils/xr-ai-logging/) (local, editable)
  - `httpx>=0.27`
  - `pyyaml>=6.0`
- Optional dependency groups:
  - `riva`:
    - `nvidia-riva-client>=2.17`
    - `urllib3>=2.8.0`
  - `speaker`:
    - `websockets>=15.0`
- Commands: none

#### `xr-ai-routing` — [`agent-sdk/xr-ai-routing/`](agent-sdk/xr-ai-routing/)

- Python: `>=3.11,<3.15`
- Build dependencies:
  - `hatchling`
- Runtime dependencies:
  - `nemo-relay>=0.10.0,<0.11`
  - `xr-ai-models` → [`xr-ai-models`](agent-sdk/xr-ai-models/) (local, editable)
- Optional dependency groups:
  - `runtime`:
    - `xr-ai-agent-runtime` → [`xr-ai-agent-runtime`](agent-sdk/xr-ai-runtime/) (local, editable)
    - `xr-ai-interaction` → [`xr-ai-interaction`](agent-sdk/xr-ai-interaction/) (local, editable)
- Commands: none

#### `xr-ai-agent-runtime` — [`agent-sdk/xr-ai-runtime/`](agent-sdk/xr-ai-runtime/)

- Python: `>=3.11,<3.15`
- Build dependencies:
  - `hatchling`
- Runtime dependencies:
  - `nemo-relay>=0.10.0,<0.11`
  - `pydantic>=2.14.4`
  - `xr-ai-tools` → [`xr-ai-tools`](agent-sdk/xr-ai-tools/) (local, editable)
- Optional dependency groups: none
- Commands: none

#### `xr-ai-tools` — [`agent-sdk/xr-ai-tools/`](agent-sdk/xr-ai-tools/)

- Python: `>=3.11,<3.15`
- Build dependencies:
  - `hatchling`
- Runtime dependencies:
  - `nemo-relay>=0.10.0,<0.11`
  - `pydantic>=2.14.4`
- Optional dependency groups:
  - `capture`:
    - `xr-ai-hub-client` → [`xr-ai-hub-client`](agent-sdk/xr-ai-hub/) (local, editable)
  - `frames`:
    - `numpy>=1.24`
    - `Pillow>=13.0.0`
    - `xr-ai-hub-client` → [`xr-ai-hub-client`](agent-sdk/xr-ai-hub/) (local, editable)
  - `image-editing`:
    - `Pillow>=13.0.0`
  - `marker-tracking`:
    - `numpy>=1.24`
    - `opencv-contrib-python-headless>=4.8,<5`
    - `zxing-cpp>=2.3,<4`
    - `Pillow>=13.0.0`
    - `xr-ai-hub-client` → [`xr-ai-hub-client`](agent-sdk/xr-ai-hub/) (local, editable)
  - `relay`:
    - `xr-ai-models` → [`xr-ai-models`](agent-sdk/xr-ai-models/) (local, editable)
  - `services`:
    - `msgpack>=1.0`
    - `pyzmq>=27.0`
  - `vision`:
    - `xr-ai-models` → [`xr-ai-models`](agent-sdk/xr-ai-models/) (local, editable)
- Commands: none

#### `xr-ai-voice` — [`agent-sdk/xr-ai-voice/`](agent-sdk/xr-ai-voice/)

- Python: `>=3.11,<3.15`
- Build dependencies:
  - `hatchling`
- Runtime dependencies:
  - `multidict>=6.9.1`
  - `nemo-relay>=0.10.0,<0.11`
  - `pydantic>=2.14.4`
  - `xr-ai-agent-runtime` → [`xr-ai-agent-runtime`](agent-sdk/xr-ai-runtime/) (local, editable)
  - `xr-ai-hub-client` → [`xr-ai-hub-client`](agent-sdk/xr-ai-hub/) (local, editable)
  - `xr-ai-interaction` → [`xr-ai-interaction`](agent-sdk/xr-ai-interaction/) (local, editable)
  - `xr-ai-logging` → [`xr-ai-logging`](utils/xr-ai-logging/) (local, editable)
  - `xr-ai-models[speaker]` → [`xr-ai-models`](agent-sdk/xr-ai-models/) (local, editable)
  - `xr-ai-vad` → [`xr-ai-vad`](utils/xr-ai-vad/) (local, editable)
  - `xr-ai-voicegate` → [`xr-ai-voicegate`](utils/xr-ai-voicegate/) (local, editable)
  - `pipecat-ai>=1.14.0,<2`
  - `Pillow>=13.0.0`
  - `nltk!=3.10.1`
  - `numpy>=1.24`
  - `scipy>=1.11`
- Optional dependency groups: none
- Commands: none

#### `xr-ai-web-events` — [`agent-sdk/xr-ai-web-events/`](agent-sdk/xr-ai-web-events/)

- Python: `>=3.11,<3.15`
- Build dependencies:
  - `hatchling`
- Runtime dependencies:
  - `pydantic>=2.14.4`
  - `xr-ai-agent-runtime` → [`xr-ai-agent-runtime`](agent-sdk/xr-ai-runtime/) (local, editable)
- Optional dependency groups: none
- Commands: none

### Utilities

#### `xr-ai-dev-tls` — [`utils/xr-ai-dev-tls/`](utils/xr-ai-dev-tls/)

- Python: `>=3.11,<3.15`
- Build dependencies:
  - `hatchling`
- Runtime dependencies:
  - `cryptography>=42.0`
  - `loguru>=0.7`
- Optional dependency groups: none
- Commands: none

#### `xr-ai-gpu` — [`utils/xr-ai-gpu/`](utils/xr-ai-gpu/)

- Python: `>=3.11,<3.15`
- Build dependencies:
  - `hatchling`
- Runtime dependencies: none
- Optional dependency groups: none
- Commands: none

#### `xr-ai-launcher` — [`utils/xr-ai-launcher/`](utils/xr-ai-launcher/)

- Python: `>=3.11,<3.15`
- Build dependencies:
  - `hatchling`
- Runtime dependencies:
  - `xr-ai-gpu` → [`xr-ai-gpu`](utils/xr-ai-gpu/) (local, editable)
- Optional dependency groups: none
- Commands: none

#### `xr-ai-logging` — [`utils/xr-ai-logging/`](utils/xr-ai-logging/)

- Python: `>=3.11,<3.15`
- Build dependencies:
  - `hatchling`
- Runtime dependencies:
  - `loguru>=0.7`
- Optional dependency groups: none
- Commands: none

#### `xr-ai-service-config` — [`utils/xr-ai-service-config/`](utils/xr-ai-service-config/)

- Python: `>=3.11,<3.15`
- Build dependencies:
  - `hatchling`
- Runtime dependencies:
  - `pyyaml>=6.0`
- Optional dependency groups: none
- Commands: none

#### `xr-ai-vad` — [`utils/xr-ai-vad/`](utils/xr-ai-vad/)

- Python: `>=3.11,<3.15`
- Build dependencies:
  - `hatchling`
- Runtime dependencies:
  - `numpy>=1.24`
  - `silero-vad>=5.1`
  - `onnxruntime>=1.31.0`
  - `torch>=2.0`
- Optional dependency groups: none
- Commands: none

#### `xr-ai-vllm` — [`utils/xr-ai-vllm/`](utils/xr-ai-vllm/)

- Python: `>=3.11,<3.15`
- Build dependencies:
  - `hatchling`
- Runtime dependencies: none
- Optional dependency groups: none
- Commands: none

#### `xr-ai-voicegate` — [`utils/xr-ai-voicegate/`](utils/xr-ai-voicegate/)

- Python: `>=3.11,<3.15`
- Build dependencies:
  - `hatchling`
- Runtime dependencies:
  - `numpy>=1.24`
  - `pyyaml>=6.0`
- Optional dependency groups: none
- Commands: none

### Services

#### `clef-server` — [`services/clef-server/`](services/clef-server/)

- Python: `>=3.11,<3.15`
- Build dependencies:
  - `hatchling`
- Runtime dependencies:
  - `opentelemetry-api>=1.45.2`
  - `pydantic>=2.14.4`
  - `accelerate>=1.2.0`
  - `einops>=0.8.1`
  - `fastapi>=0.115.0`
  - `huggingface-hub>=0.32.0`
  - `pillow>=10.0.0`
  - `xr-ai-service-config` → [`xr-ai-service-config`](utils/xr-ai-service-config/) (local, editable)
  - `safetensors>=0.4.5`
  - `torch>=2.11.0`
  - `torchvision>=0.28.0`
  - `transformers>=5.17.0`
  - `uvicorn[standard]>=0.34.0`
  - `xr-ai-logging` → [`xr-ai-logging`](utils/xr-ai-logging/) (local, editable)
- Optional dependency groups: none
- Commands:
  - `clef_server` → `clef_server.__main__:run`

#### `cloudxr-runtime` — [`services/cloudxr-runtime/`](services/cloudxr-runtime/)

- Python: `>=3.11.4,<3.14`
- Build dependencies:
  - `hatchling`
- Runtime dependencies:
  - `pyyaml`
  - `websockets>=14.0`
  - `xr-ai-launcher` → [`xr-ai-launcher`](utils/xr-ai-launcher/) (local, editable)
  - `xr-ai-gpu` → [`xr-ai-gpu`](utils/xr-ai-gpu/) (local, editable)
  - `xr-ai-logging` → [`xr-ai-logging`](utils/xr-ai-logging/) (local, editable)
- Optional dependency groups: none
- Commands:
  - `cloudxr_runtime` → `cloudxr_runtime.__main__:run`

#### `device-io-hub` — [`services/device-io-hub/`](services/device-io-hub/)

- Python: `>=3.11,<3.15`
- Build dependencies:
  - `hatchling`
- Runtime dependencies:
  - `opentelemetry-api>=1.45.2`
  - `pydantic>=2.14.4`
  - `multidict>=6.9.1`
  - `urllib3>=2.8.0`
  - `xr-ai-hub-client` → [`xr-ai-hub-client`](agent-sdk/xr-ai-hub/) (local, editable)
  - `xr-ai-logging` → [`xr-ai-logging`](utils/xr-ai-logging/) (local, editable)
  - `pyzmq>=27.0`
  - `livekit>=1.1.16`
  - `httpx>=0.27`
  - `numpy>=1.24`
  - `pyyaml>=6.0`
  - `xr-ai-dev-tls` → [`xr-ai-dev-tls`](utils/xr-ai-dev-tls/) (local, editable)
  - `PyNvVideoCodec>=2.2`
- Optional dependency groups: none
- Commands:
  - `device_io_capture` → `device_io_hub.capture.__main__:run`
  - `device_io_capture_render` → `device_io_hub.capture._render_cli:run`
  - `device_io_hub` → `device_io_hub.__main__:run`

#### `embedding-server` — [`services/embedding-server/`](services/embedding-server/)

- Python: `>=3.11,<3.15`
- Build dependencies:
  - `hatchling`
- Runtime dependencies:
  - `dnspython>=2.9.2`
  - `opentelemetry-api>=1.45.2`
  - `opentelemetry-sdk>=1.45.2`
  - `pydantic>=2.14.4`
  - `multidict>=6.9.1`
  - `urllib3>=2.8.0`
  - `pyjwt>=2.15.1`
  - `transformers>=5.17.0`
  - `vllm==0.33.0`
  - `protobuf>=7.36.2; platform_machine != 's390x'`
  - `protobuf==7.36.1; platform_machine == 's390x'`
  - `mcp>=2.2.0`
  - `pillow>=13.0.0`
  - `xr-ai-service-config` → [`xr-ai-service-config`](utils/xr-ai-service-config/) (local, editable)
  - `huggingface-hub>=0.32.0`
  - `hf-xet>=1.1.2,<2.0.0`
  - `xr-ai-logging` → [`xr-ai-logging`](utils/xr-ai-logging/) (local, editable)
  - `xr-ai-vllm` → [`xr-ai-vllm`](utils/xr-ai-vllm/) (local, editable)
- Optional dependency groups: none
- Commands:
  - `embedding_server` → `embedding_server.__main__:run`

#### `xr-ai-livekit-server` — [`services/livekit-server/`](services/livekit-server/)

- Python: `>=3.11,<3.15`
- Build dependencies:
  - `hatchling`
- Runtime dependencies:
  - `fastapi>=0.111`
  - `httpx>=0.27`
  - `loguru`
  - `pyyaml>=6.0`
  - `uvicorn[standard]>=0.29`
  - `xr-ai-dev-tls` → [`xr-ai-dev-tls`](utils/xr-ai-dev-tls/) (local, editable)
  - `livekit-api>=1.0`
  - `pyjwt>=2.15.1`
  - `urllib3>=2.8.0`
  - `websockets>=15`
  - `xr-ai-logging` → [`xr-ai-logging`](utils/xr-ai-logging/) (local, editable)
  - `xr-ai-service-config` → [`xr-ai-service-config`](utils/xr-ai-service-config/) (local, editable)
- Optional dependency groups: none
- Commands:
  - `livekit_server` → `livekit_server.__main__:run`

#### `magpie-tts-server` — [`services/magpie-tts/`](services/magpie-tts/)

- Python: `>=3.11,<3.14`
- Build dependencies:
  - `hatchling`
- Runtime dependencies:
  - `opentelemetry-api>=1.45.2`
  - `opentelemetry-sdk>=1.45.2`
  - `pydantic>=2.14.4`
  - `multidict>=6.9.1`
  - `werkzeug>=3.1.9`
  - `pytorch-lightning>=2.6.6`
  - `urllib3>=2.8.0`
  - `transformers>=5.17.0`
  - `nemo_toolkit[tts]>=2.5`
  - `lightning>2.2.1,<=2.4.0` (source: `https://github.com/Lightning-AI/pytorch-lightning, tag=2.4.0`)
  - `soundfile>=0.12`
  - `numpy>=1.24`
  - `fastapi>=0.111`
  - `uvicorn[standard]>=0.29`
  - `huggingface-hub>=0.32.0`
  - `hf-xet>=1.1.2,<2.0.0`
  - `xr-ai-service-config` → [`xr-ai-service-config`](utils/xr-ai-service-config/) (local, editable)
  - `xr-ai-logging` → [`xr-ai-logging`](utils/xr-ai-logging/) (local, editable)
- Optional dependency groups: none
- Commands:
  - `magpie_tts_server` → `magpie_tts_server.__main__:run`

#### `nemotron-omni-llm-server` — [`services/nemotron-omni-llm/`](services/nemotron-omni-llm/)

- Python: `>=3.11,<3.15`
- Build dependencies:
  - `hatchling`
- Runtime dependencies:
  - `dnspython>=2.9.2`
  - `opentelemetry-api>=1.45.2`
  - `opentelemetry-sdk>=1.45.2`
  - `pydantic>=2.14.4`
  - `multidict>=6.9.1`
  - `urllib3>=2.8.0`
  - `pyjwt>=2.15.1`
  - `transformers>=5.17.0`
  - `vllm==0.33.0`
  - `protobuf>=7.36.2; platform_machine != 's390x'`
  - `protobuf==7.36.1; platform_machine == 's390x'`
  - `mcp>=2.2.0`
  - `pillow>=13.0.0`
  - `xr-ai-service-config` → [`xr-ai-service-config`](utils/xr-ai-service-config/) (local, editable)
  - `huggingface-hub>=0.32.0`
  - `hf-xet>=1.1.2,<2.0.0`
  - `xr-ai-logging` → [`xr-ai-logging`](utils/xr-ai-logging/) (local, editable)
  - `xr-ai-vllm` → [`xr-ai-vllm`](utils/xr-ai-vllm/) (local, editable)
- Optional dependency groups: none
- Commands:
  - `nemotron_omni_llm_server` → `nemotron_omni_llm_server.__main__:run`

#### `nemotron3-nano-llm-server` — [`services/nemotron3-nano-llm/`](services/nemotron3-nano-llm/)

- Python: `>=3.11,<3.15`
- Build dependencies:
  - `hatchling`
- Runtime dependencies:
  - `dnspython>=2.9.2`
  - `opentelemetry-api>=1.45.2`
  - `opentelemetry-sdk>=1.45.2`
  - `pydantic>=2.14.4`
  - `multidict>=6.9.1`
  - `urllib3>=2.8.0`
  - `pyjwt>=2.15.1`
  - `transformers>=5.17.0`
  - `vllm==0.33.0`
  - `protobuf>=7.36.2; platform_machine != 's390x'`
  - `protobuf==7.36.1; platform_machine == 's390x'`
  - `mcp>=2.2.0`
  - `pillow>=13.0.0`
  - `xr-ai-service-config` → [`xr-ai-service-config`](utils/xr-ai-service-config/) (local, editable)
  - `huggingface-hub>=0.32.0`
  - `hf-xet>=1.1.2,<2.0.0`
  - `xr-ai-logging` → [`xr-ai-logging`](utils/xr-ai-logging/) (local, editable)
  - `xr-ai-vllm` → [`xr-ai-vllm`](utils/xr-ai-vllm/) (local, editable)
- Optional dependency groups: none
- Commands:
  - `nemotron3_nano_llm_server` → `nemotron3_nano_llm_server.__main__:run`

#### `xr-openxr-service` — [`services/openxr-service/`](services/openxr-service/)

- Python: `>=3.11,<3.14`
- Build dependencies:
  - `hatchling`
- Runtime dependencies:
  - `pydantic>=2.14.4`
  - `xr-ai-launcher` → [`xr-ai-launcher`](utils/xr-ai-launcher/) (local, editable)
  - `xr-ai-logging` → [`xr-ai-logging`](utils/xr-ai-logging/) (local, editable)
  - `xr-ai-tools[services]` → [`xr-ai-tools`](agent-sdk/xr-ai-tools/) (local, editable)
  - `pyyaml>=6.0`
  - `isaacteleop>=1.3.131`
- Optional dependency groups: none
- Commands:
  - `openxr_service` → `openxr_service.__main__:run`

#### `pocket-tts-server` — [`services/pocket-tts/`](services/pocket-tts/)

- Python: `>=3.11,<3.15`
- Build dependencies:
  - `hatchling`
- Runtime dependencies:
  - `opentelemetry-api>=1.45.2`
  - `pydantic>=2.14.4`
  - `urllib3>=2.8.0`
  - `anyio>=4.0`
  - `pocket-tts==4.0.1`
  - `tokenizers>=0.21,<1.0`
  - `torch>=2.5.0`
  - `huggingface-hub>=0.32.0`
  - `hf-xet>=1.1.2,<2.0.0`
  - `fastapi>=0.111`
  - `uvicorn[standard]>=0.29`
  - `pyyaml>=6.0`
  - `xr-ai-service-config` → [`xr-ai-service-config`](utils/xr-ai-service-config/) (local, editable)
  - `xr-ai-logging` → [`xr-ai-logging`](utils/xr-ai-logging/) (local, editable)
- Optional dependency groups: none
- Commands:
  - `pocket_tts_server` → `pocket_tts_server.__main__:run`

#### `xr-rag-service` — [`services/rag-service/`](services/rag-service/)

- Python: `>=3.11,<3.15`
- Build dependencies:
  - `hatchling`
- Runtime dependencies:
  - `pydantic>=2.14.4`
  - `numpy>=1.24`
  - `pyyaml>=6.0`
  - `xr-ai-logging` → [`xr-ai-logging`](utils/xr-ai-logging/) (local, editable)
  - `xr-ai-models` → [`xr-ai-models`](agent-sdk/xr-ai-models/) (local, editable)
  - `xr-ai-tools[services]` → [`xr-ai-tools`](agent-sdk/xr-ai-tools/) (local, editable)
- Optional dependency groups: none
- Commands:
  - `rag_service` → `rag_service.__main__:run`

#### `xr-ai-speaker-stt` — [`services/speaker-stt/`](services/speaker-stt/)

- Python: `>=3.12,<3.14`
- Build dependencies:
  - `hatchling`
- Runtime dependencies:
  - `opentelemetry-api>=1.45.2`
  - `opentelemetry-sdk>=1.45.2`
  - `pydantic>=2.14.4`
  - `multidict>=6.9.1`
  - `werkzeug>=3.1.9`
  - `pytorch-lightning>=2.6.6`
  - `fastapi>=0.115.0`
  - `uvicorn[standard]>=0.34.0`
  - `anyio>=4.8.0`
  - `numpy>=1.24`
  - `xr-ai-service-config` → [`xr-ai-service-config`](utils/xr-ai-service-config/) (local, editable)
  - `xr-ai-voicegate` → [`xr-ai-voicegate`](utils/xr-ai-voicegate/) (local, editable)
  - `xr-ai-logging` → [`xr-ai-logging`](utils/xr-ai-logging/) (local, editable)
  - `torch` (index: `pytorch-cu132`)
  - `nemo-toolkit[asr,cu13]` (source: `https://github.com/NVIDIA-NeMo/Speech, rev=1688cc3d6a9ade854f544987810c53f605dc86fc`)
  - `lightning>2.2.1,<=2.4.0` (source: `https://github.com/Lightning-AI/pytorch-lightning, tag=2.4.0`)
  - `lhotse==2.0.0a6` (source: `https://files.pythonhosted.org/packages/18/ae/8ba7ee0b1db7fadf8de8f58121723a6b1ae3d88bdb0a1ffeee165b62d4ba/lhotse-2.0.0a6-py3-none-any.whl`)
- Optional dependency groups: none
- Commands:
  - `speaker_stt` → `speaker_stt.__main__:_run`

#### `stt-server` — [`services/stt-server/`](services/stt-server/)

- Python: `>=3.11,<3.15`
- Build dependencies:
  - `hatchling`
- Runtime dependencies:
  - `opentelemetry-api>=1.45.2`
  - `opentelemetry-sdk>=1.45.2`
  - `pydantic>=2.14.4`
  - `multidict>=6.9.1`
  - `werkzeug>=3.1.9`
  - `pytorch-lightning>=2.6.6`
  - `urllib3>=2.8.0`
  - `transformers>=5.17.0`
  - `nemo_toolkit[asr]>=2.5`
  - `lightning>2.2.1,<=2.4.0` (source: `https://github.com/Lightning-AI/pytorch-lightning, tag=2.4.0`)
  - `fastapi>=0.111`
  - `uvicorn[standard]>=0.29`
  - `python-multipart>=0.0.9`
  - `huggingface-hub>=0.32.0`
  - `hf-xet>=1.1.2,<2.0.0`
  - `xr-ai-service-config` → [`xr-ai-service-config`](utils/xr-ai-service-config/) (local, editable)
  - `xr-ai-logging` → [`xr-ai-logging`](utils/xr-ai-logging/) (local, editable)
- Optional dependency groups: none
- Commands:
  - `stt_server` → `stt_server.__main__:run`

#### `xr-video-memory-service` — [`services/video-memory-service/`](services/video-memory-service/)

- Python: `>=3.11,<3.15`
- Build dependencies:
  - `hatchling`
- Runtime dependencies:
  - `pydantic>=2.14.4`
  - `xr-ai-logging` → [`xr-ai-logging`](utils/xr-ai-logging/) (local, editable)
  - `xr-ai-tools[services]` → [`xr-ai-tools`](agent-sdk/xr-ai-tools/) (local, editable)
  - `numpy>=1.24`
  - `Pillow>=13.0.0`
  - `PyNvVideoCodec>=2.2`
  - `pyyaml>=6.0`
- Optional dependency groups: none
- Commands:
  - `video_memory_service` → `video_memory_service.__main__:run`

#### `vlm-server` — [`services/vlm-server/`](services/vlm-server/)

- Python: `>=3.11,<3.15`
- Build dependencies:
  - `hatchling`
- Runtime dependencies:
  - `dnspython>=2.9.2`
  - `opentelemetry-api>=1.45.2`
  - `opentelemetry-sdk>=1.45.2`
  - `pydantic>=2.14.4`
  - `multidict>=6.9.1`
  - `urllib3>=2.8.0`
  - `pyjwt>=2.15.1`
  - `transformers>=5.17.0`
  - `vllm==0.33.0`
  - `protobuf>=7.36.2; platform_machine != 's390x'`
  - `protobuf==7.36.1; platform_machine == 's390x'`
  - `mcp>=2.2.0`
  - `pillow>=13.0.0`
  - `xr-ai-service-config` → [`xr-ai-service-config`](utils/xr-ai-service-config/) (local, editable)
  - `huggingface-hub>=0.32.0`
  - `hf-xet>=1.1.2,<2.0.0`
  - `xr-ai-logging` → [`xr-ai-logging`](utils/xr-ai-logging/) (local, editable)
  - `xr-ai-vllm` → [`xr-ai-vllm`](utils/xr-ai-vllm/) (local, editable)
- Optional dependency groups: none
- Commands:
  - `vlm_server` → `vlm_server.__main__:run`

#### `xr-ai-web-frontend` — [`services/web-frontend/`](services/web-frontend/)

- Python: `>=3.11,<3.15`
- Build dependencies:
  - `hatchling`
- Runtime dependencies:
  - `fastapi>=0.111`
  - `pyyaml>=6.0`
  - `uvicorn[standard]>=0.29`
  - `xr-ai-dev-tls` → [`xr-ai-dev-tls`](utils/xr-ai-dev-tls/) (local, editable)
  - `xr-ai-logging` → [`xr-ai-logging`](utils/xr-ai-logging/) (local, editable)
  - `xr-ai-service-config` → [`xr-ai-service-config`](utils/xr-ai-service-config/) (local, editable)
- Optional dependency groups: none
- Commands:
  - `web_frontend` → `web_frontend.__main__:run`

#### `xr-ai-services` — [`services/xr-ai-services/`](services/xr-ai-services/)

- Python: `>=3.11,<3.15`
- Build dependencies:
  - `hatchling`
- Runtime dependencies: none
- Optional dependency groups: none
- Commands: none

### Agent samples

#### `conversation-example` — [`agent-samples/conversation-example/`](agent-samples/conversation-example/)

- Python: `>=3.11,<3.15`
- Build dependencies: none
- Runtime dependencies:
  - `loguru>=0.7`
  - `nemo-relay>=0.10.0,<0.11`
  - `pyyaml>=6.0`
  - `xr-ai-agent-runtime` → [`xr-ai-agent-runtime`](agent-sdk/xr-ai-runtime/) (local, editable)
  - `xr-ai-conversation` → [`xr-ai-conversation`](agent-sdk/xr-ai-conversation/) (local, editable)
  - `xr-ai-hub-client` → [`xr-ai-hub-client`](agent-sdk/xr-ai-hub/) (local, editable)
  - `xr-ai-interaction` → [`xr-ai-interaction`](agent-sdk/xr-ai-interaction/) (local, editable)
  - `xr-ai-launcher` → [`xr-ai-launcher`](utils/xr-ai-launcher/) (local, editable)
  - `xr-ai-logging` → [`xr-ai-logging`](utils/xr-ai-logging/) (local, editable)
  - `xr-ai-models[riva]` → [`xr-ai-models`](agent-sdk/xr-ai-models/) (local, editable)
  - `xr-ai-routing[runtime]` → [`xr-ai-routing`](agent-sdk/xr-ai-routing/) (local, editable)
  - `xr-ai-sample-helpers` → [`xr-ai-sample-helpers`](agent-samples/sample-helpers/) (local, editable)
  - `xr-ai-services` → [`xr-ai-services`](services/xr-ai-services/) (local, editable)
  - `xr-ai-tools[frames,vision]` → [`xr-ai-tools`](agent-sdk/xr-ai-tools/) (local, editable)
  - `xr-ai-voice` → [`xr-ai-voice`](agent-sdk/xr-ai-voice/) (local, editable)
  - `xr-ai-voicegate` → [`xr-ai-voicegate`](utils/xr-ai-voicegate/) (local, editable)
- Optional dependency groups: none
- Commands: none

#### `conversation-example-model-servers` — [`agent-samples/conversation-example/model-servers/`](agent-samples/conversation-example/model-servers/)

- Python: `>=3.11,<3.15`
- Build dependencies: none
- Runtime dependencies:
  - `xr-ai-launcher` → [`xr-ai-launcher`](utils/xr-ai-launcher/) (local, editable)
  - `xr-ai-logging` → [`xr-ai-logging`](utils/xr-ai-logging/) (local, editable)
  - `xr-ai-sample-helpers[profiles]` → [`xr-ai-sample-helpers`](agent-samples/sample-helpers/) (local, editable)
  - `xr-ai-services` → [`xr-ai-services`](services/xr-ai-services/) (local, editable)
- Optional dependency groups: none
- Commands: none

#### `lab-instrument-monitoring` — [`agent-samples/lab-instrument-monitoring/`](agent-samples/lab-instrument-monitoring/)

- Python: `>=3.11,<3.15`
- Build dependencies: none
- Runtime dependencies:
  - `loguru>=0.7`
  - `nemo-relay>=0.10.0,<0.11`
  - `Pillow>=13.0.0`
  - `pydantic>=2.14.4`
  - `pyyaml>=6.0`
  - `xr-ai-agent-runtime` → [`xr-ai-agent-runtime`](agent-sdk/xr-ai-runtime/) (local, editable)
  - `xr-ai-hub-client` → [`xr-ai-hub-client`](agent-sdk/xr-ai-hub/) (local, editable)
  - `xr-ai-interaction` → [`xr-ai-interaction`](agent-sdk/xr-ai-interaction/) (local, editable)
  - `xr-ai-launcher` → [`xr-ai-launcher`](utils/xr-ai-launcher/) (local, editable)
  - `xr-ai-logging` → [`xr-ai-logging`](utils/xr-ai-logging/) (local, editable)
  - `xr-ai-models[riva]` → [`xr-ai-models`](agent-sdk/xr-ai-models/) (local, editable)
  - `xr-ai-sample-helpers` → [`xr-ai-sample-helpers`](agent-samples/sample-helpers/) (local, editable)
  - `xr-ai-services` → [`xr-ai-services`](services/xr-ai-services/) (local, editable)
  - `xr-ai-tools[frames,marker-tracking,vision]` → [`xr-ai-tools`](agent-sdk/xr-ai-tools/) (local, editable)
  - `xr-ai-voice` → [`xr-ai-voice`](agent-sdk/xr-ai-voice/) (local, editable)
  - `xr-ai-voicegate` → [`xr-ai-voicegate`](utils/xr-ai-voicegate/) (local, editable)
  - `xr-ai-web-events` → [`xr-ai-web-events`](agent-sdk/xr-ai-web-events/) (local, editable)
- Optional dependency groups: none
- Commands: none

#### `lab-instrument-monitoring-model-servers` — [`agent-samples/lab-instrument-monitoring/model-servers/`](agent-samples/lab-instrument-monitoring/model-servers/)

- Python: `>=3.11,<3.15`
- Build dependencies: none
- Runtime dependencies:
  - `xr-ai-launcher` → [`xr-ai-launcher`](utils/xr-ai-launcher/) (local, editable)
  - `xr-ai-logging` → [`xr-ai-logging`](utils/xr-ai-logging/) (local, editable)
  - `xr-ai-sample-helpers[profiles]` → [`xr-ai-sample-helpers`](agent-samples/sample-helpers/) (local, editable)
  - `xr-ai-services` → [`xr-ai-services`](services/xr-ai-services/) (local, editable)
- Optional dependency groups: none
- Commands: none

#### `procedure-capture-guide` — [`agent-samples/procedure-capture-guide/`](agent-samples/procedure-capture-guide/)

- Python: `>=3.11,<3.15`
- Build dependencies: none
- Runtime dependencies:
  - `loguru>=0.7`
  - `nemo-relay>=0.10.0,<0.11`
  - `pydantic>=2.14.4,<3.0`
  - `pyyaml>=6.0`
  - `xr-ai-agent-runtime` → [`xr-ai-agent-runtime`](agent-sdk/xr-ai-runtime/) (local, editable)
  - `xr-ai-hub-client` → [`xr-ai-hub-client`](agent-sdk/xr-ai-hub/) (local, editable)
  - `xr-ai-interaction` → [`xr-ai-interaction`](agent-sdk/xr-ai-interaction/) (local, editable)
  - `xr-ai-launcher` → [`xr-ai-launcher`](utils/xr-ai-launcher/) (local, editable)
  - `xr-ai-logging` → [`xr-ai-logging`](utils/xr-ai-logging/) (local, editable)
  - `xr-ai-models[riva]` → [`xr-ai-models`](agent-sdk/xr-ai-models/) (local, editable)
  - `xr-ai-sample-helpers` → [`xr-ai-sample-helpers`](agent-samples/sample-helpers/) (local, editable)
  - `xr-ai-services` → [`xr-ai-services`](services/xr-ai-services/) (local, editable)
  - `xr-ai-tools[frames,vision]` → [`xr-ai-tools`](agent-sdk/xr-ai-tools/) (local, editable)
  - `xr-ai-voice` → [`xr-ai-voice`](agent-sdk/xr-ai-voice/) (local, editable)
  - `xr-ai-voicegate` → [`xr-ai-voicegate`](utils/xr-ai-voicegate/) (local, editable)
- Optional dependency groups: none
- Commands: none

#### `procedure-capture-guide-model-servers` — [`agent-samples/procedure-capture-guide/model-servers/`](agent-samples/procedure-capture-guide/model-servers/)

- Python: `>=3.11,<3.15`
- Build dependencies: none
- Runtime dependencies:
  - `xr-ai-launcher` → [`xr-ai-launcher`](utils/xr-ai-launcher/) (local, editable)
  - `xr-ai-logging` → [`xr-ai-logging`](utils/xr-ai-logging/) (local, editable)
  - `xr-ai-sample-helpers[profiles]` → [`xr-ai-sample-helpers`](agent-samples/sample-helpers/) (local, editable)
  - `xr-ai-services` → [`xr-ai-services`](services/xr-ai-services/) (local, editable)
- Optional dependency groups: none
- Commands: none

#### `xr-ai-sample-helpers` — [`agent-samples/sample-helpers/`](agent-samples/sample-helpers/)

- Python: `>=3.11,<3.15`
- Build dependencies:
  - `hatchling`
- Runtime dependencies: none
- Optional dependency groups:
  - `profiles`:
    - `pyyaml>=6.0`
- Commands: none

#### `simple-vlm-example` — [`agent-samples/simple-vlm-example/`](agent-samples/simple-vlm-example/)

- Python: `>=3.11,<3.15`
- Build dependencies: none
- Runtime dependencies:
  - `loguru>=0.7`
  - `nemo-relay>=0.10.0,<0.11`
  - `pyyaml>=6.0`
  - `xr-ai-agent-runtime` → [`xr-ai-agent-runtime`](agent-sdk/xr-ai-runtime/) (local, editable)
  - `xr-ai-hub-client` → [`xr-ai-hub-client`](agent-sdk/xr-ai-hub/) (local, editable)
  - `xr-ai-interaction` → [`xr-ai-interaction`](agent-sdk/xr-ai-interaction/) (local, editable)
  - `xr-ai-launcher` → [`xr-ai-launcher`](utils/xr-ai-launcher/) (local, editable)
  - `xr-ai-logging` → [`xr-ai-logging`](utils/xr-ai-logging/) (local, editable)
  - `xr-ai-models[riva]` → [`xr-ai-models`](agent-sdk/xr-ai-models/) (local, editable)
  - `xr-ai-sample-helpers` → [`xr-ai-sample-helpers`](agent-samples/sample-helpers/) (local, editable)
  - `xr-ai-services` → [`xr-ai-services`](services/xr-ai-services/) (local, editable)
  - `xr-ai-tools[frames,vision]` → [`xr-ai-tools`](agent-sdk/xr-ai-tools/) (local, editable)
  - `xr-ai-voice` → [`xr-ai-voice`](agent-sdk/xr-ai-voice/) (local, editable)
  - `xr-ai-voicegate` → [`xr-ai-voicegate`](utils/xr-ai-voicegate/) (local, editable)
- Optional dependency groups: none
- Commands: none

#### `simple-vlm-example-model-servers` — [`agent-samples/simple-vlm-example/model-servers/`](agent-samples/simple-vlm-example/model-servers/)

- Python: `>=3.11,<3.15`
- Build dependencies: none
- Runtime dependencies:
  - `xr-ai-launcher` → [`xr-ai-launcher`](utils/xr-ai-launcher/) (local, editable)
  - `xr-ai-logging` → [`xr-ai-logging`](utils/xr-ai-logging/) (local, editable)
  - `xr-ai-sample-helpers[profiles]` → [`xr-ai-sample-helpers`](agent-samples/sample-helpers/) (local, editable)
  - `xr-ai-services` → [`xr-ai-services`](services/xr-ai-services/) (local, editable)
- Optional dependency groups: none
- Commands: none

#### `tea-making-sample` — [`agent-samples/tea-making-sample/`](agent-samples/tea-making-sample/)

- Python: `>=3.11,<3.15`
- Build dependencies: none
- Runtime dependencies:
  - `httpx>=0.27`
  - `loguru>=0.7`
  - `nemo-relay>=0.10.0,<0.11`
  - `pydantic>=2.14.4`
  - `pyyaml>=6.0`
  - `xr-ai-agent-runtime` → [`xr-ai-agent-runtime`](agent-sdk/xr-ai-runtime/) (local, editable)
  - `xr-ai-hub-client` → [`xr-ai-hub-client`](agent-sdk/xr-ai-hub/) (local, editable)
  - `xr-ai-interaction` → [`xr-ai-interaction`](agent-sdk/xr-ai-interaction/) (local, editable)
  - `xr-ai-launcher` → [`xr-ai-launcher`](utils/xr-ai-launcher/) (local, editable)
  - `xr-ai-logging` → [`xr-ai-logging`](utils/xr-ai-logging/) (local, editable)
  - `xr-ai-models[riva]` → [`xr-ai-models`](agent-sdk/xr-ai-models/) (local, editable)
  - `xr-ai-sample-helpers` → [`xr-ai-sample-helpers`](agent-samples/sample-helpers/) (local, editable)
  - `xr-ai-services` → [`xr-ai-services`](services/xr-ai-services/) (local, editable)
  - `xr-ai-tools[frames,services,vision]` → [`xr-ai-tools`](agent-sdk/xr-ai-tools/) (local, editable)
  - `xr-ai-voice` → [`xr-ai-voice`](agent-sdk/xr-ai-voice/) (local, editable)
  - `xr-ai-voicegate` → [`xr-ai-voicegate`](utils/xr-ai-voicegate/) (local, editable)
  - `xr-ai-web-events` → [`xr-ai-web-events`](agent-sdk/xr-ai-web-events/) (local, editable)
- Optional dependency groups: none
- Commands: none

#### `tea-making-sample-model-servers` — [`agent-samples/tea-making-sample/model-servers/`](agent-samples/tea-making-sample/model-servers/)

- Python: `>=3.11,<3.15`
- Build dependencies: none
- Runtime dependencies:
  - `xr-ai-launcher` → [`xr-ai-launcher`](utils/xr-ai-launcher/) (local, editable)
  - `xr-ai-logging` → [`xr-ai-logging`](utils/xr-ai-logging/) (local, editable)
  - `xr-ai-sample-helpers[profiles]` → [`xr-ai-sample-helpers`](agent-samples/sample-helpers/) (local, editable)
  - `xr-ai-services` → [`xr-ai-services`](services/xr-ai-services/) (local, editable)
- Optional dependency groups: none
- Commands: none

#### `xr-render-demo` — [`agent-samples/xr-render-demo/`](agent-samples/xr-render-demo/)

- Python: `>=3.11,<3.15`
- Build dependencies: none
- Runtime dependencies:
  - `loguru>=0.7`
  - `pydantic>=2.14.4`
  - `pyyaml>=6.0`
  - `xr-ai-agent-runtime` → [`xr-ai-agent-runtime`](agent-sdk/xr-ai-runtime/) (local, editable)
  - `xr-ai-hub-client` → [`xr-ai-hub-client`](agent-sdk/xr-ai-hub/) (local, editable)
  - `xr-ai-interaction` → [`xr-ai-interaction`](agent-sdk/xr-ai-interaction/) (local, editable)
  - `xr-ai-launcher` → [`xr-ai-launcher`](utils/xr-ai-launcher/) (local, editable)
  - `xr-ai-logging` → [`xr-ai-logging`](utils/xr-ai-logging/) (local, editable)
  - `xr-ai-models[riva]` → [`xr-ai-models`](agent-sdk/xr-ai-models/) (local, editable)
  - `xr-ai-sample-helpers` → [`xr-ai-sample-helpers`](agent-samples/sample-helpers/) (local, editable)
  - `xr-ai-services` → [`xr-ai-services`](services/xr-ai-services/) (local, editable)
  - `xr-ai-tools[frames,services,vision]` → [`xr-ai-tools`](agent-sdk/xr-ai-tools/) (local, editable)
  - `xr-ai-voice` → [`xr-ai-voice`](agent-sdk/xr-ai-voice/) (local, editable)
  - `xr-ai-voicegate` → [`xr-ai-voicegate`](utils/xr-ai-voicegate/) (local, editable)
  - `xr-render-scene` → [`xr-render-scene`](agent-samples/xr-render-demo/scene/) (local, editable)
- Optional dependency groups: none
- Commands: none

#### `xr-render-demo-eval` — [`agent-samples/xr-render-demo/eval/`](agent-samples/xr-render-demo/eval/)

- Python: `>=3.11,<3.15`
- Build dependencies:
  - `hatchling`
- Runtime dependencies:
  - `xr-ai-hub-client` → [`xr-ai-hub-client`](agent-sdk/xr-ai-hub/) (local, editable)
  - `loguru>=0.7`
  - `pydantic>=2.14.4`
  - `xr-render-scene` → [`xr-render-scene`](agent-samples/xr-render-demo/scene/) (local, editable)
  - `xr-ai-models` → [`xr-ai-models`](agent-sdk/xr-ai-models/) (local, editable)
  - `xr-ai-tools[frames,vision,services]` → [`xr-ai-tools`](agent-sdk/xr-ai-tools/) (local, editable)
  - `pyyaml>=6.0`
- Optional dependency groups: none
- Commands:
  - `xr_render_demo_eval` → `xr_render_demo_eval.harness:run`
  - `xr_render_demo_eval_subagents` → `xr_render_demo_eval.subagents:run`
  - `xr_render_demo_eval_supervisor` → `xr_render_demo_eval.supervisor:run`
  - `xr_render_demo_live_explore` → `xr_render_demo_eval.live_explore:run`
  - `xr_render_demo_live_garble` → `xr_render_demo_eval.live_garble:run`
  - `xr_render_demo_live_manip` → `xr_render_demo_eval.live_manip:run`
  - `xr_render_demo_live_perception` → `xr_render_demo_eval.live_perception:run`
  - `xr_render_demo_live_pose_matrix` → `xr_render_demo_eval.live_pose_matrix:run`
  - `xr_render_demo_live_smoke` → `xr_render_demo_eval.live_smoke:run`

#### `xr-render-demo-model-servers` — [`agent-samples/xr-render-demo/model-servers/`](agent-samples/xr-render-demo/model-servers/)

- Python: `>=3.11,<3.15`
- Build dependencies: none
- Runtime dependencies:
  - `xr-ai-launcher` → [`xr-ai-launcher`](utils/xr-ai-launcher/) (local, editable)
  - `xr-ai-logging` → [`xr-ai-logging`](utils/xr-ai-logging/) (local, editable)
  - `xr-ai-sample-helpers[profiles]` → [`xr-ai-sample-helpers`](agent-samples/sample-helpers/) (local, editable)
  - `xr-ai-services` → [`xr-ai-services`](services/xr-ai-services/) (local, editable)
- Optional dependency groups: none
- Commands: none

#### `xr-render-scene` — [`agent-samples/xr-render-demo/scene/`](agent-samples/xr-render-demo/scene/)

- Python: `>=3.11,<3.15`
- Build dependencies:
  - `hatchling`
- Runtime dependencies:
  - `xr-ai-launcher` → [`xr-ai-launcher`](utils/xr-ai-launcher/) (local, editable)
  - `xr-ai-logging` → [`xr-ai-logging`](utils/xr-ai-logging/) (local, editable)
  - `xr-ai-tools[services]` → [`xr-ai-tools`](agent-sdk/xr-ai-tools/) (local, editable)
  - `msgpack>=1.0`
  - `pyyaml>=6.0`
  - `pyzmq>=27.0`
- Optional dependency groups: none
- Commands:
  - `xr_render_scene` → `xr_render_scene.__main__:run`

### Tests

#### `xr-ai-tests` — [`tests/`](tests/)

- Python: `>=3.11,<3.15`
- Build dependencies:
  - `hatchling`
- Runtime dependencies:
  - `xr-ai-agent-runtime` → [`xr-ai-agent-runtime`](agent-sdk/xr-ai-runtime/) (local, editable)
  - `xr-ai-interaction` → [`xr-ai-interaction`](agent-sdk/xr-ai-interaction/) (local, editable)
  - `xr-ai-conversation` → [`xr-ai-conversation`](agent-sdk/xr-ai-conversation/) (local, editable)
  - `xr-ai-routing` → [`xr-ai-routing`](agent-sdk/xr-ai-routing/) (local, editable)
  - `xr-ai-hub-client` → [`xr-ai-hub-client`](agent-sdk/xr-ai-hub/) (local, editable)
  - `xr-ai-models[riva]` → [`xr-ai-models`](agent-sdk/xr-ai-models/) (local, editable)
  - `xr-ai-tools[frames,image-editing,marker-tracking,services,vision]` → [`xr-ai-tools`](agent-sdk/xr-ai-tools/) (local, editable)
  - `xr-ai-voice` → [`xr-ai-voice`](agent-sdk/xr-ai-voice/) (local, editable)
  - `xr-ai-web-events` → [`xr-ai-web-events`](agent-sdk/xr-ai-web-events/) (local, editable)
  - `device-io-hub` → [`device-io-hub`](services/device-io-hub/) (local, editable)
  - `xr-ai-dev-tls` → [`xr-ai-dev-tls`](utils/xr-ai-dev-tls/) (local, editable)
  - `xr-ai-livekit-server` → [`xr-ai-livekit-server`](services/livekit-server/) (local, editable)
  - `xr-ai-web-frontend` → [`xr-ai-web-frontend`](services/web-frontend/) (local, editable)
  - `xr-ai-launcher` → [`xr-ai-launcher`](utils/xr-ai-launcher/) (local, editable)
  - `xr-ai-sample-helpers[profiles]` → [`xr-ai-sample-helpers`](agent-samples/sample-helpers/) (local, editable)
  - `xr-ai-services` → [`xr-ai-services`](services/xr-ai-services/) (local, editable)
  - `xr-ai-gpu` → [`xr-ai-gpu`](utils/xr-ai-gpu/) (local, editable)
  - `xr-ai-logging` → [`xr-ai-logging`](utils/xr-ai-logging/) (local, editable)
  - `xr-ai-vad` → [`xr-ai-vad`](utils/xr-ai-vad/) (local, editable)
  - `xr-ai-voicegate` → [`xr-ai-voicegate`](utils/xr-ai-voicegate/) (local, editable)
  - `xr-ai-vllm` → [`xr-ai-vllm`](utils/xr-ai-vllm/) (local, editable)
  - `xr-ai-service-config` → [`xr-ai-service-config`](utils/xr-ai-service-config/) (local, editable)
  - `xr-render-demo-eval` → [`xr-render-demo-eval`](agent-samples/xr-render-demo/eval/) (local, editable)
  - `xr-render-scene` → [`xr-render-scene`](agent-samples/xr-render-demo/scene/) (local, editable)
  - `xr-video-memory-service` → [`xr-video-memory-service`](services/video-memory-service/) (local, editable)
  - `xr-rag-service` → [`xr-rag-service`](services/rag-service/) (local, editable)
  - `hatchling`
  - `pytest>=8.0`
  - `pytest-asyncio>=0.23`
  - `pytest-timeout>=2.4.0`
  - `jsonschema>=4.23`
  - `coverage>=7.10`
  - `numpy>=1.24`
  - `audioop-lts; python_version >= '3.13'`
  - `huggingface-hub>=0.32.0`
  - `Pillow>=13.0.0`
  - `python-multipart>=0.0.9`
  - `pyyaml>=6.0`
- Optional dependency groups: none
- Commands: none

### Dependency manifest

#### `xr-ai-dependency-manifest` — [`dependency-manifest/`](dependency-manifest/)

- Python: `>=3.11.4,<3.14`
- Build dependencies: none
- Runtime dependencies: none
- Optional dependency groups:
  - `repository`:
    - `conversation-example` → [`conversation-example`](agent-samples/conversation-example/) (local, editable)
    - `conversation-example-model-servers` → [`conversation-example-model-servers`](agent-samples/conversation-example/model-servers/) (local, editable)
    - `conversation-example-worker`
    - `lab-instrument-monitoring` → [`lab-instrument-monitoring`](agent-samples/lab-instrument-monitoring/) (local, editable)
    - `lab-instrument-monitoring-model-servers` → [`lab-instrument-monitoring-model-servers`](agent-samples/lab-instrument-monitoring/model-servers/) (local, editable)
    - `lab-instrument-monitoring-worker`
    - `procedure-capture-guide` → [`procedure-capture-guide`](agent-samples/procedure-capture-guide/) (local, editable)
    - `procedure-capture-guide-model-servers` → [`procedure-capture-guide-model-servers`](agent-samples/procedure-capture-guide/model-servers/) (local, editable)
    - `procedure-capture-guide-worker`
    - `simple-vlm-example` → [`simple-vlm-example`](agent-samples/simple-vlm-example/) (local, editable)
    - `simple-vlm-example-model-servers` → [`simple-vlm-example-model-servers`](agent-samples/simple-vlm-example/model-servers/) (local, editable)
    - `simple-vlm-example-worker`
    - `tea-making-sample` → [`tea-making-sample`](agent-samples/tea-making-sample/) (local, editable)
    - `tea-making-sample-model-servers` → [`tea-making-sample-model-servers`](agent-samples/tea-making-sample/model-servers/) (local, editable)
    - `tea-making-worker`
    - `xr-render-demo` → [`xr-render-demo`](agent-samples/xr-render-demo/) (local, editable)
    - `xr-render-demo-eval` → [`xr-render-demo-eval`](agent-samples/xr-render-demo/eval/) (local, editable)
    - `xr-render-demo-model-servers` → [`xr-render-demo-model-servers`](agent-samples/xr-render-demo/model-servers/) (local, editable)
    - `xr-render-scene` → [`xr-render-scene`](agent-samples/xr-render-demo/scene/) (local, editable)
    - `xr-render-demo-worker`
    - `xr-ai-conversation` → [`xr-ai-conversation`](agent-sdk/xr-ai-conversation/) (local, editable)
    - `xr-ai-hub-client` → [`xr-ai-hub-client`](agent-sdk/xr-ai-hub/) (local, editable)
    - `xr-ai-interaction` → [`xr-ai-interaction`](agent-sdk/xr-ai-interaction/) (local, editable)
    - `xr-ai-models[riva,speaker]` → [`xr-ai-models`](agent-sdk/xr-ai-models/) (local, editable)
    - `xr-ai-routing[runtime]` → [`xr-ai-routing`](agent-sdk/xr-ai-routing/) (local, editable)
    - `xr-ai-agent-runtime` → [`xr-ai-agent-runtime`](agent-sdk/xr-ai-runtime/) (local, editable)
    - `xr-ai-tools[capture,frames,image-editing,marker-tracking,relay,services,vision]` → [`xr-ai-tools`](agent-sdk/xr-ai-tools/) (local, editable)
    - `xr-ai-voice` → [`xr-ai-voice`](agent-sdk/xr-ai-voice/) (local, editable)
    - `xr-ai-web-events` → [`xr-ai-web-events`](agent-sdk/xr-ai-web-events/) (local, editable)
    - `clef-server` → [`clef-server`](services/clef-server/) (local, editable)
    - `cloudxr-runtime` → [`cloudxr-runtime`](services/cloudxr-runtime/) (local, editable)
    - `device-io-hub` → [`device-io-hub`](services/device-io-hub/) (local, editable)
    - `magpie-tts-server` → [`magpie-tts-server`](services/magpie-tts/) (local, editable)
    - `xr-openxr-service` → [`xr-openxr-service`](services/openxr-service/) (local, editable)
    - `pocket-tts-server` → [`pocket-tts-server`](services/pocket-tts/) (local, editable)
    - `xr-rag-service` → [`xr-rag-service`](services/rag-service/) (local, editable)
    - `stt-server` → [`stt-server`](services/stt-server/) (local, editable)
    - `xr-video-memory-service` → [`xr-video-memory-service`](services/video-memory-service/) (local, editable)
    - `xr-ai-tests` → [`xr-ai-tests`](tests/) (local, editable)
    - `xr-ai-gpu` → [`xr-ai-gpu`](utils/xr-ai-gpu/) (local, editable)
    - `xr-ai-launcher` → [`xr-ai-launcher`](utils/xr-ai-launcher/) (local, editable)
    - `xr-ai-logging` → [`xr-ai-logging`](utils/xr-ai-logging/) (local, editable)
    - `xr-ai-model-server-stack`
    - `xr-ai-vad` → [`xr-ai-vad`](utils/xr-ai-vad/) (local, editable)
    - `xr-ai-vllm` → [`xr-ai-vllm`](utils/xr-ai-vllm/) (local, editable)
    - `xr-ai-voicegate` → [`xr-ai-voicegate`](utils/xr-ai-voicegate/) (local, editable)
  - `vllm`:
    - `embedding-server` → [`embedding-server`](services/embedding-server/) (local, editable)
    - `nemotron-omni-llm-server` → [`nemotron-omni-llm-server`](services/nemotron-omni-llm/) (local, editable)
    - `nemotron3-nano-llm-server` → [`nemotron3-nano-llm-server`](services/nemotron3-nano-llm/) (local, editable)
    - `vlm-server` → [`vlm-server`](services/vlm-server/) (local, editable)
- Commands: none

<!-- END GENERATED PYTHON DEPENDENCY MAP -->

## Operational service topology

Ports, model selections, and backend behavior are operational facts rather than
Python dependency metadata, so they remain curated here.

| Server | Package | Command | Default port | Model | Backend |
|---|---|---|---|---|---|
| `services/vlm-server/` | `vlm-server` | `vlm_server` | 8100 | Cosmos3 Nano Reasoner | vLLM (pip or docker) |
| `services/speaker-stt/` | `xr-ai-speaker-stt` | `speaker_stt` | 8102 | Nemotron 3 Diarization + Multitalker Parakeet | NeMo streaming ASR |
| `services/stt-server/` | `stt-server` | `stt_server` | 8103 | parakeet-tdt-0.6b-v3 | NeMo ASR in-process |
| `services/magpie-tts/` | `magpie-tts-server` | `magpie_tts_server` | 8104 | magpie_tts_multilingual_357m | NeMo TTS in-process |
| `services/pocket-tts/` | `pocket-tts-server` | `pocket_tts_server` | 8105 | kyutai/pocket-tts | Pocket TTS in-process |
| `services/nemotron3-nano-llm/` | `nemotron3-nano-llm-server` | `nemotron3_nano_llm_server` | 8107 | NVIDIA-Nemotron-3-Nano-30B-A3B (GPU-selected quantization) | vLLM (pip or docker) |
| `services/nemotron-omni-llm/` | `nemotron-omni-llm-server` | `nemotron_omni_llm_server` | 8108 | Nemotron-3-Nano-Omni-30B-A3B-Reasoning | vLLM (pip or docker), multimodal |
| `services/embedding-server/` | `embedding-server` | `embedding_server` | 8109 | Nemotron-3-Embed-1B-BF16 | vLLM (pip or docker) |
| `services/clef-server/` | `clef-server` | `clef_server` | 8120 | Cloudflare Clef-Flash 9B | Native SystemOne choice decisions |
| `services/video-memory-service/` | `xr-video-memory-service` | `video_memory_service` | 8310 | — | Typed RPC using msgpack over ZMQ |
| `services/ocr-server/` | Container only | Operator-run container | 8000 in container | Nemotron OCR v2 multilingual | Hugging Face in a local CUDA container |
| `agent-samples/xr-render-demo/scene/` | `xr-render-scene` | `xr_render_scene` | 8320 | — | Sample-local typed scene service |
| `services/openxr-service/` | `xr-openxr-service` | `openxr_service` | 8330 | — | Typed RPC using msgpack over ZMQ |
| `services/rag-service/` | `xr-rag-service` | `rag_service` | 8340 | — | Typed RPC using msgpack over ZMQ |

Each model service's packaged YAML defaults `model_cache` to
`~/.cache/xr-ai/models` for both checkouts and installed wheels. Explicit relative
paths resolve beside the supplying YAML. To reuse an existing checkout cache,
set `model_cache` to its absolute path or migrate the weights before launch;
refer to [Model caches](docs/source/components/ai-services.md#shared-model-cache-migration).
The operator-run OCR container instead uses a host mount at `/models`; it has no
host Python package or managed-launch YAML.

## Non-Python client dependencies

The generated inventory covers Python projects only. Client SDK dependencies
remain owned by their platform manifests:

- Android: Gradle version catalogs and build files under
  `client-samples/android/`.
- iOS and visionOS: Swift Package Manager configuration under
  `client-samples/ios-visionos/`.
- Web: the vendored, gitignored `livekit-client` and NVIDIA CloudXR bundles
  produced by `client-samples/web-xr-build/build.sh`.

Resolved snapshots for Android and Web are committed under
`dependency-manifest/` and refreshed only at the dependency cutoff; see
Dependency qualification.

See each client's README for setup, supported versions, and platform-specific
entitlements.

## Change impact map

Keep non-obvious fan-out in the same change:

| Component changed | Also update |
|---|---|
| `agent-sdk/xr-ai-hub/` API or IPC types | [Agent SDK](docs/source/components/agent-sdk.md), [hub reference](docs/source/reference/agent-sdk-hub.md), and affected sample workers |
| `services/device-io-hub/` configuration | Its reference YAML and every sample `device_io_hub.yaml` |
| `utils/xr-ai-launcher/` process API | [Process model](docs/source/components/launcher-and-process-model.md) and sample orchestrators |
| `utils/xr-ai-vllm/` API or `vllm_backend` / `vllm_image` keys | Every vLLM service wrapper and YAML, every per-profile sample copy, and [AI services](docs/source/components/ai-services.md) |
| Model-service command, port, model, or container name | Service and sample configuration, model-server orchestration and cleanup, this operational table, and [AI services](docs/source/components/ai-services.md) |
| CloudXR configuration or native-profile helpers | xr-render configuration and orchestrator, [Adding CloudXR](docs/source/guides/adding-cloudxr.md), and [xr-render reference](docs/source/reference/xr-render-demo.md) |
| Scene-service configuration | Scene YAML, xr-render orchestrator, and [xr-render reference](docs/source/reference/xr-render-demo.md) |
| Any `pyproject.toml` dependency or project metadata | Regenerate this map and commit each affected environment's `uv.lock` |
| `dependency-manifest/qualification.toml` dependency cutoff | Regenerate `dependency-manifest/` with `.github/scripts/generate_dependency_manifest.py`, refresh the Android and web-xr locks, audit and update third-party notices and license texts, and run the notice guard per Dependency qualification |
| New sample or reusable service | Root and local READMEs and the relevant Sphinx guide |
| `xr-ai-models` protocol, profile schema, or preset | Generated API reference, preset registry, sample profiles, and architecture rules |

## Dependency rules (enforced)

- `utils/xr-ai-gpu/` has zero runtime dependencies and uses only the standard library.
- `utils/xr-ai-launcher/` depends only on `xr-ai-gpu`; neither pulls in service dependencies.
- `utils/xr-ai-logging/` depends only on `loguru`.
- `utils/xr-ai-vllm/` depends only on `xr-ai-launcher`. Adding other dependencies would
  defeat docker mode by pulling vLLM-side packages into the wrapper environment.
- Services and samples import process-ownership helpers from `xr-ai-launcher`, not
  from `xr-ai-vllm` internals.
- `agent-sdk/xr-ai-hub/` depends only on `pyzmq` and `msgpack`; it has no
  server-side packages.
- `agent-sdk/xr-ai-models/` depends only on `xr-ai-logging`, `httpx`, and
  `pyyaml`. In-tree backends use typed OpenAI-compatible HTTP rather than vendor
  SDKs, with one scoped exception: the optional `riva` extra adds
  `nvidia-riva-client` for gRPC-only Riva speech NIMs (see AGENTS.md); the
  base install is unchanged. The `speaker` extra adds `websockets` for the
  private ordered speaker-ASR stream used by `xr-ai-voice`.
- `agent-sdk/xr-ai-tools/` keeps capability-specific dependencies optional;
  spatial math remains CPU-only.
- Agent workers use public SDK packages and task-specific libraries. They never
  import `device_io_hub` or `xr_ai_launcher`.
- Internal Python dependencies must have a local `[tool.uv.sources]` path that
  resolves to the project declaring the matching distribution name. The
  generator rejects missing, unused, mismatched, and repository-escaping paths.
- Explain a non-obvious external dependency beside its declaration or in the
  canonical architecture documentation. Change this section only when a stable
  dependency boundary changes.
