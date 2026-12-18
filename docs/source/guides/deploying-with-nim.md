<!--
  SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
  SPDX-License-Identifier: Apache-2.0
-->

# Deploying samples with NIM endpoints

## Overview

Connect application workers to independently deployed NVIDIA NIM endpoints.
Configure and validate the required model roles, then switch the worker
profiles while keeping model deployment separate from application startup.

## Ownership and protocol boundaries

Workers use `xr_ai_models` factories and typed service interfaces for both
local and NIM inference. They do not launch model containers or require local
compatibility proxies. The local server defaults and sample model profiles
remain the development path.

| Responsibility | Owner |
|---|---|
| Sample logic and typed model calls | Application worker |
| Protocol serialization, credentials, response normalization, client cleanup | `xr_ai_models` |
| Model container images, optimized engines, GPU allocation, caching, scaling, upgrades | Deployment operator |
| Reachable endpoint addresses, TLS termination, inference authorization | Deployment operator |

A profile describes the client adapter and the endpoint separately. The adapter
selects the wire protocol; the endpoint describes connectivity. NIM is a serving
implementation, not a new model role. Local and deployment profiles use the same
`make_llm`, `make_vlm`, `make_stt`, `make_tts`, `make_embedding`, and `make_ocr` factories.

Chat and image inference use OpenAI-compatible HTTP. The speech NIMs used here
expose Riva gRPC, so speech entries select the existing `riva_grpc` adapter.
Embedding NIMs use OpenAI-compatible HTTP with a batch-wide `input_type` field.
That difference is handled inside the embedding client with existing request
defaults, rather than another server process. OCR uses the native
`POST /v1/ocr` HTTP protocol through the `nemotron_ocr` adapter, not the
OpenAI chat protocol. Refer to
{doc}`/reference/agent-sdk-models` for the profile contract.

## Deploy the required models

Deploy only the models the application uses. Endpoints can run on one machine,
separate GPU hosts, or a Kubernetes cluster. XR AI does not prescribe a shared
GPU layout or manage NIM container lifecycle. Refer to NVIDIA's
[NIM deployment reference implementations](https://github.com/NVIDIA/nim-deploy),
[Speech NIM deployment guide](https://docs.nvidia.com/nim/speech/latest/deployment/index.html),
and the deployment guide for each selected model and container version.

The example in `deployment/nim/models.yaml` selects Nemotron Omni for LLM
chat and tool calls, Cosmos3 for vision, Parakeet for recognition, Magpie for
synthesis, Nemotron 3 Embed for retrieval, and multilingual Nemotron OCR v2
for text recognition. The OCR entry is available for future integrations; no
supplied sample consumes it. These are endpoint
configuration examples, not a claim of production or hardware qualification.
Match model IDs, supported languages, voices, input limits, and inference options
to the deployed versions.
Changing the serving model can change sample behavior; validate the application's
prompts and evaluations as well as its transport.

Configure tool calling and reasoning parsing on the server as well as in the
consumer profile. The removed Nemotron Omni 2.0.4-variant launch profile used
`--enable-auto-tool-choice`, `--tool-call-parser qwen3_coder`, and
`--reasoning-parser nemotron_v3` through `NIM_PASSTHROUGH_ARGS`. For another
container version, use its documented equivalents. Verify that tool calls are
structured and reasoning is returned in the configured `reasoning` field,
rather than embedded as `<think>` text in `content`; setting `reasoning_field`
on the client does not configure the server's parser.

Container-pull and engine-download credentials belong in the deployment
environment. The agent needs only credentials for inference, when the endpoint
requires them. The example uses `NIM_ENDPOINT_API_KEY`; each role can name a
different environment variable. Set the value in the agent's environment; never
put tokens in profiles. The standalone smoke script reads exported variables
and does not load the launcher's credential store.

## Configure a consumer profile

Run the following commands from the repository root. Copy the example to a
private path and replace the `example.com` addresses before making requests:

```bash
cp deployment/nim/models.yaml /tmp/models.nim.yaml
```

HTTP `base_url` is the service root, excluding `/v1`. Riva gRPC uses `host:port`,
without `http://`, `https://`, or a route. Use `use_ssl: true` for a TLS-enabled
gRPC endpoint. The speech gateway must carry gRPC traffic, not translate it into
OpenAI audio routes. `api_key_env` names a bearer-token variable for either
protocol; hosted NVCF speech additionally needs its model's `function_id`.

Each entry has `deployment.ownership: external`. The deployment remains owned
by its operator when the sample exits or restarts. This file is a consumer
profile; do not pass it to a sample's `model-servers/` launcher. Those launchers
select local services in their source and accept only `--stop` and
`--gpu-profile`, besides help.

The checked-in voice workers include the existing `xr-ai-models[riva]` extra.
Applications copied from an earlier sample must enable that extra in their
worker's dependency before selecting Riva speech. The SDK base installation
continues to defer the vendor dependency until a Riva factory is selected.

When selecting native NIM speech, disable the local enrolled-speaker backend
in each consuming worker's voice-gate YAML:

```yaml
speaker:
  enabled: false
```

Model endpoint selection and speaker-backend selection are separate settings.
Changing the model profile alone does not disable required speaker selection.
The native deployment profile connects to external Riva endpoints;
it does not start, stop, or use the local speaker-ASR service.

### OCR inputs and model variant

Deploy Nemotron OCR v2 with `NIM_ENGINE_MODEL_VARIANT=multilingual` in the
operator's environment. The consumer's `nemotron_ocr` preset selects the wire
protocol, not the server's model variant. GPU placement, engine counts, batch
limits, downloads, and cache mounts remain operator-owned. Refer to NVIDIA's
[OCR NIM configuration](https://docs.nvidia.com/nim/ingestion/image-ocr/latest/environment-variables.html).

Copy the `ocr` entry from `deployment/nim/models.yaml` into an application's
consumer profile only when that application uses OCR. Set `base_url` to the
endpoint root, excluding `/v1/ocr`, and retain `ownership: external`. Use
`make_ocr(config, "ocr")` and `read_text(image)` with PNG or JPEG bytes, a
local path, or an inline data URL. The client returns text spans with confidence
and normalized polygons; it does not launch a container or change the input
resolution. Refer to {ref}`ocr-serving` for the shared local and NIM contract.

### Embedding inputs

For an asymmetric HTTP embedding endpoint, configure the existing adapter
request defaults:

```yaml
adapter:
  preset: nemotron_embedding
  model_name: nvidia/nemotron-3-embed-1b
  default_extras:
    input_type: passage
```

This labels unprefixed inputs as passages. Inputs beginning with `query: ` or
`passage: ` select their own type; the SDK strips that label once, groups mixed
batches by type, sends the native model ID and `input_type`, and restores input
order. For this profile, the RAG service must use its default, case-sensitive
`query: ` and `passage: ` prefixes. Custom RAG prefixes are not interpreted as
type labels. Send non-empty text after a label; a label alone does not supply
embedding content. A mixed batch uses up to two sequential HTTP requests;
the caller's `timeout` applies to each request, not an overall batch deadline.
Local profiles omit `input_type`, preserving their original text payloads.
The shipped SDK profile sends no `dimensions` field. The
`nvidia/nemotron-3-embed-1b` NIM returns its native 2048-dimensional vectors;
its API supports only 2048 dimensions. The tea and standalone RAG configurations
use that native dimension, as described in NVIDIA's
[Nemotron 3 Embed API documentation](https://docs.api.nvidia.com/nim/reference/nvidia-nemotron-3-embed-1b).
Refer to NVIDIA's
[embedding API reference](https://docs.nvidia.com/nim/nemo-retriever/text-embedding/latest/reference.html)
and [NIM deployment instructions](https://docs.nvidia.com/nim/nemo-retriever/text-embedding/latest/getting-started.html).

### Readiness and voice behavior

Set HTTP `health_path` to the deployed readiness route, normally
`/v1/health/ready` for these NIMs. A gateway that exposes inference but no health
route can use `readiness: none`; this skips the health probe, not inference.
Riva `health()` checks gRPC channel connectivity, which does not prove model
inference or authorization. Run the smoke check and application validation.
Worker startup follows the existing {ref}`consumer-model-readiness` policy;
tea making's RAG service separately checks embedding health.

Direct Magpie synthesis produces mono 16-bit PCM at the configured sample rate,
with streaming and cancellation handled by the SDK. Recognition timeout and
cancellation also cancel the native RPC and join its pending client read before
returning. It does not append the old
HTTP wrapper's 300 ms pause. Test sentence transitions, interruption, and the
listening chime in the consuming sample. Voice choice and speaking cadence
remain model-specific, even though the worker interface is the same.

## Validate the endpoints

From the repository root, run the smoke check in the model SDK environment.
The speech extra and Python audio compatibility package are its only additions:

```bash
uv --config-file uv.toml run --project agent-sdk/xr-ai-models --extra riva \
  --with 'audioop-lts; python_version >= "3.13"' python deployment/nim/smoke_test.py \
  --models /tmp/models.nim.yaml
```

The script starts no containers and owns only the clients it creates. It fails
on missing credentials, failed enabled health probes, and failed inference.
It exercises configured roles: synthesized WAV and PCM streaming, a speech round
trip when both speech roles exist, chat and image responses, text streams, LLM
function calls when declared, and query and passage embeddings. An STT-only
profile reports that recognition inference was skipped; a channel-ready result
alone does not qualify speech. Small embedding checks report actual dimensions;
configure RAG dimensions and rebuild its index when changing embedding models.

For an OCR endpoint, the default smoke check sends a blank image and checks
for an empty detection list. This checks the request contract, not recognition
accuracy. To exercise text recognition, add `--ocr-image /path/to/text.png`
to the smoke command with a PNG or JPEG containing readable text. That check
requires nonempty recognized text; compare the actual transcription with the
source image separately. It does not establish multilingual accuracy.

Remove unused role entries before validation. The smoke check is an inference
sanity check, not a load test or an application evaluation. Qualify cold start,
restart, concurrent traffic, GPU memory, model limits, gateway timeouts, and
application latency in the deployment environment.

## Switch an existing sample

Stop the agent and its local model stack before switching to NIM endpoints.
Use the current sample's model command with `--stop` and the same explicit
`--gpu-profile NAME` used at startup. Refer to
{doc}`customizing-model-servers` for the stop/start workflow.

Keep copies of the sample's active local JSON and selected voice-gate YAML.
Replace the NIM inference roles listed in the table below, including the
explicit `stt` entry for ordinary Riva speech. Keep existing decision-service
entries. This worked example adapts the
deprecated Simple VLM sample and is retained for existing users. For new
voice-and-vision applications, start from
{doc}`conversation-example </reference/conversation-example>` and adapt its
consumer profile while retaining its decision-service role as described below.
Run the legacy example from the repository root after validation:

```bash
uv --config-file uv.toml run --project agent-sdk/xr-ai-models python - <<'PYTHON'
import json
import shutil
from pathlib import Path
import yaml
source = yaml.safe_load(Path('/tmp/models.nim.yaml').read_text())['models']
target = Path('agent-samples/simple-vlm-example/yaml/models.json')
gate_path = Path('agent-samples/simple-vlm-example/yaml/voice_gate.yaml')
active = json.loads(target.read_text())
active['models'] = {
    name: entry if entry.get('category') == 'decision' else source[name]
    for name, entry in active['models'].items()
}
active['models']['stt'] = source['stt']
gate = yaml.safe_load(gate_path.read_text())
gate['speaker']['enabled'] = False
backup_dir = Path('/tmp/simple-vlm.local-backup')
# Refuse a repeated switch before modifying files or the original backup.
backup_dir.mkdir()
shutil.copyfile(target, backup_dir / target.name)
shutil.copyfile(gate_path, backup_dir / gate_path.name)
target.write_text(json.dumps(active, indent=2) + '\n')
gate_path.write_text(yaml.safe_dump(gate, sort_keys=False))
PYTHON
uv --config-file uv.toml run --project agent-sdk/xr-ai-models --extra riva \
  --with 'audioop-lts; python_version >= "3.13"' python deployment/nim/smoke_test.py \
  --models agent-samples/simple-vlm-example/yaml/models.json
uv run --project agent-samples/simple-vlm-example simple_vlm_example
```

| Sample | Active profile | Required roles |
|---|---|---|
| Conversation example | `yaml/models.json` | `llm`, `vlm`, `stt`, `tts`, plus the existing `router` decision service |
| Simple VLM (deprecated) | `yaml/models.json` | `stt`, `vlm`, `tts` |
| Lab instrument monitoring | `yaml/models.json` | `llm`, `vlm`, `stt`, `tts` |
| XR render demo | `yaml/models.json` | `llm`, `vlm`, `stt`, `tts` |
| Procedure capture and guide | `yaml/models.json` | `llm`, `vlm`, `stt`, `tts` |
| Tea making | `yaml/models.local.json` | `llm`, `vlm`, `stt`, `tts`, `embedding`, plus the existing `decision` service |

Conversation, Simple VLM, lab monitoring, XR render, and procedure capture resolve
`models.json` beside their worker YAML. Tea making's worker and RAG YAML each select `models_config`;
update both when choosing a different profile path. Paths are relative to the
respective YAML. Keep application-specific extra roles when adapting other
samples.

Keep the Clef `router` entry for Conversation example and the Clef `decision`
entry for Tea making. The NIM reference profile has no decision-service
replacement. Stopping either sample's model stack also stops its local Clef
service. After stopping the stack, restart Clef separately from the repository
root before starting the worker:

```bash
uv --config-file uv.toml run --project services/clef-server clef_server \
  --config services/clef-server/clef_server.yaml
```

Alternatively, configure the decision entry for an independently operated
compatible endpoint. Keep its address aligned with the service configuration.
Refer to {doc}`/reference/clef-flash` for operation and readiness. Pass a profile
containing only NIM roles to `smoke_test.py`. The worker checks the decision
service's health separately during startup.

Tea making's temperature observation requires image chat with JSON schema
output. For a Cosmos3 Reasoner NIM that supports this request, set
`models.vlm.adapter.capabilities.json_schema: true` in the tea worker's selected
model profile. Keep the VLM's other capability settings. See the
[Cosmos3 Reasoner structured output documentation](https://docs.nvidia.com/nim/cosmos/4.1.0/reasoning.html#structured-output).

Use the worker's selected `voice_gate_yaml` path for `gate_path` (Tea making
defaults to `voice_gate.yaml`). Disable speaker ASR in that file, and back up
and restore the same file. Interaction
mode does not select the ASR backend: keep the selected conversation mode, or
choose another mode independently. Use a
different backup directory when adapting another sample. If the directory
already exists, this procedure fails without overwriting its original local
configuration or changing the active files. Do not rerun the switch to replace
a backup; restore first and retain the backup for recovery. To switch again
after restoring, choose a new unused backup directory.

When all required roles use NIM endpoints, run only the agent sample; skip its
`model-servers/` convenience launcher. That launcher always starts its declared
local servers and does not read the consumer profile's `external` ownership.
For a mixture of local and NIM models, keep only the local servers in the model
launcher's list and GPU-profile entries, and tune their budgets together.

To return simple VLM to local development, restore both saved configurations,
start the local stack, and restart the sample:

```bash
cp /tmp/simple-vlm.local-backup/models.json agent-samples/simple-vlm-example/yaml/models.json
cp /tmp/simple-vlm.local-backup/voice_gate.yaml agent-samples/simple-vlm-example/yaml/voice_gate.yaml
uv run --project agent-samples/simple-vlm-example/model-servers simple_vlm_example_model_servers
uv run --project agent-samples/simple-vlm-example simple_vlm_example
```

Restoring the voice-gate YAML reselects required local speaker ASR. Restoring a
profile does not stop remote NIMs; the deployment operator controls them. These
copies preserve your local customization; resetting tracked files to repository
defaults would discard it.

## Removed managed NIM stack

The former `model_servers_nim` command, hardware profiles, engine export cache,
and HTTP compatibility services are removed. They duplicated infrastructure
lifecycle and model adapter behavior. Deploy the native NIM services with the
operator's tooling, then replace local aliases such as `llm`, `vlm`, and `embed`
with native model IDs in a consumer profile. The removed compatibility surfaces
include `nim_model_adapter`, `nim_riva_server`, `nim_server`, `magpie_nim_tts`,
and `xr_ai_vllm.serve_nim`.
