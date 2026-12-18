<!--
  SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
  SPDX-License-Identifier: Apache-2.0
-->

# Build your application

## Overview

Build your own XR AI application from a sample, using the checkout's SDK and
services. This reference workflow keeps application code and configuration
under `apps/<your-app>/`, outside the repository's sample catalog. Adapt the
application layout and tooling to its owner's requirements. Refer to
[Engineering guidance](https://github.com/NVIDIA/xr-ai/blob/main/AGENTS.md#engineering-guidance).

## Start from a source checkout

The directions below assume the application is under `apps/<your-app>/`. The
XR AI SDK distributions are not published to a package registry; they resolve
through relative `[tool.uv.sources]` entries in each application's
`pyproject.toml`.

Use the latest stable release by default, falling back to the latest
prerelease when no stable release exists. Use `main` when the application
needs unreleased changes. The documentation and checkout must use the same
ref: use `https://nvidia.github.io/xr-ai/<ref>/`, replacing `<ref>` with
the selected release tag or `main`. The `/latest/` alias can fall back to
`main` when a release lacks current entry points, so it does not guarantee
a match with a release checkout.

Create the checkout:

```bash
git clone https://github.com/NVIDIA/xr-ai.git
cd xr-ai
```

To use the latest stable release, or the latest prerelease when no stable
release exists, run:

```bash
release_tag="$(git tag --list 'v*' | python3 .github/scripts/select_latest_docs_release.py)"
if [ -n "$release_tag" ]; then
  git checkout "$release_tag"
else
  echo "No release tag found; continuing on main." >&2
fi
```

After checking out a release, confirm that
`docs/source/guides/building-your-app.md` and
`skills/build-your-app/SKILL.md` exist in the checkout. If either is absent,
ask before switching the documentation, skill, and checkout to `main`.

Read `AGENTS.md`, then review the
{doc}`system requirements </getting_started/requirements>` and
{doc}`credential sources </getting_started/credentials>` before resolving the
application. Choose local model services or hosted endpoints. If setup already
selected one, keep that choice. The copied reference application uses local
model services by default. For hosted inference, refer to
{doc}`/guides/deploying-with-nim`; the hub still needs NVENC and NVDEC on its
host as described in the system requirements.

## Choose the layers your application needs

```{list-table}
:header-rows: 1
:widths: 35 65

* - Package
  - Use it for
* - {doc}`xr-ai-launcher </reference/python/xr_ai_launcher/index>`\
    Import: `xr_ai_launcher`\
    Source: `utils/xr-ai-launcher`
  - Process management for starting DeviceIOHub, workers, and application
    services in dependency order, with only `xr-ai-gpu` as a runtime dependency.
* - {doc}`xr-ai-hub-client </reference/python/xr_ai_hub/index>`\
    Import: `xr_ai_hub`\
    Source: `agent-sdk/xr-ai-hub`
  - IPC with DeviceIOHub, participant events, data and audio messages, and live
    frame access.
* - {doc}`xr-ai-logging </reference/python/xr_ai_logging/index>`\
    Import: `xr_ai_logging`\
    Source: `utils/xr-ai-logging`
  - Shared logging setup used by the copied orchestrator and worker.
* - {doc}`xr-ai-models </reference/python/xr_ai_models/index>`\
    Import: `xr_ai_models`\
    Source: `agent-sdk/xr-ai-models`
  - Typed LLM, VLM, STT, TTS, and embedding clients selected from deployment
    profiles.
* - {doc}`xr-ai-agent-runtime </reference/python/xr_ai_runtime/index>`\
    Import: `xr_ai_runtime`\
    Source: `agent-sdk/xr-ai-runtime`
  - Typed agent lifecycle, registration, publication, and participant-scoped
    subscriptions.
* - {doc}`xr-ai-tools </reference/python/xr_ai_tools/index>`\
    Import: `xr_ai_tools`\
    Source: `agent-sdk/xr-ai-tools`
  - Typed `Tool` and `ToolSet` objects. Add `relay` for `run_tool_loop()`,
    `frames` for live-frame selection, and `vision` for VLM query tools.
* - {doc}`xr-ai-voice </reference/python/xr_ai_voice/index>`\
    Import: `xr_ai_voice`\
    Source: `agent-sdk/xr-ai-voice`
  - The `VoiceAgent` runtime for hub transport, STT, voice gating, TTS,
    interruption, readiness, and cleanup.
* - {doc}`xr-ai-voicegate </reference/python/xr_ai_voicegate/index>`\
    Import: `xr_ai_voicegate`\
    Source: `utils/xr-ai-voicegate`
  - Wake-phrase and follow-up-turn gating used by the copied voice application.
* - {doc}`xr-ai-web-events </reference/python/xr_ai_web_events/index>`\
    Import: `xr_ai_web_events`\
    Source: `agent-sdk/xr-ai-web-events`
  - A bounded browser view for compact application events explicitly selected
    by the application.
```

The distribution names, import names, and source directories are not always
identical. In particular, `xr-ai-hub-client` comes from
`agent-sdk/xr-ai-hub`, and `xr-ai-agent-runtime` comes from
`agent-sdk/xr-ai-runtime`. Refer to {doc}`/components/agent-sdk` for package
ownership boundaries and composition guidance.

<a id="copy-the-reference-application"></a>
## Copy the Conversation application

`agent-samples/conversation-example/` combines conversation, visual questions,
one-shot alerts, and note-taking. Copy its tracked files from the repository
root and rename its Python package and worker configuration. Keep only the
destinations your application needs. The deprecated
{doc}`Simple VLM sample </reference/simple-vlm-example>` remains available for
the browser demo and existing integrations.

```bash
mkdir -p apps/my-app
git archive HEAD agent-samples/conversation-example |
  tar -x --strip-components=2 -C apps/my-app
mv apps/my-app/conversation_example apps/my-app/my_app
mv apps/my-app/yaml/conversation_example.yaml apps/my-app/yaml/my_app.yaml
```

Replace the sample names consistently:

| Existing name | Application name |
|---|---|
| `conversation_example_worker` | `my_app_worker` |
| `conversation-example` | `my-app` |
| `conversation_example` | `my_app` |

Substitute the application's real kebab-case name for `my-app`, then derive its
snake-case package and command names mechanically. Apply the
replacements in the listed order across the entire copied tree, including
comments and docstrings. Update any remaining `agent-samples/`
working-directory references to `apps/`, and change prose that still describes
the application as a repository sample. The following check should produce no
output:

```bash
rg -ni 'conversation[-_ ]example' apps/my-app
```

The `apps/` and `agent-samples/` directories are at the same depth, so the
copied projects' relative sources continue to work. Keep each
`[tool.uv.sources]` entry paired with its distribution in
`[project].dependencies`. Every unpublished XR AI dependency must retain a
repository source mapping.

Use this map to separate reusable scaffolding from the sample's capabilities:

| Files | Reuse | Replace or adapt |
|---|---|---|
| `main.py` and the root `pyproject.toml` | Keep the `run_stack` entry point, DeviceIOHub process, worker process, and launcher source entries. | Rename the project, command, logging namespace, worker command, and worker YAML path. Update `project.description` to describe the application. Add only application-owned service processes. |
| `yaml/device_io_hub.yaml` | Keep the typed DeviceIOHub configuration shape. | Set the room, ports, web client, and network behavior. Refer to the [DeviceIOHub reference YAML](https://github.com/NVIDIA/xr-ai/blob/main/services/device-io-hub/device_io_hub.yaml) for coupled port and URL changes. |
| `my_app/__init__.py` and `my_app/__main__.py` | Keep the named-package layout, console entry point, argument parsing, and delegation to `run_app()`. | Rename the distribution, package, and entry point. Remove dependencies only after their imports and features are gone. |
| `my_app/config.py` and `yaml/my_app.yaml` | Keep typed loading and paths resolved relative to the YAML file. | Replace the prompt, frame, model, voice, and application-specific settings with the fields the application consumes. |
| `my_app/app.py` | Keep the `AgentRuntime`, `AgentRouter`, and `VoiceAgent` composition and lifecycle for the capabilities retained. | Adapt registered destinations, model roles, health probes, output topics, and context subscriptions together. Keep the router decision service while using routing. |
| `my_app/_visual_agents.py`, `_alert_agent.py`, `_alert_checks.py`, `_alert_compile.py`, `_note_taking.py`, and `prompts/` | Keep participant-scoped ownership and cancellation patterns. Refer to {doc}`/reference/conversation-example` for their boundaries. | Adapt or remove the current-view, alert, and note-taking destinations and their prompts, tools, and subscriptions. Do not leave removed destinations registered. |
| `yaml/models.json` | Keep the adapter and endpoint separation. | Declare only the logical model roles, client adapters, and shared endpoints the application needs. Do not add model-server deployment or readiness settings. |
| `yaml/voice_gate.yaml` | Keep it when the application uses voice. | Choose conversation controls or direct speech using {ref}`voice-conversation-controls`, and test the application's first spoken request. |
| `README.md` | Keep a short configure and run path. | Describe the application, its owned and reused processes, settings, and exact start commands. |

Rewrite the copied README as application-owned documentation. Replace its title
and the “Conversation example” and “This sample” descriptions, and remove links
to the Conversation sample reference. In particular, make sure the name
replacements did not leave a nonexistent `/reference/my-app.html` link. Change
its working directory to `apps/my-app/` and use the model-server command shown
below.
The copied `model-servers/` directory is an application-owned preset if you
choose to maintain it; the commands below reuse the repository's Conversation
stack without changing its configuration.

The copied DeviceIOHub YAML leaves credentials blank, so the hub generates a
fresh pair at startup. To use a fixed pair, set `LIVEKIT_API_KEY` and
`LIVEKIT_API_SECRET` in the launch environment. Never put actual keys or tokens
in source files. Refer to {doc}`/getting_started/credentials` for the supported
credential sources.

Frame selection and vision inference use separate public paths: import
live-frame selection from `xr_ai_tools.current_frame` and image inference from
`xr_ai_tools.vision`.

## Resolve and run the application

From `apps/my-app/`, resolve the application project before starting the stack:

```bash
