<!--
  SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
  SPDX-License-Identifier: Apache-2.0
-->

# Run the same Hub app from a checkout and an installed SDK

This Linux prototype bundles **DeviceIOHub only**. It builds local wheels and
uses an independent Python environment for the service. The application stays
as source. The test needs `python3`, `uv`, a writable cache and access to the
configured package indexes or populated dependency caches. It was exercised
with Python 3.14 and uv 0.12.3.

From the repository root, use a fresh output directory.

```bash
wheelhouse=$(mktemp -d)
python3 .github/scripts/build_service_wheels.py "$wheelhouse"
UV_PYTHON=3.14 python3 .github/scripts/smoke_service_wheels.py "$wheelhouse"
```

The smoke runs **`uv run python main.py`** in two source app directories.
It prepares each app's `.venv` once. The checkout uses an editable SDK
via `uv sync`. A temporary directory outside the checkout uses a pip-installed
SDK. In each case `uv run` discovers the local environment without activation
or a manually edited `PATH`. Both apps have identical `main.py` and `hub.yaml`.
The app passes its adjacent YAML to Hub and needs no config argument.
The harness supplies a private directory for test IPC and event traces.
Each source app has a sibling `sample-helpers` directory containing the sample's
readiness, shutdown and service configuration helpers. The smoke prepares
this source dependency with `uv pip install --editable ../sample-helpers` in each
app environment. The repository samples use editable paths in their
`pyproject.toml` files so `uv run` resolves it automatically. The smoke checks
that the helpers load from the sibling directory without path injection.

```python
import xr_ai_services
from xr_ai_launcher import Process, run_stack
from xr_ai_sample_helpers.readiness import serve_readiness
from xr_ai_sample_helpers.shutdown import cancel_on_sigterm


with cancel_on_sigterm(), serve_readiness(port) as app_ready:
    services = [Process("hub", xr_ai_services.device_io_hub(), config=config)]
    async with run_stack(services), app_ready() as ready_file:
        await _echo(run_dir, ready_file)
```

The installed test uses one `python -m pip install -c sdk-constraints.txt xr-ai`
and checks the environment with `pip check`. The temporary constraints point the
XR AI distributions at the six local wheels. pip resolves the SDK's external
dependencies normally. To install all six wheels in your own clean environment
without a constraints file, use `python -m pip install "$wheelhouse"/xr_ai*.whl`.

The app calls `xr_ai_services.device_io_hub()` to get an absolute path.
The relative location is `services/device-io-hub/bin/device_io_hub` under
either the checkout root or the installed `xr_ai_services/_bundle` directory.
A missing service raises an error before launch. Use an absolute executable
such as `/opt/stt/bin/stt_server` for a separately installed runtime.
The launcher never searches `PATH`.

## What runs

The aggregate `xr-ai` package declares SDK dependencies. The build script
stages the executable, one shared `services/launch_service.py` helper,
the repository `uv.toml` and three first-party wheels
(Hub service, Hub client and logging) in the `xr-ai-services` wheel before Hatch
builds it. Building that project directly includes the path functions alone.
The launcher wheel is independent of both the path functions and the payload.

The checkout and installed commands use the same POSIX shell entry and
Python standard-library helper. Neither imports the SDK to bootstrap the
service. The checkout entry syncs the Hub project. The same entry in the wheel
uses `uv` to prepare a private environment under
`${XDG_CACHE_HOME:-$HOME/.cache}/xr-ai/device-io-hub/<digest>/venv` and then
executes its console script. A lock serializes setup. The digest covers the
three wheel files, uv policy and `UV_PYTHON`. The SDK install tree stays
unchanged. These wheels do not contain third-party dependencies.

The smoke verifies the exact bundle contents, command and helper bytes, and
executable mode. It provisions a cold
runtime with `--help`, then uses that warm runtime for the app. A test-only
LiveKit connector in the disposable service environment sends a synthetic
request through the real Hub and SDK IPC. The app echoes `pong:wheel-smoke`.
The test verifies `GET /healthz` returns only `{"status": "ready"}`, sends
SIGTERM to `uv run` and checks the app and Hub both exited and were reaped.
It checks all wheel contents for accidental inclusion of the sample helper,
checks the installed SDK tree for writes and verifies a missing built-in
fails clearly. See `tests/fixtures/wheel_hub` for the source and fixture.

This validates local packaging and IPC only. It does not publish an index
release, bundle other services, run a real LiveKit room or qualify GPU,
Docker or media workloads.
