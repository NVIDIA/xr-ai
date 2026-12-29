<!--
  SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
  SPDX-License-Identifier: Apache-2.0
-->

# Run the same Hub app from a checkout and an installed SDK

This Linux prototype bundles **DeviceIOHub only**. It builds local wheels and
uses an independent Python environment for the service. The application stays
as source. The test needs `python3`, `uv`, a compatible installed Python (3.11–3.14),
a writable cache and access to configured package indexes or populated caches. It was exercised
with Python 3.14 and uv 0.12.3.

From the repository root, use a fresh output directory.

```bash
wheelhouse=$(mktemp -d)
python3 .github/scripts/build_service_wheels.py "$wheelhouse"
UV_PYTHON=3.14 python3 .github/scripts/smoke_service_wheels.py "$wheelhouse"
```

The smoke runs **`uv run python main.py`** with identical app source and
`hub.yaml` in three environments. One uses an editable checkout SDK, another
uses pip in an independent directory, and a third is an independent uv
project with a `pyproject.toml` referencing the local wheelhouse. The app
needs no config argument or service command on PATH. The harness supplies
private IPC paths and test traces.

Each app has a sibling `sample-helpers` directory. The uv project declares
this source dependency as editable, like the repository samples. The other
two environments install it with `uv pip install --editable ../sample-helpers`.
The smoke verifies normal imports from that sibling without path injection.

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

The local builder gives the Hub variants of `xr-ai` and `xr-ai-services` a
`+hub` version. The former requires the exact latter version. A normal
`xr-ai-services` wheel offers only path functions and cannot satisfy that pin.
Select the local aggregate explicitly, including in environments that already
have the ordinary aggregate installed.

```bash
python -m pip install --find-links "$wheelhouse" 'xr-ai==0.1.0+hub'
python -m pip check
```

The smoke exercises that install in a fresh environment and one with the
ordinary services wheel already installed. It verifies that pip replaces
the path-only package. Third-party dependencies resolve normally.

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
three wheel files, uv policy, the Python request and the interpreter path
selected by `uv python find`. A changed interpreter selects a separate cache.
If the cached command disappears, setup clears the incomplete environment
under the lock and writes a ready marker only after successful installation.
This check does not detect arbitrary changes to installed files. The SDK
install tree stays unchanged. These wheels do not contain third-party dependencies.

The smoke verifies the exact bundle contents, command and helper bytes, and
executable mode. It provisions a cold
runtime with `--help`, then uses that warm runtime for the app. A test-only
LiveKit connector in the disposable service environment sends a synthetic
request through the real Hub and SDK IPC. The app echoes `pong:wheel-smoke`.
With no config, the Hub keeps web and token listeners disabled. The test
explicitly enables the Hub web server on loopback, leaves `web_client_dir`
unset and verifies the served index against the source asset. It checks
`GET /healthz` returns only `{"status": "ready"}`, sends SIGTERM to `uv run`
and checks the app and Hub both exited and were reaped.
It checks all wheel contents for accidental inclusion of the sample helper,
checks the installed SDK tree for writes and verifies a missing built-in
fails clearly. See `tests/fixtures/wheel_hub` for the source and fixture.

This validates local packaging and IPC only. It does not publish an index
release, bundle other services, run a real LiveKit room or qualify GPU,
Docker or media workloads.
