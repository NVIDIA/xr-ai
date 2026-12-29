<!--
  SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
  SPDX-License-Identifier: Apache-2.0
-->

# Adding CloudXR to a sample

## Overview

Use CloudXR when your agent application needs to display a server-rendered
scene on an XR device. Adding the shared runtime gives your application a
rendering connection alongside the hub's camera, audio, and data connection.

For the broader orchestrator pattern, refer to {doc}`adding-a-sample`.

## 1 — Add the process to the orchestrator

```python
from pathlib import Path

import xr_ai_services
from xr_ai_launcher import Process

sample_dir = Path(__file__).resolve().parent
processes = [
    Process("hub", xr_ai_services.device_io_hub()),
    Process("cloudxr", xr_ai_services.cloudxr_runtime(),
            config=sample_dir / "yaml/cloudxr_runtime.yaml"),
]
```

Keep the application coroutine inside the `async with run_stack(processes)`
scope in the sample's `main.py`.

(add-cloudxr-runtime-yaml-to-the-sample-root)=
## 2 — Add `cloudxr_runtime.yaml` to the sample's `yaml/` directory

The `Process.config` value above passes this file as `--config`.

```yaml
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# CloudXR runtime configuration.
cloudxr_install_dir: ~/.cloudxr

# Accept the NVIDIA CloudXR license agreement non-interactively. The agreement
# ships with the SDK and is copied in third_party_licenses/nvidia-cloudxr-runtime-6.2.0/.
# Written once to <cloudxr_install_dir>/run/eula_accepted; ignored on subsequent runs.
accept_eula: true

# Device profile — controls transport and XR device defaults.
# Valid: auto-native | auto-webrtc | apple-vision-pro | ipad-pro | quest3
cloudxr_env:
  NV_DEVICE_PROFILE: auto-webrtc

# ── Ports (do not conflict with LiveKit) ──────────────────────────────────────
# CloudXR native service:  localhost:49100  (internal)
# WSS proxy (TLS):         0.0.0.0:48322   (XR clients connect here; WebRTC profiles only)
```

## Select one client profile

`NV_DEVICE_PROFILE` selects both the client type and CloudXR transport. The
choice is exclusive per run: one stack serves either WebRTC clients or native
clients, not both. Change the profile and restart the stack when switching.

| Client | `NV_DEVICE_PROFILE` | WSS proxy on 48322 |
|---|---|---|
| `client-samples/web-xr/` | `auto-webrtc` | used |
| `client-samples/ios-visionos/` | `auto-native` | unused |

The runtime also accepts the legacy device-specific profiles `apple-vision-pro`,
`ipad-pro`, and `quest3`. Use `auto-webrtc` for the Quest 2/3/3S path documented in the
[CloudXR.js requirements](https://docs.nvidia.com/cloudxr-sdk/latest/requirement/cloudxrjs_req.html)
so the runtime waits for the client and discovers its device settings
dynamically.

## Notes

- On first run the service downloads the pinned CloudXR Runtime SDK from public
  NGC (no API key needed), verifies its SHA-256, and unpacks it under
  `<cloudxr_install_dir>/sdk/`. Without network access, place the SDK tarball at
  the path printed in the download error and restart. The SDK's libraries need
  the system `libssl3` and `libbsd0` packages, which Ubuntu installs by default.
- CloudXR and the DeviceIOHub are **independent stacks**. CloudXR streams
  simulation and render content through the transport selected by the device
  profile; the hub handles agent media via LiveKit. They share no ports.
- WebRTC profiles (`auto-webrtc` and `quest3`) start a WSS proxy on port 48322
  for signaling. Native profiles use a direct native transport and do not need
  the proxy. To change the proxy port, set `PROXY_PORT` in the process
  environment, `cloudxr_env`, or the configured env file; the env file wins,
  followed by the process environment and then `cloudxr_env`. The value must
  be an integer from 1 to 65535. Configure Web-XR clients to use that same port.
- After CloudXR is ready, activate its environment to run an OpenXR app against
  it. Run this in a separate terminal each time you start a new shell against a
  running stack:

  ```bash
  source ~/.cloudxr/run/cloudxr.env
  ```

- For the full list of supported `NV_*` environment variables, refer to the
  CloudXR runtime documentation.
