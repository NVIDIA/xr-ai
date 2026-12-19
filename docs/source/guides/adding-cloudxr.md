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
PROCESSES = [
    Process("hub",     "../../services/device-io-hub",  "device_io_hub"),
    Process("cloudxr", "../../services/cloudxr-runtime", "cloudxr_runtime",
            config="yaml/cloudxr_runtime.yaml"),  # ← add this
    Process("worker",  "worker",                "my_agent_worker"),
]
```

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
# CloudXR Runtime signaling: localhost:49100 (internal)
# Standalone WSS proxy:    0.0.0.0:48322   (WebRTC profiles only)
```

## Select one client profile

`NV_DEVICE_PROFILE` selects both the client type and CloudXR transport. The
choice is exclusive per run: one stack serves either WebRTC clients or native
clients, not both. Change the profile and restart the stack when switching.

| Client | `NV_DEVICE_PROFILE` | Signaling |
|---|---|---|
| `client-samples/web-xr/` | `auto-webrtc` | WSS on 8080 in XR Render or 48322 for the standalone proxy |
| `client-samples/ios-visionos/` | `auto-native` | CloudXR native signaling |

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
  profile; the hub handles agent media via LiveKit. XR Render routes both
  services' web signaling through its web frontend on port 8080.
- Standalone WebRTC profiles (`auto-webrtc` and `quest3`) start a WSS proxy on
  port 48322. Native profiles connect directly. To change the standalone proxy
  port, set `PROXY_PORT` in the configured env file, process environment, or
  `cloudxr_env`, in that precedence order. Set `cloudXRPort` under
  `client_defaults` in the frontend YAML to prefill the public port, or enter it
  in the WebXR client. For a direct DeviceIOHub web server, the equivalent hub
  key is `web_client_cloudxr_port`. When a frontend serves the WebXR route, set
  `XR_AI_CLOUDXR_EXTERNAL_WEB_SIGNALING=1` in the CloudXR process to delegate
  public WebSockets to that frontend. With the launcher, set it in the CloudXR
  `Process` environment.
- After CloudXR is ready, activate its environment to run an OpenXR app against
  it. Run this in a separate terminal each time you start a new shell against a
  running stack:

  ```bash
  source ~/.cloudxr/run/cloudxr.env
  ```

- For the full list of supported `NV_*` environment variables, refer to the
  CloudXR runtime documentation.
