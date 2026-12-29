<!--
  SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
  SPDX-License-Identifier: Apache-2.0
-->

# XR AI core distribution

The metadata-only `xr-ai` wheel installs the launcher, GPU inventory, logging,
Hub client and service paths. Use `xr_ai_services.device_io_hub()` for the
Hub executable included by the [local wheelhouse builder](../../utils/xr-ai-launcher/WHEEL_PROTOTYPE.md).
The builder gives both the aggregate and the services wheel a local `+hub` version.
The standard `xr-ai-services` wheel contains only path functions. For other
runtimes, pass the absolute path of a separately installed executable.

Refer to the [application guide](https://nvidia.github.io/xr-ai/latest/guides/building-your-app.html#install-from-a-wheelhouse)
for wheelhouse installation and process ownership.
