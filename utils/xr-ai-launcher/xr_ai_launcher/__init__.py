# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
xr-ai-launcher — process management for the xr-ai stack.

Uses the standard library and the lightweight xr-ai-gpu utility so samples
do not pull in the dependency chain of the processes they manage.

Typical usage::

    import xr_ai_services
    from xr_ai_launcher import Parallel, Process, run_stack, run_with_signal_shutdown

    PROCESSES = [
        Process("hub", xr_ai_services.device_io_hub()),
        Parallel([
            Process("stt", xr_ai_services.stt_server()),
            Process("tts", xr_ai_services.pocket_tts_server()),
        ]),
    ]

    async def run() -> None:
        async with run_stack(PROCESSES):
            await run_my_app()

    if __name__ == "__main__":
        run_with_signal_shutdown(run())
"""

from xr_ai_gpu import GPUInventoryError

from ._cloudxr_env import (
    NATIVE_DEVICE_PROFILES,
    XR_RUNTIME_VAR,
    is_native_profile,
    load_cloudxr_env,
    read_device_profile,
)
from ._config import read_config_scalar
from ._credentials import (
    ensure_credentials,
    load_credentials,
    require_credentials,
    warn_if_missing,
)
from ._gpu import detect_gpu_config
from ._models import ModelDeployment, load_deployment_profile, load_model_deployment
from ._ownership import has_ownership_marker, pid_on_port_checked
from ._processes import ManagedProcess
from ._shutdown import run_with_signal_shutdown
from ._stack import Parallel, Process, run_stack

__all__ = [
    "XR_RUNTIME_VAR", "load_cloudxr_env",
    "NATIVE_DEVICE_PROFILES", "is_native_profile", "read_device_profile",
    "ensure_credentials", "load_credentials", "require_credentials", "warn_if_missing",
    "read_config_scalar",
    "GPUInventoryError", "detect_gpu_config",
    "ModelDeployment", "load_deployment_profile", "load_model_deployment",
    "has_ownership_marker", "pid_on_port_checked",
    "ManagedProcess",
    "Parallel", "Process", "run_stack", "run_with_signal_shutdown",
]
