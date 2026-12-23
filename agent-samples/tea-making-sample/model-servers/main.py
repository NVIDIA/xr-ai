# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Launch the local model servers required by tea-making-sample."""

from __future__ import annotations

import argparse
import asyncio
from collections.abc import Sequence
from pathlib import Path

import xr_ai_services
from xr_ai_launcher import Process, detect_gpu_config, require_credentials, run_stack
from xr_ai_logging import setup_logging
from xr_ai_sample_helpers.service_config_overrides import temporary_service_configs
from xr_ai_sample_helpers.shutdown import run_with_signal_shutdown

_HERE = Path(__file__).resolve().parent
_PROFILES = _HERE / "yaml"


def parse_args(argv: Sequence[str] | None = None) -> tuple[argparse.ArgumentParser, argparse.Namespace]:
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="Keep this terminal open. Press Ctrl+C to stop all launched models.",
        allow_abbrev=False,
    )
    parser.add_argument(
        "--gpu-profile",
        metavar="NAME",
        help="Select a hardware profile for the foreground model servers.",
    )
    return parser, parser.parse_args(argv)


async def run_model_servers(gpu_profile: str | None) -> None:
    profile = gpu_profile if gpu_profile is not None else detect_gpu_config()
    services = (
        Process("speaker_stt", command=xr_ai_services.speaker_stt()),
        Process("pocket_tts_server", command=xr_ai_services.pocket_tts_server()),
        Process("nemotron_omni_llm_server", command=xr_ai_services.nemotron_omni_llm_server()),
        Process("clef_server", command=xr_ai_services.clef_server()),
        Process("embedding_server", command=xr_ai_services.embedding_server()),
    )
    with temporary_service_configs(_PROFILES, profile, services) as processes:
        setup_logging("orchestrator", namespace="tea-making-sample-models")
        require_credentials("HF_TOKEN")
        async with run_stack(processes):
            await asyncio.Future()


async def main(argv: Sequence[str] | None = None) -> None:
    parser, args = parse_args(argv)
    try:
        await run_model_servers(args.gpu_profile)
    except (ValueError, RuntimeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    run_with_signal_shutdown(main())
