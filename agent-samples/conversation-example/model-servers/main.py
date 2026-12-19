# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Launch the local model servers required by conversation-example."""

from __future__ import annotations

import argparse
from pathlib import Path

from xr_ai_model_server_stack import run_model_stack

_BASE = Path(__file__).resolve().parent
_PROJECTS = _BASE.parents[2] / "services"
_SERVERS = (
    (_PROJECTS / "speaker-stt", "speaker_stt"),
    (_PROJECTS / "pocket-tts", "pocket_tts_server"),
    (_PROJECTS / "nemotron-omni-llm", "nemotron_omni_llm_server"),
    (_PROJECTS / "vlm-server", "vlm_server"),
    (_PROJECTS / "clef-server", "clef_server"),
)


def run() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stop",
        action="store_true",
        help="Stop this sample's configured model servers and exit.",
    )
    parser.add_argument(
        "--gpu-profile",
        metavar="NAME",
        help="Select a startup hardware profile; with --stop, apply its port overrides without GPU detection.",
    )
    args = parser.parse_args()
    try:
        run_model_stack(_BASE, _SERVERS, stop=args.stop, gpu_profile=args.gpu_profile)
    except (ValueError, RuntimeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    run()
