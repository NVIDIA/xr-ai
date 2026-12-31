# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Absolute paths to built-in XR AI service executables.

Functions locate a command without starting it. They raise FileNotFoundError
for services absent from this checkout or bundle and PermissionError when
the file lacks execute permission. Resolution is independent of the working
directory and PATH. A source checkout uses ``services/<project>/bin/<command>``;
an installed package uses that layout under ``xr_ai_services/_bundle/``.
An ordinary wheel contains no service payloads.

Example::

    import xr_ai_services

    hub_path = xr_ai_services.device_io_hub()

These functions do not start services, read configuration, or select GPUs.
"""

import os
from pathlib import Path

__all__ = [
    "clef_server",
    "cloudxr_runtime",
    "device_io_capture",
    "device_io_hub",
    "embedding_server",
    "livekit_server",
    "magpie_tts_server",
    "nemotron3_nano_llm_server",
    "nemotron_omni_llm_server",
    "openxr_service",
    "pocket_tts_server",
    "rag_service",
    "speaker_stt",
    "stt_server",
    "video_memory_service",
    "vlm_server",
    "web_frontend",
]


def _executable(relative: str) -> Path:
    package = Path(__file__).resolve().parent
    project = package.parent
    if project.name == "xr-ai-services" and (project / "pyproject.toml").is_file():
        services = project.parent
    else:
        services = package / "_bundle/services"
    path = services / relative
    if not path.is_file():
        raise FileNotFoundError(
            f"Built-in service {path.name!r} is missing from this XR AI checkout or bundle: {path}. "
            "Install a bundle containing the service or specify an absolute executable."
        )
    if not os.access(path, os.X_OK):
        raise PermissionError(f"Service command is not executable: {path}")
    return path


def clef_server() -> Path:
    """Return the absolute path to the Clef model server executable."""
    return _executable("clef-server/bin/clef_server")


def cloudxr_runtime() -> Path:
    """Return the absolute path to the CloudXR runtime executable."""
    return _executable("cloudxr-runtime/bin/cloudxr_runtime")


def device_io_capture() -> Path:
    """Return the absolute path to the DeviceIOHub capture service executable."""
    return _executable("device-io-hub/bin/device_io_capture")


def device_io_hub() -> Path:
    """Return the absolute path to the DeviceIOHub executable."""
    return _executable("device-io-hub/bin/device_io_hub")


def embedding_server() -> Path:
    """Return the absolute path to the embedding server executable."""
    return _executable("embedding-server/bin/embedding_server")


def livekit_server() -> Path:
    """Return the absolute path to the LiveKit server executable."""
    return _executable("livekit-server/bin/livekit_server")


def magpie_tts_server() -> Path:
    """Return the absolute path to the Magpie TTS server executable."""
    return _executable("magpie-tts/bin/magpie_tts_server")


def nemotron3_nano_llm_server() -> Path:
    """Return the absolute path to the Nemotron 3 Nano server executable."""
    return _executable("nemotron3-nano-llm/bin/nemotron3_nano_llm_server")


def nemotron_omni_llm_server() -> Path:
    """Return the absolute path to the Nemotron Omni server executable."""
    return _executable("nemotron-omni-llm/bin/nemotron_omni_llm_server")


def openxr_service() -> Path:
    """Return the absolute path to the OpenXR service executable."""
    return _executable("openxr-service/bin/openxr_service")


def pocket_tts_server() -> Path:
    """Return the absolute path to the Pocket TTS server executable."""
    return _executable("pocket-tts/bin/pocket_tts_server")


def rag_service() -> Path:
    """Return the absolute path to the RAG service executable."""
    return _executable("rag-service/bin/rag_service")


def speaker_stt() -> Path:
    """Return the absolute path to the speaker STT server executable."""
    return _executable("speaker-stt/bin/speaker_stt")


def stt_server() -> Path:
    """Return the absolute path to the batch STT server executable."""
    return _executable("stt-server/bin/stt_server")


def video_memory_service() -> Path:
    """Return the absolute path to the video memory service executable."""
    return _executable("video-memory-service/bin/video_memory_service")


def vlm_server() -> Path:
    """Return the absolute path to the vision-language model server executable."""
    return _executable("vlm-server/bin/vlm_server")


def web_frontend() -> Path:
    """Return the absolute path to the web frontend executable."""
    return _executable("web-frontend/bin/web_frontend")
