# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""GPU smoke test for services/vlm-server.

Spawns the real ``vlm_server`` subprocess against a generated temp YAML, waits
for its readiness file, and requires the first 1280x720 image stream to
complete within the sample's 120-second inference budget. A fresh managed
container must not depend on a previous container's compilation cache.
"""
from __future__ import annotations

import asyncio
import io
import os
import re
import sys
import tempfile
import time
from pathlib import Path

import pytest
import yaml
from PIL import Image
from xr_ai_models import load_models_config_from_dict, make_vlm

from _helpers import stop_server
from _helpers_subprocess import pick_free_port, port_is_free
from _helpers_vlm_stream import require_complete_vlm_stream

pytestmark = [pytest.mark.asyncio, pytest.mark.gpu]


_REPO_ROOT       = Path(__file__).resolve().parent.parent
_VLM_SERVER_DIR  = _REPO_ROOT / "services" / "vlm-server"
_DEFAULT_WEIGHTS = Path("~/.cache/huggingface/hub/models--nvidia--Cosmos3-Nano").expanduser()

# Allow checkpoint downloads and cold backend initialization independently of
# the bounded first-image inference check below.
_STARTUP_TIMEOUT_S   = 1800.0

async def _wait_for_ready(ready_file: Path, proc: asyncio.subprocess.Process) -> None:
    deadline = time.monotonic() + _STARTUP_TIMEOUT_S
    while time.monotonic() < deadline:
        if proc.returncode is not None:
            raise RuntimeError(f"vlm_server exited early with code {proc.returncode}")
        if ready_file.exists():
            return
        await asyncio.sleep(0.5)
    raise TimeoutError(f"vlm_server did not signal readiness within {_STARTUP_TIMEOUT_S}s")


async def test_vlm_server_chat_completions_smoke(monkeypatch):
    port = pick_free_port()

    # Always point at the standard HF cache. vLLM uses cached weights if
    # present and otherwise downloads on first start; either way the test
    # passes without manual prereqs.
    model_cache = _DEFAULT_WEIGHTS.parents[1]  # ~/.cache/huggingface

    with tempfile.TemporaryDirectory(prefix="vlm_smoke_") as td:
        td_path = Path(td)
        cfg_yaml = td_path / "vlm_server.yaml"
        ready_file = td_path / "ready"
        cfg = {
            "model": "nvidia/Cosmos3-Nano",
            "host": "127.0.0.1",
            "port": port,
            "served_model_name": "vlm",
            "model_cache": str(model_cache),
            "max_num_seqs": 1,
            "tensor_parallel_size": 1,
            "max_model_len": 8192,
            "gpu_memory_utilization": 0.80,
            "enforce_eager": True,  # skip CUDA graph capture for faster smoke
            "async_scheduling": True,
            "hf_overrides": {
                "architectures": ["Cosmos3ForConditionalGeneration"],
            },
            "mm_encoder_tp_mode": "data",
            "max_images_per_prompt": 4,
            "max_videos_per_prompt": 0,
            # docker backend: nvcc + flashinfer are pre-built in the NGC image.
            "vllm_backend": "docker",
            "vllm_image": "nvcr.io/nvidia/vllm:26.11-py3",
        }
        cfg_yaml.write_text(yaml.safe_dump(cfg))

        env = {**os.environ, "PYTHONUNBUFFERED": "1"}
        proc = await asyncio.create_subprocess_exec(
            sys.executable, str(_VLM_SERVER_DIR / "vlm_server" / "__main__.py"),
            "--config", str(cfg_yaml),
            "--ready-file", str(ready_file),
            stdout=sys.stdout, stderr=sys.stderr,
            env=env,
        )

        try:
            await _wait_for_ready(ready_file, proc)

            image = io.BytesIO()
            Image.new("RGB", (1280, 720), color=(128, 128, 128)).save(image, format="JPEG", quality=90)
            models = load_models_config_from_dict({"vlm": {
                "adapter": {"preset": "cosmos3_nano_reasoner"},
                "endpoint": {"base_url": f"http://127.0.0.1:{port}"},
            }})
            vlm = make_vlm(models, "vlm")
            content_chunks = []
            try:
                with require_complete_vlm_stream(monkeypatch):
                    async with asyncio.timeout(120):
                        async for chunk in vlm.stream_images(
                            [image.getvalue()], "What is the dominant color?",
                            system_prompt="Answer with one word.", max_tokens=4, timeout=120,
                        ):
                            content_chunks.append(chunk)
                content = "".join(content_chunks).strip()
                assert content, "stream returned no content"
                assert "gray" in content.casefold() or "grey" in content.casefold(), content
                assert "<think>" not in content.casefold(), (
                    "Cosmos3 Reasoner leaked reasoning markup into streamed content"
                )

                # Keep multi-image requests after the measured cold request.
                colors = ["red", "green", "blue", "yellow"]
                images = []
                for color in colors:
                    image = io.BytesIO()
                    Image.new("RGB", (256, 256), color=color).save(image, format="JPEG", quality=90)
                    images.append(image.getvalue())
                for ordered_images, expected in (
                    (images, colors),
                    (list(reversed(images)), list(reversed(colors))),
                ):
                    content_chunks = []
                    with require_complete_vlm_stream(monkeypatch):
                        async with asyncio.timeout(120):
                            async for chunk in vlm.stream_images(
                                ordered_images, "Name the dominant color of each image in order.",
                                system_prompt="Answer with color names only, separated by commas.",
                                max_tokens=24, temperature=0, timeout=120,
                            ):
                                content_chunks.append(chunk)
                    content = "".join(content_chunks).casefold()
                    assert re.findall(r"\b(?:red|green|blue|yellow)\b", content) == expected, content
            finally:
                await vlm.close()
        finally:
            await stop_server(proc)
        assert port_is_free(port), f"VLM service still listening on :{port}"
