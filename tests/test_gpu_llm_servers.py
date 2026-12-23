# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise both Docker-backed LLM services through inference and shutdown."""
from __future__ import annotations

import asyncio
import base64
import json
import os
import struct
import sys
import urllib.error
import urllib.request
import zlib
from pathlib import Path

import pytest
import yaml

from _helpers import stop_server
from _helpers_subprocess import pick_free_port, port_is_free

pytestmark = [pytest.mark.asyncio, pytest.mark.gpu]


_REPO_ROOT = Path(__file__).resolve().parents[1]
_N3_DIR    = _REPO_ROOT / "services" / "nemotron3-nano-llm"
_OMNI_DIR  = _REPO_ROOT / "services" / "nemotron-omni-llm"

# Budget for first-time weight downloads plus vLLM compile and FlashInfer JIT.
_STARTUP_TIMEOUT_S = 1800.0


def _tiny_png_bytes(size: int = 32) -> bytes:
    """Return bytes of a minimal valid grayscale PNG (stdlib only)."""
    def _chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    sig  = b"\x89PNG\r\n\x1a\n"
    ihdr = struct.pack(">IIBBBBB", size, size, 8, 0, 0, 0, 0)
    raw  = b"".join(b"\x00" + bytes([(i * 8) & 0xFF] * size) for i in range(size))
    idat = zlib.compress(raw, 9)
    return sig + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", idat) + _chunk(b"IEND", b"")


async def _wait_for_ready(ready_file: Path, proc: asyncio.subprocess.Process) -> None:
    async with asyncio.timeout(_STARTUP_TIMEOUT_S):
        while not ready_file.exists():
            if proc.returncode is not None:
                raise RuntimeError(f"wrapper exited before readiness with code {proc.returncode}")
            await asyncio.sleep(1)


def _post_json(url: str, payload: dict, timeout: float = 120.0) -> tuple[int, dict]:
    body = json.dumps(payload).encode()
    req = urllib.request.Request(
        url, data=body, method="POST",
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read().decode())
    except urllib.error.HTTPError as e:
        try:
            return e.code, json.loads(e.read().decode())
        except Exception:
            return e.code, {}


async def test_nemotron3_nano_owned_shutdown(tmp_path: Path) -> None:
    # The wrapper auto-selects the FP8 (Ada/Hopper/Ampere) or NVFP4 (Blackwell)
    # variant from the GPU's compute capability and downloads on first run
    # into the HF cache below. Cached runs reuse the weights.
    hf_root = Path("~/.cache/huggingface").expanduser()

    port = pick_free_port()
    cfg = {
        "host":                   "127.0.0.1",
        "port":                   port,
        "served_model_name":      "llm",
        "model_cache":            str(hf_root),
        "max_num_seqs":           1,
        "tensor_parallel_size":   1,
        "max_model_len":          4096,
        "gpu_memory_utilization": 0.85,
        "enforce_eager":          True,
        # docker backend: nvcc + flashinfer are pre-built in the NGC image.
        "vllm_backend":           "docker",
    }
    cfg_yaml = tmp_path / "nemotron3_nano_llm_server.yaml"
    cfg_yaml.write_text(yaml.safe_dump(cfg))

    ready_file = tmp_path / "ready"
    proc = await asyncio.create_subprocess_exec(
        sys.executable, str(_N3_DIR / "nemotron3_nano_llm_server" / "__main__.py"),
        "--config", str(cfg_yaml), "--ready-file", str(ready_file),
        env={**os.environ, "PYTHONUNBUFFERED": "1"},
    )
    try:
        await _wait_for_ready(ready_file, proc)
        payload = {
            "model":       "llm",
            "messages":    [{"role": "user", "content": "Reply with the word OK."}],
            "max_tokens":  8,
            "temperature": 0,
        }
        status, _ = await asyncio.to_thread(
            _post_json, f"http://127.0.0.1:{port}/v1/chat/completions", payload,
        )
        assert status == 200, f"first request returned HTTP {status}"
    finally:
        await stop_server(proc)
    assert port_is_free(port), f"Nemotron Nano service still listening on :{port}"


async def test_nemotron_omni_multimodal(tmp_path: Path) -> None:
    # Server auto-selects FP8/NVFP4/BF16 by compute cap; downloads on first
    # run, reuses on subsequent runs.
    hf_root = Path("~/.cache/huggingface").expanduser()

    port = pick_free_port()
    cfg = {
        "host":                   "127.0.0.1",
        "port":                   port,
        "served_model_name":      "llm",
        "model_cache":            str(hf_root),
        "max_num_seqs":           1,
        "tensor_parallel_size":   1,
        "max_model_len":          4096,
        "gpu_memory_utilization": 0.85,
        "enforce_eager":          True,
        "video_pruning_rate":     0.5,
        "video_fps":              2,
        "video_num_frames":       8,
        # NGC 26.08 includes Nemotron-3-Nano-Omni support.
        "vllm_backend":           "docker",
        "extra_pip":              [],
    }
    cfg_yaml = tmp_path / "nemotron_omni_llm_server.yaml"
    cfg_yaml.write_text(yaml.safe_dump(cfg))

    ready_file = tmp_path / "ready"
    proc = await asyncio.create_subprocess_exec(
        sys.executable, str(_OMNI_DIR / "nemotron_omni_llm_server" / "__main__.py"),
        "--config", str(cfg_yaml), "--ready-file", str(ready_file),
        env={**os.environ, "PYTHONUNBUFFERED": "1"},
    )
    try:
        await _wait_for_ready(ready_file, proc)

        png_b64 = base64.b64encode(_tiny_png_bytes(32)).decode("ascii")
        payload = {
            "model":    "llm",
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "image_url",
                     "image_url": {"url": f"data:image/png;base64,{png_b64}"}},
                    {"type": "text", "text": "Describe what you see."},
                ],
            }],
            "max_tokens":  256,
            "temperature": 0,
        }
        loop = asyncio.get_running_loop()
        status, data = await loop.run_in_executor(
            None, _post_json, f"http://127.0.0.1:{port}/v1/chat/completions", payload,
        )
        assert status == 200, f"HTTP {status}: {data!r}"
        # Omni is a reasoning variant: the answer may surface in `content`,
        # or in `reasoning` if the model is still thinking when the
        # response is returned. Either non-empty string counts as a smoke pass.
        msg = data["choices"][0]["message"]
        body = msg.get("content") or msg.get("reasoning") or ""
        assert isinstance(body, str) and body.strip(), f"empty content+reasoning: {data!r}"
    finally:
        await stop_server(proc)
    assert port_is_free(port), f"Nemotron Omni service still listening on :{port}"
