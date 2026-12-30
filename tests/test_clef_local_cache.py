# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise Clef's production load path with real Hub cache resolution."""
from __future__ import annotations

import os
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import huggingface_hub
import pytest
from _helpers_hf import block_network, cache_file, no_hub_credentials, use_hub_cache

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "services/clef-server"))

from clef_server._config import DEFAULT_MODEL, DEFAULT_REVISION, ServerConfig  # noqa: E402
from clef_server._service import ClefBackend  # noqa: E402

_LOADER = """
import os
from types import SimpleNamespace
def load_release_model(directory, *, device, dtype):
    processor = SimpleNamespace(image_processor=SimpleNamespace(
        patch_size=8, merge_size=2, size={"shortest_edge": 4096},
    ))
    return {
        "directory": directory, "device": device, "dtype": dtype,
        "kernels_cache": os.environ.get("KERNELS_CACHE"),
    }, processor
def systemone(*args, **kwargs):
    return {}
def encode_record(*args, **kwargs):
    return None
"""


def _snapshot(cache: Path, *, commit=DEFAULT_REVISION) -> Path:
    return cache_file(
        cache, DEFAULT_MODEL, "joint_schema_model.py", _LOADER,
        revision=None, commit=commit,
    ).parent


@pytest.fixture
def backend(tmp_path, monkeypatch):
    use_hub_cache(monkeypatch, tmp_path / "unused-default-cache")
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(
        bfloat16="bf16", float16="fp16", float32="fp32",
    ))
    config = ServerConfig(
        model_name=DEFAULT_MODEL,
        model_revision=DEFAULT_REVISION,
        model_cache=tmp_path / "configured-cache",
        host="127.0.0.1",
        port=8120,
        device="cpu",
        dtype="float32",
        max_length=4096,
        max_body_bytes=1_048_576,
    )
    instance = ClefBackend(config)
    previous_kernels_cache = os.environ.pop("KERNELS_CACHE", None)
    try:
        yield instance
    finally:
        # Undo changes made directly by both the backend and the test.
        if previous_kernels_cache is None:
            os.environ.pop("KERNELS_CACHE", None)
        else:
            os.environ["KERNELS_CACHE"] = previous_kernels_cache
        instance.executor.shutdown(wait=True)
        monkeypatch.delitem(sys.modules, "_clef_release_model", raising=False)


@pytest.mark.parametrize("cached,offline", [(True, False), (True, True), (False, False), (False, True)])
def test_cache_resolution_through_backend(backend, monkeypatch, tmp_path, cached, offline):
    use_hub_cache(monkeypatch, tmp_path / "unused-default-cache", offline=offline)
    directory = _snapshot(backend.config.model_cache if cached else tmp_path / "downloaded")
    if not (cached or offline):
        monkeypatch.setenv("HF_TOKEN", "test-token")
    else:
        monkeypatch.setattr(huggingface_hub, "get_token", lambda: pytest.fail("unexpected credential lookup"))
    online = Mock(return_value=str(directory))
    real_lookup = huggingface_hub.snapshot_download

    def fetch(**kwargs):
        return real_lookup(**kwargs) if kwargs.get("local_files_only") else online(**kwargs)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", fetch)
    attempts = block_network(monkeypatch)
    if offline and not cached:
        with pytest.raises(RuntimeError, match="HF_HUB_OFFLINE") as error:
            backend.load()
        message = str(error.value)
        assert DEFAULT_MODEL in message and DEFAULT_REVISION in message
        assert str(backend.config.model_cache) in message
        assert backend.model is None
    else:
        backend.load()
        assert backend.model["directory"] == directory
        assert backend.model["device"] == "cpu"
        assert backend.image_limits.pixels_per_token == 256
        assert backend.image_limits.min_image_tokens == 16
    if cached or offline:
        online.assert_not_called()
    else:
        online.assert_called_once_with(
            repo_id=DEFAULT_MODEL, revision=DEFAULT_REVISION, cache_dir=backend.config.model_cache,
        )
    assert attempts == []


def test_configured_revision_is_required(backend, monkeypatch):
    use_hub_cache(monkeypatch, backend.config.model_cache, offline=True)
    _snapshot(backend.config.model_cache, commit="a" * 40)
    attempts = block_network(monkeypatch)
    with pytest.raises(RuntimeError, match=DEFAULT_REVISION):
        backend.load()
    assert attempts == []


@pytest.mark.parametrize("explicit", [False, True])
def test_model_loader_sees_kernels_cache_environment_value(backend, monkeypatch, tmp_path, explicit):
    expected = tmp_path / "explicit-kernels" if explicit else backend.config.model_cache / "kernels"
    if explicit:
        os.environ["KERNELS_CACHE"] = str(expected)
    _snapshot(backend.config.model_cache)
    block_network(monkeypatch)
    backend.load()
    assert backend.model["kernels_cache"] == str(expected)


def test_missing_credentials_stop_before_download(backend, monkeypatch, tmp_path):
    no_hub_credentials(monkeypatch, tmp_path)
    attempts = block_network(monkeypatch)
    with pytest.raises(RuntimeError, match="HF_TOKEN"):
        backend.load()
    assert attempts == []


def test_isolated_mirror_does_not_use_home_login(backend, tmp_path, monkeypatch):
    no_hub_credentials(monkeypatch, tmp_path)
    monkeypatch.setattr(huggingface_hub.constants, "ENDPOINT", "https://mirror.invalid")
    login = tmp_path / ".cache/huggingface/token"
    login.parent.mkdir(parents=True)
    login.write_text("unrelated-login")
    attempts = block_network(monkeypatch)
    with pytest.raises(RuntimeError, match="HF_TOKEN"):
        backend.load()
    assert attempts == []
    assert "HF_TOKEN" not in os.environ
