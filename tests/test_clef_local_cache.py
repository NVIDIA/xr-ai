# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise Clef's production load path with real Hub cache resolution."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import huggingface_hub
import pytest
from _helpers_hf import block_network, cache_file, use_hub_cache

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "services/clef-server"))

from clef_server._config import DEFAULT_MODEL, DEFAULT_REVISION, ServerConfig  # noqa: E402
from clef_server._service import ClefBackend  # noqa: E402

_LOADER = """
from types import SimpleNamespace
def load_release_model(directory, *, device, dtype):
    processor = SimpleNamespace(image_processor=SimpleNamespace(
        patch_size=8, merge_size=2, size={"shortest_edge": 4096},
    ))
    return {"directory": directory, "device": device, "dtype": dtype}, processor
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
    monkeypatch.delenv("KERNELS_CACHE", raising=False)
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
    yield instance
    instance.executor.shutdown(wait=True)
    monkeypatch.delitem(sys.modules, "_clef_release_model", raising=False)


@pytest.mark.parametrize("cached,offline", [(True, False), (True, True), (False, False), (False, True)])
def test_cache_resolution_through_backend(backend, monkeypatch, tmp_path, cached, offline):
    use_hub_cache(monkeypatch, tmp_path / "unused-default-cache", offline=offline)
    directory = _snapshot(backend.config.model_cache if cached else tmp_path / "downloaded")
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
def test_model_loader_writes_kernel_artifacts_to_owned_cache(backend, monkeypatch, tmp_path, explicit):
    expected = tmp_path / "explicit-kernels" if explicit else backend.config.model_cache / "kernels"
    if explicit:
        monkeypatch.setenv("KERNELS_CACHE", str(expected))
    directory = _snapshot(backend.config.model_cache)
    source = directory / "joint_schema_model.py"
    loader = _LOADER.replace(
        "    processor = SimpleNamespace(",
        "    import os\n"
        "    from pathlib import Path\n"
        "    cache = Path(os.environ['KERNELS_CACHE'])\n"
        "    cache.mkdir(parents=True, exist_ok=True)\n"
        "    (cache / 'activation.bin').write_bytes(b'kernel')\n"
        "    processor = SimpleNamespace(",
    )
    source.write_text(loader)
    block_network(monkeypatch)
    backend.load()
    assert (expected / "activation.bin").read_bytes() == b"kernel"
    assert not (tmp_path / "unused-default-cache" / "activation.bin").exists()
