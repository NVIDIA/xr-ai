# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Launch the real embedding server with the tea GPU profile and query its corpus.

Run on an idle supported GPU host with Docker and model-download access:
``tests/run_local_gpu_tests.sh test_gpu_embedding_server.py``.
The shared GPU fixture removes only this test session's containers and skips
when other model-server containers exist.
This checks embedding startup and retrieval, not full-stack memory coexistence.
"""

import asyncio
import os
import shutil
import sys
from pathlib import Path

import httpx
import numpy as np
import pytest
import yaml
from _helpers_model_servers import profile_names, profile_root
from rag_service import DenseIndex
from xr_ai_launcher import GPUInventoryError, detect_gpu_config
from xr_ai_models import OpenAICompatEmbedding

from _helpers import stop_server
from _helpers_subprocess import pick_free_port, port_is_free

ROOT = Path(__file__).resolve().parents[1]
_SAMPLE = ROOT / "agent-samples/tea-making-sample"
_MODEL_STACK = _SAMPLE / "model-servers"
_PROFILES = profile_root(_MODEL_STACK)
_EMBEDDING_DEFAULTS = ROOT / "services/embedding-server/embedding_server/default.yaml"

# A retrieved hit must contain both values for the requested tea, not merely share
# the document filename with a different tea's instructions.
_TEA_INSTRUCTIONS = (
    ("Black tea", "| Black tea | 96–100 °C / 205–212 °F | 3–5 minutes |"),
    ("Green tea", "| Green tea | 75–82 °C / 167–180 °F | 2–3 minutes |"),
    ("White tea", "| White tea | 77–82 °C / 170–180 °F | 2–3 minutes |"),
    ("Oolong tea", "| Oolong tea | 85–96 °C / 185–205 °F | 3–5 minutes |"),
    ("Pu-erh tea", "| Pu-erh tea | 96–100 °C / 205–212 °F | 4–5 minutes |"),
    ("Herbal infusion", "| Herbal infusion | 100 °C / 212 °F | 5–7 minutes |"),
    ("Earl Grey", "Earl Grey and breakfast black teas: 98–100 °C for 4–5 minutes."),
    ("Breakfast black tea", "Earl Grey and breakfast black teas: 98–100 °C for 4–5 minutes."),
    ("Jasmine green", "Jasmine green and genmaicha: 80–82 °C for 2–3 minutes."),
    ("Genmaicha", "Jasmine green and genmaicha: 80–82 °C for 2–3 minutes."),
    ("White peony", "White peony: about 80 °C for 3 minutes."),
    ("Moroccan mint", "Moroccan mint or chamomile: 100 °C for 5–7 minutes."),
    ("Chamomile", "Moroccan mint or chamomile: 100 °C for 5–7 minutes."),
    ("Rooibos", "Rooibos: 100 °C for 5–6 minutes."),
)


def _embedding_config(profile_path: Path) -> dict:
    defaults = yaml.safe_load(_EMBEDDING_DEFAULTS.read_text(encoding="utf-8"))
    overrides = yaml.safe_load(profile_path.read_text(encoding="utf-8"))
    return {**defaults, **overrides["embedding_server"]}


@pytest.mark.parametrize("profile", profile_names(_MODEL_STACK))
def test_embedding_profile_preserves_resource_overrides(profile):
    path = _PROFILES / f"{profile}.yaml"
    config = yaml.safe_load(path.read_text())["embedding_server"]
    assert config["gpu_memory_utilization"] > 0
    assert "model" not in config
    assert "port" not in config
    assert "vllm_backend" not in config
    assert _embedding_config(path)["vllm_backend"] == "docker"


def test_embedding_config_ignores_unrelated_services(tmp_path):
    profile = tmp_path / "profile.yaml"
    profile_yaml = "embedding_server:\n  gpu_memory_utilization: 0.11\n"
    profile.write_text(profile_yaml, encoding="utf-8")
    config = _embedding_config(profile)

    profile.write_text(profile_yaml + "other-service: {}\n", encoding="utf-8")
    extended_config = _embedding_config(profile)
    defaults = yaml.safe_load(_EMBEDDING_DEFAULTS.read_text(encoding="utf-8"))
    assert extended_config["gpu_memory_utilization"] == 0.11
    assert extended_config["model"] == defaults["model"]
    assert extended_config == config


@pytest.mark.asyncio
@pytest.mark.gpu
async def test_tea_embedding_startup_and_retrieval(tmp_path):
    if shutil.which("docker") is None:
        pytest.skip("Docker not on PATH")
    try:
        profile = detect_gpu_config()
    except GPUInventoryError as exc:
        pytest.skip(str(exc))
    config = _embedding_config(_PROFILES / f"{profile}.yaml")
    port = pick_free_port()
    config.update(
        host="127.0.0.1", port=port, vllm_backend="docker",
        served_model_name="embed",
        # Docker-created cache files must stay outside checkout's cleanup path.
        model_cache=str(Path(os.environ.get("HF_HOME", "~/.cache/huggingface")).expanduser()),
    )
    config_path = tmp_path / "embedding.yaml"
    config_path.write_text(yaml.safe_dump(config))
    ready_file = tmp_path / "ready"
    rag = yaml.safe_load((_SAMPLE / "yaml/rag_service.yaml").read_text())

    process = await asyncio.create_subprocess_exec(
        # The Docker wrapper needs only dependencies already in the test
        # environment; inference runs in the container, not a host vLLM install.
        sys.executable, str(ROOT / "services/embedding-server/embedding_server/__main__.py"),
        "--config", str(config_path), "--ready-file", str(ready_file),
    )
    try:
        async with asyncio.timeout(1800):
            while not ready_file.exists():
                assert process.returncode is None, f"embedding launcher exited: {process.returncode}"
                await asyncio.sleep(1)
        async with OpenAICompatEmbedding(
            f"http://127.0.0.1:{port}", config["served_model_name"],
        ) as embedder:
            assert await embedder.health()
            async with httpx.AsyncClient(trust_env=False) as metadata_client:
                metadata = await metadata_client.get(f"http://127.0.0.1:{port}/v1/models")
                metadata.raise_for_status()
            served = [row for row in metadata.json()["data"] if row["id"] == config["served_model_name"]]
            assert len(served) == 1 and "Nemotron-3-Embed-1B-BF16" in served[0]["root"]
            vectors = np.asarray(await embedder.embed(["query: How long should green tea steep?"]))
            assert vectors.shape == (1, 2048)
            assert np.isfinite(vectors).all()
            assert np.linalg.norm(vectors) > 0
            index = await DenseIndex.build(
                (_SAMPLE / "yaml" / rag["documents_dir"]).resolve(), embedder,
                cache_dir=tmp_path / "cache", embedding_dim=rag["embedding_dim"],
                chunk_size=rag["chunk_size"], overlap=rag["overlap"],
                batch_size=rag["batch_size"], min_score=rag["min_score"],
            )
            assert index.vectors.shape[1] == 2048
            for tea, instructions in _TEA_INSTRUCTIONS:
                query = f"{tea} water temperature steep time"
                matches = await index.retrieve(query, top_k=2)
                assert any(
                    match["source"] == "tea-brewing.md" and instructions in match["text"]
                    for match in matches
                ), f"Missing brewing instructions for {tea!r}: {matches}"
                print(f"Tea {tea!r}: instructions found in top 2; top_score={matches[0]['score']:.6f}")
            for query, source in (
                ("How long should green tea steep and how hot should its water be?", "tea-brewing.md"),
                ("How do I safely handle hot water and avoid steam burns?", "hot-water-safety.md"),
            ):
                matches = await index.retrieve(query, top_k=1)
                assert matches, f"No result above min_score={rag['min_score']} for {query!r}"
                assert matches[0]["source"] == source, matches
                print(f"Retrieval {query!r}: {matches[0]['source']} score={matches[0]['score']:.6f}")
            query = "How do I configure BGP route advertisements between autonomous systems?"
            # Record the unfiltered score as well, so a failure can be diagnosed
            # without changing the threshold or rerunning a model load.
            vector = np.asarray((await embedder.embed(["query: " + query]))[0])
            scores = index.vectors @ (vector / np.linalg.norm(vector))
            print(f"Off-topic {query!r}: max_score={scores.max():.6f}; min_score={rag['min_score']}")
            assert await index.retrieve(query, top_k=2) == []
    finally:
        await stop_server(process)
    assert port_is_free(port), f"embedding service still listening on :{port}"
