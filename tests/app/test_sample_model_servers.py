# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The model-server launchers of the app-sample groups (``app-samples/<group>/model-servers``).

``run_model_stack`` resolves ``services/`` from ``base.parents[2]`` and needs each placement file to name exactly the
services it starts; nothing else runs the launchers in tests, so these checks read what they would load. A group stands
on its own: its placement files name exactly the services its samples ask for, upstream's launcher accepts them for
every GPU profile, and no check compares them with another group or with the agent samples.
"""

from __future__ import annotations

import importlib.util
import json
import re
from pathlib import Path
from urllib.parse import urlsplit

import pytest
import yaml
from xr_ai_model_server_stack import _stack

REPO = Path(__file__).resolve().parents[2]
SAMPLES = REPO / "app-samples"
# The profile names upstream's GPU detection selects (xr_ai_launcher.detect_gpu_config).
GPU_PROFILES = {"dual_48G_ada", "blackwell_96G", "spark_128G"}
LOCAL_HOSTS = {"localhost", "127.0.0.1"}
# A group's launcher has its placement files beside it (yaml/); a sample not grouped yet has its own launcher.
GROUP_LAUNCHERS = sorted(p for p in SAMPLES.glob("*/model-servers/main.py") if (p.parent / "yaml").is_dir())


def _launcher(path: Path):
    spec = importlib.util.spec_from_file_location(f"app_samples_model_servers_{path.parents[1].name}", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _body(path: Path) -> dict:
    data = yaml.safe_load(path.read_text())
    assert isinstance(data, dict), path
    return data


def _samples(group: Path) -> list[Path]:
    return sorted(p.parent for p in group.glob("*/app.py"))


def _ports_asked(sample: Path) -> set[int]:
    """The local ports a sample's config sends requests to: its models' endpoints, speaker ASR among them."""
    config = _body(sample / "app.yaml")
    urls = [
        entry["endpoint"]["base_url"]
        for entry in json.loads((sample / config["profile"]).read_text())["models"].values()
        if "base_url" in entry.get("endpoint", {})
    ]
    return {urlsplit(url).port for url in urls if urlsplit(url).hostname in LOCAL_HOSTS}


def _ports_provided(launcher, profile: str) -> dict[int, str]:
    """Port to service, as upstream's launcher composes the group's services for ``profile``."""
    configs = _stack._configs(launcher._BASE, launcher._SERVICES, profile)
    return {config["port"]: service for service, config in configs.items()}


def test_there_is_a_group() -> None:
    assert GROUP_LAUNCHERS


@pytest.mark.parametrize("path", GROUP_LAUNCHERS, ids=lambda p: p.parents[1].name)
def test_a_group_launcher_starts_exactly_the_services_of_its_placement_files(path: Path) -> None:
    launcher = _launcher(path)
    base = launcher._BASE
    assert base == path.parent and base.parents[2] == REPO  # where run_model_stack finds services/
    placements = {p.stem: p for p in (base / "yaml").glob("*.yaml")}
    assert set(placements) == GPU_PROFILES
    for placement in placements.values():
        assert list(_body(placement)) == list(launcher._SERVICES), placement  # exactly, in launch order


@pytest.mark.parametrize("path", GROUP_LAUNCHERS, ids=lambda p: p.parents[1].name)
def test_a_groups_samples_use_the_group_launcher_only(path: Path) -> None:
    group = path.parents[1]
    agent_servers = re.compile(r"agent-samples\W+[\w-]+\W+model-servers")
    for sample in _samples(group):
        assert not (sample / "model-servers").exists(), sample
    for file in group.rglob("*"):
        if file.suffix in {".py", ".md", ".toml", ".yaml", ".json"} and not {".venv", "__pycache__"} & set(file.parts):
            assert not agent_servers.search(file.read_text(errors="replace")), file


@pytest.mark.parametrize("path", GROUP_LAUNCHERS, ids=lambda p: p.parents[1].name)
def test_upstreams_launcher_accepts_a_groups_placement_files_for_every_gpu_profile(path: Path) -> None:
    launcher = _launcher(path)
    for profile in GPU_PROFILES:
        assert set(_ports_provided(launcher, profile).values()) == set(launcher._SERVICES), profile


@pytest.mark.parametrize("path", GROUP_LAUNCHERS, ids=lambda p: p.parents[1].name)
def test_a_group_provides_exactly_the_services_its_samples_ask_for(path: Path) -> None:
    launcher = _launcher(path)
    samples = _samples(path.parents[1])
    assert samples
    for profile in GPU_PROFILES:
        provided = _ports_provided(launcher, profile)
        used: set[str] = set()
        for sample in samples:
            asked = _ports_asked(sample)
            assert asked, sample  # a sample with no local service needs no group
            assert asked <= set(provided), f"{sample.name} asks for ports {sorted(asked - set(provided))} ({profile})"
            used |= {provided[port] for port in asked}
        unused = sorted(set(launcher._SERVICES) - used)
        assert used == set(launcher._SERVICES), f"{profile}: no sample asks for {unused}"
