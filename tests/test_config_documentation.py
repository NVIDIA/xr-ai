# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for generated sample configuration discovery."""

from __future__ import annotations

from pathlib import Path
from runpy import run_path

import pytest
import yaml

_ROOT = Path(__file__).resolve().parents[1]
_CONFIG_REFERENCE = run_path(str(_ROOT / "docs" / "source" / "_config_reference.py"))
load_config_catalog = _CONFIG_REFERENCE["load_config_catalog"]


def test_config_catalog_covers_every_top_level_sample() -> None:
    configs = load_config_catalog(_ROOT)
    project_paths = [
        path
        for category in ("agent-samples", "model-server-samples")
        for path in (_ROOT / category).glob("*/pyproject.toml")
    ]
    assert len({config.path for config in configs}) == len(configs)
    assert [config.path for config in configs] == sorted(config.path for config in configs)

    expected: set[Path] = set()
    for project_path in project_paths:
        sample_dir = project_path.parent
        expected.update(
            path.relative_to(_ROOT)
            for path in sample_dir.joinpath("yaml").rglob("*")
            if path.is_file() and path.suffix in {".json", ".yaml", ".yml"}
        )
        expected.update(
            path.relative_to(_ROOT)
            for path in (sample_dir / "model-servers").glob("yaml/**/*.yaml")
        )
        for capability_project in sample_dir.glob("*/pyproject.toml"):
            expected.update(
                path.relative_to(_ROOT)
                for path in capability_project.parent.iterdir()
                if path.is_file() and path.suffix in {".json", ".yaml", ".yml"}
            )

    expected.update(
        path.relative_to(_ROOT)
        for path in (_ROOT / "services").glob("*/*/default.yaml")
        if "model_cache" in yaml.safe_load(path.read_text(encoding="utf-8"))
    )
    assert {config.path for config in configs} == expected
    # A sample whose service owns its configuration has nothing to catalog.
    projects = {
        path.parent.name
        for path in project_paths
        if any(config.is_relative_to(path.parent.relative_to(_ROOT)) for config in expected)
    }
    assert {config.sample for config in configs} == projects | {"Model-server defaults"}


def test_config_catalog_preserves_source_and_language() -> None:
    configs = {config.path.as_posix(): config for config in load_config_catalog(_ROOT)}

    app = configs["agent-samples/simple-vlm-example/yaml/simple_vlm_example.yaml"]
    assert app.language == "yaml"

    models = configs["agent-samples/simple-vlm-example/yaml/models.json"]
    assert models.language == "json"
    assert '"deployment"' not in models.content

    scene = configs["agent-samples/xr-render-demo/scene/scene_service.yaml"]
    assert "lovr_bin" in scene.content

    for config in configs.values():
        assert config.content == (_ROOT / config.path).read_text(encoding="utf-8")


@pytest.mark.parametrize("category", ["agent-samples", "model-server-samples"])
def test_config_catalog_rejects_symbolic_links(tmp_path: Path, category: str) -> None:
    sample = tmp_path / category / "demo"
    yaml_dir = sample / "yaml"
    yaml_dir.mkdir(parents=True)
    sample.joinpath("pyproject.toml").write_text("[project]\nname = 'demo'\n")
    outside = tmp_path / "outside.yaml"
    outside.write_text("value: unsafe\n", encoding="utf-8")
    yaml_dir.joinpath("linked.yaml").symlink_to(outside)

    with pytest.raises(ValueError, match="symbolic links"):
        load_config_catalog(tmp_path)


@pytest.mark.parametrize("linked_directory", [False, True])
def test_config_catalog_rejects_service_link_outside_checkout(tmp_path: Path, linked_directory):
    service = tmp_path / "services" / "demo"
    service.mkdir(parents=True)
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "default.yaml").write_text("model_cache: outside\n", encoding="utf-8")
    package = service / "demo_server"
    if linked_directory:
        package.symlink_to(outside, target_is_directory=True)
    else:
        package.mkdir()
        (package / "default.yaml").symlink_to(outside / "default.yaml")

    with pytest.raises(ValueError, match="escapes the services directory"):
        load_config_catalog(tmp_path)
