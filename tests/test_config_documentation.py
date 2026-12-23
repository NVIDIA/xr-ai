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
            for path in (sample_dir / "model-servers/yaml").glob("*.yaml")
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
        if "model_cache:" in path.read_text()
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

    worker = configs["agent-samples/simple-vlm-example/yaml/simple_vlm_example.yaml"]
    assert worker.language == "yaml"
    assert "# Frame freshness" in worker.content
    assert "frame_max_age_s: 5.0" in worker.content

    models = configs["agent-samples/simple-vlm-example/yaml/models.json"]
    assert models.language == "json"
    assert models.content == (_ROOT / models.path).read_text()
    assert '"deployment"' not in models.content

    scene = configs["agent-samples/xr-render-demo/scene/scene_service.yaml"]
    assert "lovr_bin" in scene.content

    for path in (
        "agent-samples/simple-vlm-example/yaml/device_io_hub.yaml",
        "agent-samples/xr-render-demo/yaml/device_io_hub.yaml",
    ):
        assert "# Leave both blank to generate credentials for this hub run." in configs[path].content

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


def test_config_catalog_rejects_service_link_outside_checkout(tmp_path: Path) -> None:
    service = tmp_path / "services" / "demo" / "demo_server"
    service.mkdir(parents=True)
    outside = tmp_path / "outside.yaml"
    outside.write_text("model_cache: outside\n", encoding="utf-8")
    service.joinpath("default.yaml").symlink_to(outside)

    with pytest.raises(ValueError, match="escapes the services directory"):
        load_config_catalog(tmp_path)


def test_packaged_model_defaults_document_each_option() -> None:
    for config in load_config_catalog(_ROOT):
        if config.sample != "Model-server defaults" or config.path.name != "default.yaml":
            continue
        lines = config.content.splitlines()
        for key, value in yaml.compose(config.content).value:
            line = key.start_mark.line
            has_preceding_comment = line > 0 and lines[line - 1].startswith("# ")
            has_inline_comment = (
                value.end_mark.line == line
                and lines[line][value.end_mark.column:].lstrip().startswith("# ")
            )
            assert has_preceding_comment or has_inline_comment, f"{config.path}: document {key.value}"
