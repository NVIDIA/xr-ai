# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Cache ownership belongs to packaged service configuration in every install."""

import importlib
import os
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest
import yaml
from _xr_ai_service_config import load_overlay

_ROOT = Path(__file__).resolve().parents[1]
_DEFAULTS = sorted(
    path for path in (_ROOT / "services").glob("*/*/default.yaml")
    if "model_cache" in yaml.safe_load(path.read_text())
)


@pytest.mark.parametrize("default", _DEFAULTS, ids=lambda path: path.parent.name)
@pytest.mark.parametrize("override", [None, {}, {"port": 9876}, {"model_cache": "~/weights"},
                                     {"model_cache": "../weights"}])
def test_service_cache_paths(default, override, tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    config_path = None
    if override is not None:
        config_path = tmp_path / "profiles/custom.yaml"
        config_path.parent.mkdir()
        config_path.write_text(yaml.safe_dump(override))
    config, directory = load_overlay(str(default.with_name("__main__.py")), config_path)
    cache = (directory / config["model_cache"]).resolve()
    expected = tmp_path / "home/.cache/xr-ai/models"
    if override and "model_cache" in override:
        expected = tmp_path / ("home/weights" if override["model_cache"].startswith("~") else "weights")
    assert cache == expected

    # Exercise the downstream resolvers with the loader's expanded value.
    package = default.parent.name
    monkeypatch.syspath_prepend(str(default.parents[1]))
    if package in {"clef_server", "speaker_stt"}:
        return  # Their typed/CLI resolution is exercised in test_speech_cli_config.
    if package in {"magpie_tts_server", "pocket_tts_server", "stt_server"}:
        resolver = importlib.import_module(f"{package}.__main__")._resolve_model_cache
        assert resolver(config, directory) == expected
    else:
        from xr_ai_vllm import resolve_model_cache
        assert resolve_model_cache(config, directory, default="unused") == expected


@pytest.mark.parametrize("checkout", [False, True])
def test_inherited_relative_cache_belongs_to_packaged_yaml(tmp_path, checkout):
    package = tmp_path / "service/package"
    package.mkdir(parents=True)
    if checkout:
        (package.parent / "pyproject.toml").touch()
    (package / "default.yaml").write_text("model_cache: ../packaged-weights\nport: 8100\n")
    override = tmp_path / "custom.yaml"
    override.write_text("port: 9876\n")
    config, _ = load_overlay(str(package / "__main__.py"), override)
    assert config["model_cache"] == str(package.parent / "packaged-weights")


@pytest.mark.parametrize("default", _DEFAULTS, ids=lambda path: path.parent.name)
@pytest.mark.parametrize("symlink_cache", [False, True], ids=["directory", "symlink"])
def test_installed_service_yaml_controls_cache(default, tmp_path, symlink_cache):
    # Build ordinary wheels without resolving or installing inference dependencies.
    installed = tmp_path / "installed"
    projects = [default.parents[1], _ROOT / "utils/xr-ai-service-config"]
    for project in projects:
        dist = tmp_path / project.name
        subprocess.run([sys.executable, "-m", "hatchling", "build", "-t", "wheel", "-d", str(dist)],
                       cwd=project, check=True, capture_output=True, text=True)
        wheel, = dist.glob("*.whl")
        with zipfile.ZipFile(wheel) as archive:
            archive.extractall(installed)
    home = tmp_path / "home"
    home.mkdir()
    if symlink_cache:
        storage = tmp_path / "storage"
        storage.mkdir()
        (home / ".cache").symlink_to(storage, target_is_directory=True)
    package = default.parent.name
    script = '''
import sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from _xr_ai_service_config import load_overlay
package = sys.argv[2]
module = str(Path(sys.argv[1]) / package / "__main__.py")
for override in [None, Path("empty.yaml"), Path("partial.yaml")]:
    config, _ = load_overlay(module, override, package_name=package)
    assert config["model_cache"] == str((Path.home() / ".cache/xr-ai/models").resolve())
# Prove that the installed YAML controls inheritance, not a hardcoded wheel path.
default = Path(module).with_name("default.yaml")
default.write_text(default.read_text().replace("~/.cache/xr-ai/models", "../wheel-weights"))
config, _ = load_overlay(module, Path("partial.yaml"), package_name=package)
assert config["model_cache"] == str((Path(sys.argv[1]) / "wheel-weights").resolve())
'''
    (tmp_path / "empty.yaml").write_text("{}")
    (tmp_path / "partial.yaml").write_text("port: 9876\n")
    subprocess.run([sys.executable, "-I", "-c", script, str(installed), package],
                   cwd=tmp_path, env={**os.environ, "HOME": str(home)},
                   check=True, capture_output=True, text=True)
