# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Built-in service paths are anchored to their package, independent of PATH."""

import json
import os
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest
import xr_ai_services

_REPO = Path(__file__).resolve().parents[1]
_COMMANDS = {path.name: path for path in (_REPO / "services").glob("*/bin/*") if path.is_file()}


def test_named_paths_match_service_declarations_outside_checkout(tmp_path, monkeypatch):
    assert len(_COMMANDS) == 15
    assert set(xr_ai_services.__all__) == set(_COMMANDS)
    # Check that the files used as inventory are actual native service commands.
    for name, command in _COMMANDS.items():
        metadata = tomllib.loads((command.parents[1] / "pyproject.toml").read_text())
        assert name in metadata["project"]["scripts"]
        assert os.access(command, os.X_OK)
        decoy = tmp_path / name
        decoy.write_text("#!/bin/sh\nexit 99\n")
        decoy.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path) + os.pathsep + os.defpath)
    monkeypatch.chdir(tmp_path)
    assert shutil.which("device_io_hub") == str(tmp_path / "device_io_hub")
    for name, command in _COMMANDS.items():
        result = getattr(xr_ai_services, name)()
        assert isinstance(result, Path)
        assert result.is_absolute()
        assert result == command


@pytest.fixture(params=["checkout", "bundle"])
def services_root(request, tmp_path, monkeypatch):
    if request.param == "checkout":
        project = tmp_path / "checkout with spaces/services/xr-ai-services"
        project.mkdir(parents=True)
        (project / "pyproject.toml").touch()
        package = project / "xr_ai_services"
        services = project.parent
    else:
        package = tmp_path / "site-packages/xr_ai_services"
        services = package / "_bundle/services"
    monkeypatch.setattr(xr_ai_services, "__file__", str(package / "__init__.py"))
    monkeypatch.chdir(tmp_path)
    return services


@pytest.mark.parametrize("name", sorted(_COMMANDS))
def test_relocated_layout_and_unavailable_commands(services_root, name, tmp_path, monkeypatch):
    command = services_root / _COMMANDS[name].relative_to(_REPO / "services")
    lookup = getattr(xr_ai_services, name)
    decoy = tmp_path / name
    decoy.write_text("#!/bin/sh\nexit 99\n")
    decoy.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path) + os.pathsep + os.defpath)
    assert shutil.which(name) == str(decoy)
    with pytest.raises(FileNotFoundError, match=f"Built-in service '{name}' is missing") as error:
        lookup()
    assert str(command) in str(error.value)
    assert "Install a bundle containing the service" in str(error.value)

    command.mkdir(parents=True)
    with pytest.raises(FileNotFoundError):
        lookup()
    command.rmdir()
    command.write_text("#!/bin/sh\nexit 0\n")
    command.chmod(0o644)
    with pytest.raises(PermissionError, match="Service command is not executable") as error:
        lookup()
    assert str(command) in str(error.value)
    command.chmod(0o755)
    assert lookup() == command


def test_ordinary_wheel_outside_checkout(tmp_path):
    dist = tmp_path / "dist"
    outside = tmp_path / "outside checkout"
    outside.mkdir()
    environment = tmp_path / "installed environment"
    python = environment / ("Scripts/python.exe" if os.name == "nt" else "bin/python")

    def run(*args, cwd=outside):
        result = subprocess.run(args, cwd=cwd, capture_output=True, text=True, timeout=60)
        assert result.returncode == 0, result.stdout + result.stderr

    run(sys.executable, "-I", "-m", "hatchling", "build", "-t", "wheel", "-d", str(dist),
        cwd=_REPO / "services/xr-ai-services")
    wheel, = dist.glob("*.whl")
    run(sys.executable, "-I", "-m", "venv", str(environment))
    run(str(python), "-I", "-m", "pip", "--isolated", "install", "--no-index", "--no-deps",
        "--disable-pip-version-check", str(wheel))
    expected = {name: str(path.relative_to(_REPO / "services")) for name, path in _COMMANDS.items()}
    assert len(expected) == 15
    run(str(python), "-I", "-c", r"""
import importlib.metadata
import json
import os
import shutil
import sys
from pathlib import Path

import xr_ai_services

package = Path(xr_ai_services.__file__).resolve().parent
assert package.is_relative_to(Path(sys.prefix).resolve()), package
assert not importlib.metadata.requires("xr-ai-services")
expected = json.loads(sys.argv[1])
assert set(xr_ai_services.__all__) == set(expected)
assert not (package / "_bundle").exists()

# PATH decoys must not hide absent payloads in the installed ordinary wheel.
decoys = Path.cwd() / "decoys"
decoys.mkdir()
for name in expected:
    command = decoys / name
    command.write_text("#!/bin/sh\nexit 99\n")
    command.chmod(0o755)
os.environ["PATH"] = str(decoys) + os.pathsep + os.defpath
for name, relative in expected.items():
    assert shutil.which(name) == str(decoys / name)
    try:
        getattr(xr_ai_services, name)()
    except FileNotFoundError as error:
        assert f"Built-in service '{name}' is missing" in str(error), error
        assert str(package / "_bundle/services" / relative) in str(error), error
        assert "Install a bundle containing the service" in str(error), error
    else:
        raise AssertionError(f"{name} did not reject an unavailable payload")
""", json.dumps(expected))
