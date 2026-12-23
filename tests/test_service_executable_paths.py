# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Built-in service paths are anchored to their package, independent of PATH."""

import os
import shutil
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
