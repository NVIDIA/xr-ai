# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise committed-lock validation and locked process startup with real uv."""

from __future__ import annotations

import importlib.util
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

_SCRIPTS = Path(__file__).resolve().parents[1] / ".github" / "scripts"
_SPEC = importlib.util.spec_from_file_location("check_project_locks", _SCRIPTS / "check_project_locks.py")
assert _SPEC is not None and _SPEC.loader is not None
checker = importlib.util.module_from_spec(_SPEC)
sys.path.insert(0, str(_SCRIPTS))
try:
    _SPEC.loader.exec_module(checker)
finally:
    sys.path.pop(0)


@pytest.fixture
def project(tmp_path, monkeypatch):
    if shutil.which("uv") is None:
        pytest.skip("uv is required to exercise actual lock validation")
    monkeypatch.delenv("UV_CONFIG_FILE", raising=False)
    monkeypatch.setenv("UV_CACHE_DIR", str(tmp_path / "uv-cache"))
    monkeypatch.setenv("UV_PYTHON", sys.executable)
    monkeypatch.setenv("UV_PYTHON_DOWNLOADS", "never")
    monkeypatch.setenv("UV_OFFLINE", "1")
    directory = tmp_path / "services" / "example"
    directory.mkdir(parents=True)
    (directory / "pyproject.toml").write_text(
        '[project]\nname = "example"\nversion = "0.1.0"\nrequires-python = ">=3.11,<3.15"\n'
    )
    return tmp_path, directory


def _lock(directory):
    subprocess.run(
        ["uv", "lock", "--project", str(directory)], capture_output=True, text=True, check=True,
    )


def test_missing_and_stale_locks_fail_without_rewriting(project, monkeypatch):
    root, directory = project
    assert checker._check(root) == 1
    assert not (directory / "uv.lock").exists()
    _lock(directory)
    original = (directory / "uv.lock").read_bytes()
    monkeypatch.setenv("UV_CONFIG_FILE", str(root / "unrelated.toml"))
    assert checker._check(root) == 0
    assert (directory / "uv.lock").read_bytes() == original
    path = directory / "pyproject.toml"
    path.write_text(path.read_text().replace('version = "0.1.0"', 'version = "0.2.0"'))
    assert checker._check(root) == 1
    assert (directory / "uv.lock").read_bytes() == original


def test_locked_launch_rejects_missing_and_stale_locks_without_rewriting(project):
    _, directory = project
    command = ["uv", "run", "--locked", "--project", str(directory), "python", "-c", "print('started')"]
    missing = subprocess.run(command, capture_output=True, text=True, check=False)
    assert missing.returncode != 0
    assert "started" not in missing.stdout
    _lock(directory)
    original = (directory / "uv.lock").read_bytes()
    clean = subprocess.run(command, capture_output=True, text=True, check=True)
    assert clean.stdout.strip() == "started"
    path = directory / "pyproject.toml"
    path.write_text(path.read_text().replace('version = "0.1.0"', 'version = "0.2.0"'))
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    assert result.returncode != 0
    assert "`--locked` was provided" in result.stderr
    assert "started" not in result.stdout
    assert (directory / "uv.lock").read_bytes() == original


def test_application_and_aggregate_inventory_do_not_require_runtime_locks(project):
    root, directory = project
    _lock(directory)
    for location in ("apps/private", "dependency-manifest"):
        excluded = root / location
        excluded.mkdir(parents=True)
        (excluded / "pyproject.toml").write_text(
            f'[project]\nname = "{excluded.name}"\nrequires-python = ">=3.11"\n'
        )
    assert checker._check(root) == 0
    assert all(not (root / location / "uv.lock").exists() for location in ("apps/private", "dependency-manifest"))


def test_symlink_lock_is_rejected(project):
    root, directory = project
    _lock(directory)
    original = directory / "saved.lock"
    lock = directory / "uv.lock"
    lock.rename(original)
    lock.symlink_to(original)
    assert checker._check(root) == 1


def test_lockfiles_keep_each_projects_declared_python_range():
    import tomllib

    root = _SCRIPTS.parents[1]
    sys.path.insert(0, str(_SCRIPTS))
    try:
        from generate_dependency_map import discover_projects
    finally:
        sys.path.pop(0)
    tracked = set(subprocess.check_output(
        ["git", "ls-files", "--", "*/uv.lock"], cwd=root, text=True,
    ).splitlines())
    for project in discover_projects(root):
        if project.relative_directory.parts[:1] == (checker.MANIFEST_DIRECTORY,):
            continue
        committed = (project.relative_directory / "uv.lock").as_posix() in tracked
        assert committed == checker._owns_environment(project.relative_directory), project.relative_directory
        if not committed:
            continue
        lock = tomllib.loads((project.directory / "uv.lock").read_text())
        assert "exclude-newer" not in lock.get("options", {})
        assert "exclude-newer-package" not in lock.get("options", {})
        # uv may normalize comma whitespace; the project constraint itself stays unchanged.
        assert lock["requires-python"].replace(" ", "") == project.requires_python.replace(" ", "")


def test_metadata_hook_uses_uv_managed_python(tmp_path, monkeypatch):
    import os

    import yaml

    root = _SCRIPTS.parents[1]
    hooks = yaml.safe_load((root / ".pre-commit-config.yaml").read_text())["repos"]
    hook = next(h for repo in hooks if repo["repo"] == "local"
                for h in repo["hooks"] if h["id"] == "check-project-locks")
    assert hook["entry"] == "uv run --script .github/scripts/check_project_locks.py"
    system_bin = tmp_path / "bin"
    system_bin.mkdir()
    trap = system_bin / "python3"
    trap.write_text("#!/bin/sh\nexit 99\n")
    trap.chmod(0o755)
    monkeypatch.setenv("PATH", str(system_bin) + os.pathsep + os.environ["PATH"])
    result = subprocess.run(hook["entry"].split(), cwd=root, capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr + result.stdout


def test_consuming_process_lock_detects_shared_library_dependency_changes(project):
    root, directory = project
    library = root / "agent-sdk" / "library"
    helper = root / "agent-sdk" / "helper"
    for path, name in ((library, "local-library"), (helper, "local-helper")):
        path.mkdir(parents=True)
        (path / "pyproject.toml").write_text(
            f'[project]\nname = "{name}"\nversion = "0.1.0"\nrequires-python = ">=3.11"\n'
        )
    app = directory / "pyproject.toml"
    app.write_text(app.read_text() + 'dependencies = ["local-library"]\n[tool.uv.sources]\n'
                   'local-library = {path = "../../agent-sdk/library", editable = true}\n')
    _lock(directory)
    assert checker._check(root, resolve_libraries=True) == 0
    assert not (library / "uv.lock").exists()
    assert not (helper / "uv.lock").exists()
    original = (directory / "uv.lock").read_bytes()
    metadata = library / "pyproject.toml"
    metadata.write_text(metadata.read_text() + 'dependencies = ["local-helper"]\n[tool.uv.sources]\n'
                        'local-helper = {path = "../helper", editable = true}\n')
    assert checker._check(root) == 1
    assert (directory / "uv.lock").read_bytes() == original


def test_library_resolution_failure_is_reported_without_writing_a_lock(project):
    root, directory = project
    _lock(directory)
    library = root / "utils" / "library"
    library.mkdir(parents=True)
    (library / "pyproject.toml").write_text(
        '[project]\nname = "library"\nversion = "1"\nrequires-python = ">=3.11"\n'
        'dependencies = ["other==1", "other==2"]\n'
    )
    assert checker._check(root, resolve_libraries=True) == 1
    assert not (library / "uv.lock").exists()
