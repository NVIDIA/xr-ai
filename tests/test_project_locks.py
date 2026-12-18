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
    path.write_text(path.read_text() + 'dependencies = ["unpublished-library-for-lock-test==0"]\n')
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    assert result.returncode != 0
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
    for project in discover_projects(root):
        if project.relative_directory.parts[:1] == ("dependency-manifest",):
            continue
        lock = tomllib.loads((project.directory / "uv.lock").read_text())
        # uv may normalize comma whitespace; the project constraint itself stays unchanged.
        assert lock["requires-python"].replace(" ", "") == project.requires_python.replace(" ", "")
