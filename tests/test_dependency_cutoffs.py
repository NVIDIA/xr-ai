# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Independent projects retain the root qualification policy and local settings."""

from __future__ import annotations

import importlib.util
import sys
import tomllib
from pathlib import Path

import pytest

_SCRIPTS = Path(__file__).resolve().parents[1] / ".github" / "scripts"
_SPEC = importlib.util.spec_from_file_location("sync_dependency_cutoffs", _SCRIPTS / "sync_dependency_cutoffs.py")
assert _SPEC is not None and _SPEC.loader is not None
cutoffs = importlib.util.module_from_spec(_SPEC)
sys.path.insert(0, str(_SCRIPTS))
try:
    _SPEC.loader.exec_module(cutoffs)
finally:
    sys.path.pop(0)

_POLICY = {
    "exclude-newer": "2026-10-22T21:39:43Z",
    "exclude-newer-package": {"pydantic": "2026-11-19T12:57:40Z"},
}
_PROJECT = '''[project]
name = "example"
version = "0.1.0"
requires-python = ">=3.11"
'''


def _repository(root: Path) -> Path:
    (root / "uv.toml").write_text(
        'exclude-newer = "2026-10-22T21:39:43Z"\n'
        '[exclude-newer-package]\npydantic = "2026-11-19T12:57:40Z"\n'
    )
    directory = root / "services" / "example"
    directory.mkdir(parents=True)
    path = directory / "pyproject.toml"
    path.write_text(_PROJECT)
    return path


@pytest.mark.parametrize("settings", [
    "",
    '[tool.uv.sources]\nexternal = { git = "https://example.com/external" }\n',
    '[tool.uv] # Linux service\nenvironments = ["sys_platform == \'linux\'"]\n'
    '[[tool.uv.index]]\nname = "torch"\nurl = "https://example.com/torch"\nexplicit = true\n',
])
def test_generated_policy_preserves_project_configuration(settings):
    original = _PROJECT + settings
    updated = cutoffs._updated(original, _POLICY)
    expected = tomllib.loads(original)
    expected.setdefault("tool", {}).setdefault("uv", {}).update(_POLICY)
    assert tomllib.loads(updated) == expected
    assert cutoffs._updated(updated, _POLICY) == updated


def test_refresh_replaces_policy_and_removes_obsolete_exceptions():
    original = cutoffs._updated(_PROJECT, _POLICY)
    policy = {"exclude-newer": "2026-12-01T00:00:00Z", "exclude-newer-package": {}}
    refreshed = cutoffs._updated(original, policy)
    uv = tomllib.loads(refreshed)["tool"]["uv"]
    assert uv == {"exclude-newer": policy["exclude-newer"]}
    assert "pydantic" not in refreshed


def test_check_reports_drift_without_writing_and_enrolls_new_projects(tmp_path):
    path = _repository(tmp_path)
    original = path.read_text()
    assert cutoffs._sync(tmp_path, check=True) == 1
    assert path.read_text() == original
    assert cutoffs._sync(tmp_path, check=False) == 0
    assert cutoffs._sync(tmp_path, check=True) == 0
    policy = tomllib.loads(path.read_text())["tool"]["uv"]
    assert policy == _POLICY
    new = tmp_path / "services" / "new" / "pyproject.toml"
    new.parent.mkdir()
    new.write_text(_PROJECT.replace('name = "example"', 'name = "new"'))
    assert cutoffs._sync(tmp_path, check=True) == 1
    assert cutoffs._sync(tmp_path, check=False) == 0
    assert tomllib.loads(new.read_text())["tool"]["uv"] == _POLICY


def test_application_and_manifest_projects_are_not_rewritten(tmp_path):
    _repository(tmp_path)
    paths = []
    for name in ("apps/private", "dependency-manifest"):
        path = tmp_path / name / "pyproject.toml"
        path.parent.mkdir(parents=True)
        path.write_text(_PROJECT.replace('name = "example"', f'name = "{path.parent.name}"'))
        paths.append(path)
    assert cutoffs._sync(tmp_path, check=False) == 0
    assert all("tool" not in tomllib.loads(path.read_text()) for path in paths)


def test_shadowing_uv_file_is_rejected_before_writes(tmp_path):
    path = _repository(tmp_path)
    path.with_name("uv.toml").write_text('exclude-newer = "2026-12-01T00:00:00Z"\n')
    with pytest.raises(ValueError, match="shadow"):
        cutoffs._sync(tmp_path, check=False)
    assert path.read_text() == _PROJECT


@pytest.mark.parametrize("suffix", [
    '[tool.uv]\nexclude-newer = "2026-12-01T00:00:00Z"\n',
    '[tool.uv.exclude-newer-package]\npydantic = "2026-12-01T00:00:00Z"\n',
    cutoffs._BEGIN + "\n",
    cutoffs._END + "\n" + cutoffs._BEGIN + "\n",
])
def test_conflicting_or_malformed_policy_is_rejected(suffix):
    with pytest.raises(ValueError):
        cutoffs._updated(_PROJECT + suffix, _POLICY)


def test_plain_uv_sample_command_propagates_cutoffs_to_child_service(tmp_path):
    import os
    import shutil
    import subprocess

    uv = shutil.which("uv")
    if uv is None:
        pytest.skip("uv is required to exercise project configuration discovery")
    sample = _repository(tmp_path)
    service = tmp_path / "services" / "child" / "pyproject.toml"
    service.parent.mkdir()
    service.write_text(_PROJECT.replace('name = "example"', 'name = "child"'))
    cutoffs._sync(tmp_path, check=False)
    env = dict(os.environ)
    for key in ("UV_CONFIG_FILE", "UV_EXCLUDE_NEWER", "UV_EXCLUDE_NEWER_PACKAGE", "UV_NO_CONFIG"):
        env.pop(key, None)
    env["UV_CACHE_DIR"] = str(tmp_path / "uv-cache")
    env["UV_PYTHON_DOWNLOADS"] = "never"
    command = [uv, "lock", "--project", str(service.parent), "--python", sys.executable]
    child = "import subprocess; subprocess.run(" + repr(command) + ", check=True)"
    subprocess.run(
        [uv, "run", "--python", sys.executable, "python", "-c", child],
        cwd=sample.parent, env=env, capture_output=True, text=True, check=True,
    )
    for project in (sample, service):
        lock = tomllib.loads(project.with_name("uv.lock").read_text())
        assert lock["options"] == _POLICY
