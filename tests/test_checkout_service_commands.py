# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise checkout service commands without GPU dependencies."""

from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import sys
import time
import tomllib
from pathlib import Path
from zipfile import ZipFile

import pytest

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="checkout service commands require Linux")

_REPO = Path(__file__).resolve().parents[1]
_CONSOLE = r"""
import argparse
import json
import os
import signal
import sys
from pathlib import Path

def run():
    parser = argparse.ArgumentParser()
    parser.add_argument("--label")
    parser.add_argument("--empty")
    parser.add_argument("--ready-file", type=Path)
    parser.add_argument("--wait", action="store_true")
    args = parser.parse_args()
    if args.wait:
        signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    print(json.dumps({
        "label": args.label,
        "empty": args.empty,
        "cwd": os.getcwd(),
        "venv": os.environ.get("VIRTUAL_ENV"),
        "pythonpath": os.environ.get("PYTHONPATH"),
        "prefix": sys.prefix,
        "pid": os.getpid(),
    }), flush=True)
    if args.ready_file:
        args.ready_file.touch()
    while args.wait:
        signal.pause()
    return 7
"""


@pytest.fixture
def checkout(tmp_path, monkeypatch):
    repo = tmp_path / "checkout with spaces"
    repo.mkdir()
    (repo / "services").mkdir()
    shutil.copy2(_REPO / "services/launch_service.py", repo / "services/launch_service.py")

    relative = Path("services/stt-server/bin/stt_server")
    wrapper = repo / relative
    wrapper.parent.mkdir(parents=True)
    shutil.copy2(_REPO / relative, wrapper)
    (wrapper.parent.parent / "pyproject.toml").touch()
    monkeypatch.setenv("UV_PROJECT_ENVIRONMENT", str(tmp_path / "foreign"))
    monkeypatch.setenv("VIRTUAL_ENV", str(tmp_path / "active"))
    monkeypatch.setenv("PYTHONHOME", str(tmp_path / "foreign-python-home"))
    monkeypatch.setenv("PYTHONPATH", str(tmp_path / "foreign-python-path"))
    monkeypatch.setenv("UV_WORKING_DIR", str(tmp_path / "wrong-directory"))
    return repo, wrapper


def _offline_project(project: Path) -> None:
    dist_info = "checkout_model-1.0.dist-info"
    files = {
        "checkout_model.py": _CONSOLE,
        f"{dist_info}/METADATA": "Metadata-Version: 2.1\nName: checkout-model\nVersion: 1.0\n",
        f"{dist_info}/WHEEL": "Wheel-Version: 1.0\nRoot-Is-Purelib: true\nTag: py3-none-any\n",
        f"{dist_info}/entry_points.txt": "[console_scripts]\nstt_server = checkout_model:run\n",
    }
    wheel = project / "checkout_model-1.0-py3-none-any.whl"
    _write_wheel(wheel, dist_info, files)
    (project / "pyproject.toml").write_text(
        '[project]\nname = "service-fixture"\nversion = "1.0"\n'
        'requires-python = ">=3.11"\ndependencies = ["checkout-model"]\n'
        f'[tool.uv.sources]\ncheckout-model = {{ path = "{wheel.name}" }}\n'
    )

    _lock_project(project)


def _lock_project(project: Path) -> None:
    env = {key: value for key, value in os.environ.items()
           if key not in {"UV_WORKING_DIR", "UV_PROJECT_ENVIRONMENT", "PYTHONHOME", "PYTHONPATH", "VIRTUAL_ENV"}}
    subprocess.run(["uv", "lock", "--project", project], env=env, check=True, capture_output=True)


def _write_wheel(wheel: Path, dist_info: str, files: dict[str, str]) -> None:
    record = f"{dist_info}/RECORD"
    with ZipFile(wheel, "w") as archive:
        for path, contents in files.items():
            archive.writestr(path, contents)
        archive.writestr(record, "".join(f"{path},,\n" for path in (*files, record)))


def _until_exists(path: Path, process: subprocess.Popen) -> None:
    deadline = time.monotonic() + 10
    while not path.exists() and time.monotonic() < deadline and process.poll() is None:
        time.sleep(0.02)
    assert path.exists(), f"{path} was never created (exit status {process.poll()})"


def _write_executable(path: Path, contents: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(contents)
    path.chmod(0o755)


def _fake_uv(tmp_path: Path, monkeypatch, body: str) -> None:
    command = tmp_path / "tools/uv"
    _write_executable(command, "#!/usr/bin/env -S python3 -I\n" + body)
    monkeypatch.setenv("PATH", os.pathsep.join(["tools", os.environ["PATH"]]))


def _service_wrappers() -> list[Path]:
    wrappers = []
    for manifest in sorted((_REPO / "services").glob("*/pyproject.toml")):
        commands = tomllib.loads(manifest.read_text())["project"].get("scripts", {})
        wrappers.extend(
            manifest.parent / "bin" / command for command in commands if command != "device_io_capture_render"
        )
    return wrappers


def test_checkout_manifest_commands_have_wrappers():
    actual = {
        path
        for manifest in (_REPO / "services").glob("*/pyproject.toml")
        for path in (manifest.parent / "bin").glob("*")
        if os.access(path, os.X_OK)
    }
    assert len(actual) == 15
    assert actual == set(_service_wrappers())


@pytest.mark.parametrize("source", _service_wrappers(), ids=lambda source: source.name)
def test_service_wrapper_resolves_project_command_and_args(checkout, tmp_path, monkeypatch, source):
    assert source.is_file() and not source.is_symlink()
    assert source.stat().st_mode & 0o111 == 0o111
    subprocess.run(["sh", "-n", source], check=True)
    repo, _ = checkout
    wrapper = repo / source.relative_to(_REPO)
    wrapper.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, wrapper)
    (wrapper.parent.parent / "pyproject.toml").touch()
    project = wrapper.parent.parent
    executable = project / ".venv/bin" / wrapper.name
    _write_executable(executable, "#!/usr/bin/env -S python3 -I\n" + """
import json
import os
import sys

print(json.dumps({
    "command": sys.argv[0],
    "args": sys.argv[1:],
    "cwd": os.getcwd(),
    "venv": os.environ["VIRTUAL_ENV"],
}))
""")
    _fake_uv(tmp_path, monkeypatch, f"""
import os
import sys
assert os.getcwd() == {str(project)!r}
assert os.environ["UV_PROJECT_ENVIRONMENT"] == {str(project / ".venv")!r}
assert sys.argv[1:] == [
    "sync", "--locked", "--inexact", "--project", {str(project)!r},
]
""")
    args = ["--label", "spaces; ${LITERAL}", "--empty", "", "--ready-file", "one marker"]
    result = subprocess.run([wrapper, *args], cwd=tmp_path, capture_output=True, text=True, timeout=10)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == {
        "command": str(executable),
        "args": args,
        "cwd": str(tmp_path),
        "venv": str(project / ".venv"),
    }


@pytest.fixture
def offline_uv(tmp_path, monkeypatch):
    if shutil.which("uv") is None:
        pytest.skip("requires uv")
    monkeypatch.setenv("UV_OFFLINE", "1")
    monkeypatch.setenv("UV_CACHE_DIR", str(tmp_path / "empty-cache"))
    monkeypatch.setenv("UV_PYTHON", sys.executable)
    monkeypatch.setenv("UV_PYTHON_DOWNLOADS", "never")


def test_checkout_service_fresh_uv_env_and_exec(checkout, tmp_path, monkeypatch, offline_uv):
    repo, wrapper = checkout
    project = wrapper.parent.parent
    _offline_project(project)
    monkeypatch.setenv("PATH", os.pathsep.join([str(wrapper.parent), os.environ["PATH"]]))
    cwd = tmp_path / "independent working directory"
    cwd.mkdir()
    venv = project / ".venv"
    assert not venv.exists()
    argv = ("stt_server", "--label", "spaces; ${LITERAL}", "--empty", "", "--ready-file", "ready")
    first = subprocess.run(argv, cwd=cwd, capture_output=True, text=True, timeout=30)
    assert first.returncode == 7, first.stderr
    state = json.loads(first.stdout)
    assert state.pop("pid") > 0
    assert state == {
        "label": "spaces; ${LITERAL}",
        "empty": "",
        "cwd": str(cwd),
        "venv": str(venv),
        "pythonpath": None,
        "prefix": str(venv),
    }
    assert (cwd / "ready").exists()
    assert not (tmp_path / "foreign").exists()
    assert not (repo / ".venv").exists()

    local_wheel = tmp_path / "local_addition-1.0-py3-none-any.whl"
    dist_info = "local_addition-1.0.dist-info"
    _write_wheel(local_wheel, dist_info, {
        "local_addition.py": "NAME = 'local addition'\n",
        f"{dist_info}/METADATA": "Metadata-Version: 2.1\nName: local-addition\nVersion: 1.0\n",
        f"{dist_info}/WHEEL": "Wheel-Version: 1.0\nRoot-Is-Purelib: true\nTag: py3-none-any\n",
    })
    install = subprocess.run(
        ["uv", "--directory", cwd, "pip", "install", "--python", venv / "bin/python", local_wheel],
        cwd=cwd, capture_output=True, text=True, timeout=30,
    )
    assert install.returncode == 0, install.stderr

    before = (venv / "pyvenv.cfg").stat().st_mtime_ns
    help_result = subprocess.run([wrapper, "--help"], cwd=cwd, capture_output=True, text=True, timeout=30)
    assert help_result.returncode == 0, help_result.stderr
    assert "usage: stt_server" in help_result.stdout
    assert (venv / "pyvenv.cfg").stat().st_mtime_ns == before
    subprocess.run(
        [venv / "bin/python", "-I", "-c", "import local_addition"],
        cwd=cwd, check=True, timeout=10,
    )

    bad = subprocess.run(
        [wrapper, "--wrong-flag", "--ready-file", "bad-ready"], cwd=cwd, capture_output=True, text=True, timeout=30,
    )
    assert bad.returncode == 2, bad.stderr
    assert not (cwd / "bad-ready").exists()

    with subprocess.Popen(
        [wrapper, "--wait", "--ready-file", "running"], cwd=cwd, stdout=subprocess.PIPE, text=True,
    ) as process:
        try:
            _until_exists(cwd / "running", process)
            assert json.loads(process.stdout.readline())["pid"] == process.pid
            process.send_signal(signal.SIGTERM)
            assert process.wait(timeout=5) == 0
        finally:
            if process.poll() is None:
                process.kill()


@pytest.mark.parametrize("state", ["missing", "stale"])
def test_checkout_service_rejects_invalid_lock_before_execution(checkout, tmp_path, offline_uv, state):
    _, wrapper = checkout
    project = wrapper.parent.parent
    _offline_project(project)
    lock = project / "uv.lock"
    before = lock.read_bytes()
    if state == "missing":
        lock.unlink()
    else:
        metadata = project / "pyproject.toml"
        metadata.write_text(metadata.read_text().replace('version = "1.0"', 'version = "2.0"'))
    result = subprocess.run(
        [wrapper, "--ready-file", str(tmp_path / "ready")], cwd=tmp_path,
        capture_output=True, text=True, timeout=10,
    )
    assert result.returncode != 0
    assert "--locked" in result.stderr
    assert not (tmp_path / "ready").exists()
    assert lock.read_bytes() == before if state == "stale" else not lock.exists()


def test_sync_error_prevents_stale_command(checkout, tmp_path, monkeypatch):
    repo, wrapper = checkout
    project = wrapper.parent.parent
    _write_executable(project / ".venv/bin/stt_server", "#!/bin/sh\nprintf 'stale service ran'\n")
    _fake_uv(tmp_path, monkeypatch, f"""
import os
import sys
assert os.getenv("VIRTUAL_ENV") is None
assert os.environ["UV_PROJECT_ENVIRONMENT"] == {str(project / ".venv")!r}
assert sys.argv[1:] == [
    "sync", "--locked", "--inexact", "--project", {str(project)!r},
]
sys.exit(19)
""")
    result = subprocess.run([wrapper], cwd=tmp_path, capture_output=True, text=True, timeout=10)
    assert result.returncode == 19, result.stderr
    assert not result.stdout
    assert "services/stt-server" in result.stderr and "19" in result.stderr


@pytest.mark.parametrize("signum", [None, signal.SIGINT, signal.SIGTERM], ids=["failed-build", "SIGINT", "SIGTERM"])
def test_unsuccessful_sync_reaps_uv_and_build_children(checkout, tmp_path, offline_uv, signum):
    _, wrapper = checkout
    project = wrapper.parent.parent
    (project / "pyproject.toml").write_text(
        '[project]\nname = "service-fixture"\nversion = "1.0"\nrequires-python = ">=3.11"\n'
        '[build-system]\nrequires = []\nbuild-backend = "backend"\nbackend-path = ["."]\n'
    )
    started = tmp_path / "build-started"
    finish = 'raise RuntimeError("intentional build failure")' if signum is None else "signal.pause()"
    worker = "import signal; signal.alarm(15); print('ready', flush=True); signal.pause()"
    (project / "backend.py").write_text(f"""
import os
import signal
import subprocess
import sys
from pathlib import Path

def get_requires_for_build_editable(config_settings=None):
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    child = subprocess.Popen(
        [sys.executable, "-c", {worker!r}], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
    )
    assert child.stdout.readline() == b"ready\\n"
    started = Path({str(started)!r})
    pending = started.with_suffix(".pending")
    pending.write_text(f"{{os.getpgrp()}} {{os.getpid()}} {{child.pid}}")
    pending.replace(started)
    {finish}
""")
    _lock_project(project)
    assert not (project / ".venv").exists()
    with subprocess.Popen(
        [wrapper], cwd=tmp_path, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    ) as process:
        try:
            _until_exists(started, process)
            owned_pids = [int(pid) for pid in started.read_text().split()]
            if signum is not None:
                process.send_signal(signum)
            stdout, stderr = process.communicate(timeout=10)
        finally:
            if process.poll() is None:
                process.terminate()
                process.wait(timeout=10)

    if signum is None:
        assert "intentional build failure" in stderr
    assert process.returncode == (1 if signum is None else 128 + signum), stderr
    assert not stdout
    for pid in owned_pids:
        with pytest.raises(ProcessLookupError):
            os.kill(pid, 0)
