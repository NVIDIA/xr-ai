# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise the launcher with console scripts installed outside the checkout."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from zipfile import ZipFile

import pytest
from xr_ai_launcher import Process, run_stack

_MODEL = """
import argparse
import json
import os
import signal
import sys
from pathlib import Path


def start():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--ready-file", type=Path, required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--empty", required=True)
    args = parser.parse_args()
    assert args.config.read_bytes() == b"\\x00service-owned format"
    state = Path(os.environ["XR_AI_TEST_INSTALLED_STATE"])

    def stop(*_):
        (state / "stopped").touch()
        raise SystemExit(0)

    signal.signal(signal.SIGTERM, stop)
    signal.alarm(20)
    (state / "started.json").write_text(json.dumps({
        "label": args.label,
        "empty": args.empty,
        "config": str(args.config),
        "cwd": str(Path.cwd()),
        "module": __file__,
        "prefix": sys.prefix,
        "pythonpath": os.environ.get("PYTHONPATH"),
    }))
    args.ready_file.touch()
    while True:
        signal.pause()


def fail():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ready-file", type=Path, required=True)
    parser.parse_args()
    print("independent installed peer", flush=True)
    raise SystemExit(17)
"""


def _install_test_service(directory: Path) -> Path:
    """Install a dependency-free wheel with two console entry points."""
    dist_info = "test_model-0.1.dist-info"
    files = {
        "test_model.py": _MODEL,
        f"{dist_info}/METADATA": "Metadata-Version: 2.1\nName: test-model\nVersion: 0.1\n",
        f"{dist_info}/WHEEL": "Wheel-Version: 1.0\nRoot-Is-Purelib: true\nTag: py3-none-any\n",
        f"{dist_info}/entry_points.txt": (
            "[console_scripts]\n"
            "installed-model = test_model:start\n"
            "installed-peer = test_model:fail\n"
        ),
    }
    record = f"{dist_info}/RECORD"
    wheel = directory / "test_model-0.1-py3-none-any.whl"
    with ZipFile(wheel, "w") as archive:
        for path, contents in files.items():
            archive.writestr(path, contents)
        archive.writestr(record, "".join(f"{path},,\n" for path in (*files, record)))
    environment = directory / "service-env"
    subprocess.run(
        [sys.executable, "-m", "venv", str(environment)],
        check=True,
        capture_output=True,
        timeout=30,
    )
    subprocess.run(
        [
            str(environment / "bin" / "python"), "-m", "pip", "--isolated", "install",
            "--no-index", "--no-deps", "--no-cache-dir", str(wheel),
        ],
        check=True,
        capture_output=True,
        timeout=15,
    )
    return environment


@pytest.fixture(autouse=True)
def no_saved_credentials(monkeypatch):
    monkeypatch.setattr("xr_ai_launcher._stack.load_credentials", lambda: None)


@pytest.mark.integration
async def test_installed_commands_use_the_stack_protocol(tmp_path, monkeypatch, capsys):
    environment = _install_test_service(tmp_path)
    working_dir = tmp_path / "working-dir"
    working_dir.mkdir()
    profile = tmp_path / "profile"
    profile.mkdir()
    config = profile / "model settings.data"
    config.write_bytes(b"\x00service-owned format")
    monkeypatch.chdir(working_dir)
    decoy = working_dir / "installed-model"
    decoy.write_text("#!/bin/sh\nexit 99\n")
    decoy.chmod(0o755)
    monkeypatch.setenv("PATH", os.pathsep.join((str(working_dir), str(environment / "bin"))))
    monkeypatch.setenv("VIRTUAL_ENV", sys.prefix)
    monkeypatch.setenv("XR_AI_TEST_INSTALLED_STATE", str(tmp_path))
    monkeypatch.delenv("PYTHONPATH", raising=False)
    assert shutil.which("uv") is None

    label = "argument with spaces; ${LITERAL}"
    with pytest.raises(subprocess.CalledProcessError) as result:
        async with run_stack([
            Process(
                "model", (environment / "bin/installed-model", "--label", label, "--empty", ""),
                config=config,
            ),
            Process("peer", environment / "bin/installed-peer"),
        ]):
            pytest.fail("failed service reached app")

    assert result.value.returncode == 17
    state = json.loads((tmp_path / "started.json").read_text())
    assert state["label"] == label
    assert state["empty"] == ""
    assert state["config"] == str(config)
    assert state["cwd"] == str(working_dir)
    assert Path(state["module"]).is_relative_to(environment)
    assert state["prefix"] == str(environment)
    assert state["pythonpath"] is None
    assert (tmp_path / "stopped").exists()
    captured = capsys.readouterr()
    assert "[peer] independent installed peer" in captured.out
    assert "Process failure: peer (readiness)" in captured.err
    assert f"Command: {environment / 'bin/installed-peer'} --ready-file " in captured.err
    assert "Project:" not in captured.err


@pytest.mark.parametrize(("command", "error", "diagnostic"), [
    ("", ValueError, "absolute path"),
    ((), ValueError, "absolute executable path"),
    (("",), ValueError, "absolute path"),
    (("python", "--version"), ValueError, "absolute path"),
    (Path("relative/program"), ValueError, "absolute path"),
    (("/program", "\0"), ValueError, "NUL characters"),
    ("/pro\0gram", ValueError, "NUL characters"),
    (("/program", 1), TypeError, "string arguments"),
    (("/program", Path("argument")), TypeError, "string arguments"),
    (["/program"], TypeError, "str or Path executable"),
])
def test_invalid_installed_command_errors_before_spawn(command, error, diagnostic):
    with pytest.raises(error, match=f"service: command.*{diagnostic}"):
        Process("service", command)


def test_command_is_not_resolved_on_path(monkeypatch):
    executable = Path(sys.executable)
    monkeypatch.setenv("PATH", str(executable.parent))
    assert shutil.which(executable.name) == str(executable)
    with pytest.raises(ValueError, match="command executable must be an absolute path"):
        Process("service", executable.name)


async def test_missing_installed_command_reports_spawn_error(tmp_path, capsys):
    missing = str(tmp_path / "missing-model")
    with pytest.raises(FileNotFoundError):
        async with run_stack([Process("model", missing)], tmp_path):
            pytest.fail("invalid stack entered")
    captured = capsys.readouterr()
    assert "Process failure: model (spawn)" in captured.err
    assert f"Command: {missing} --ready-file " in captured.err
    assert "Project:" not in captured.err


async def test_relative_config_needs_explicit_directory():
    with pytest.raises(ValueError, match="relative configuration requires an explicit base"):
        async with run_stack([Process("model", sys.executable, config="service.yaml")]):
            pytest.fail("invalid stack entered")
