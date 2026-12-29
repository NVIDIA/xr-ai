# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Built-in service functions find the matching executable in their own bundle."""

import os
import shutil
import subprocess
import sys
from pathlib import Path
from zipfile import ZipFile

import pytest
import xr_ai_services
from xr_ai_launcher import Process, run_stack


@pytest.mark.parametrize("present", [True, False])
async def test_builtin_uses_only_its_bundle_even_with_path_decoy(tmp_path, monkeypatch, present):
    monkeypatch.setattr("xr_ai_launcher._stack.load_credentials", lambda: None)
    monkeypatch.setattr(xr_ai_services, "__file__", str(tmp_path / "wheel/__init__.py"))
    monkeypatch.setenv("PATH", str(tmp_path) + os.pathsep + os.defpath)
    monkeypatch.chdir(tmp_path)
    decoy = tmp_path / "device_io_hub"
    decoy.write_text("#!/bin/sh\ntouch wrong-command\nexit 88\n")
    decoy.chmod(0o755)
    command = tmp_path / "wheel/_bundle/services/device-io-hub/bin/device_io_hub"
    if present:
        command.parent.mkdir(parents=True)
        command.write_text("""#!/bin/sh
set -eu
[ "$1" = --label ] && [ "$2" = 'space and $literal' ] || exit 2
[ "$3" = --config ] && [ "$4" = "$PWD/opaque" ] || exit 2
[ "$5" = --ready-file ] || exit 2
touch "$6"
exec sleep 10
""")
        with pytest.raises(PermissionError, match="not executable"):
            xr_ai_services.device_io_hub()
        command.chmod(0o755)
        service = Process("hub", (xr_ai_services.device_io_hub(), "--label", "space and $literal"),
                          config=tmp_path / "opaque")
        async with run_stack([service]) as result:
            assert result is None
    else:
        with pytest.raises(FileNotFoundError, match="Built-in service 'device_io_hub' is missing"):
            xr_ai_services.device_io_hub()
    assert not (tmp_path / "wrong-command").exists()


@pytest.fixture
def bundled_hub(tmp_path):
    project = tmp_path / "bundle/services/device-io-hub"
    (project / "bin").mkdir(parents=True)
    (project / "wheels").mkdir()
    (project / "uv.toml").touch()
    command = project / "bin/device_io_hub"
    source = xr_ai_services.device_io_hub()
    shutil.copy2(source, command)
    shutil.copy2(source.parents[2] / "launch_service.py", project.parent)
    return command


@pytest.mark.parametrize("cancel", [False, True])
def test_hub_setup_reaps_uv_and_never_marks_an_incomplete_runtime_ready(tmp_path, bundled_hub, cancel):
    import signal
    import time

    (bundled_hub.parents[1] / "wheels/stub.whl").touch()
    pid_file = tmp_path / "uv.pid"
    uv = tmp_path / "uv"
    uv.write_text(
        '#!/bin/sh\nif [ "$3" = python ]; then echo /usr/bin/python3; exit 0; fi\n'
        'echo $$ > "$PID_FILE.tmp"\nmv "$PID_FILE.tmp" "$PID_FILE"\n'
        + ("exec sleep 30\n" if cancel else "exit 17\n")
    )
    uv.chmod(0o755)
    env = {
        "PATH": str(tmp_path) + os.pathsep + os.defpath,
        "XDG_CACHE_HOME": str(tmp_path / "cache"),
        "PID_FILE": str(pid_file),
    }
    with subprocess.Popen([bundled_hub, "--help"], env=env) as proc:
        try:
            if cancel:
                deadline = time.monotonic() + 5
                while not pid_file.exists() and time.monotonic() < deadline:
                    time.sleep(.01)
                assert pid_file.exists()
                proc.terminate()
            assert proc.wait(timeout=10) == (128 + signal.SIGTERM if cancel else 17)
        finally:
            if proc.poll() is None:
                proc.kill()
    with pytest.raises(ProcessLookupError):
        os.kill(int(pid_file.read_text()), 0)
    assert not list((tmp_path / "cache").rglob("ready"))


@pytest.fixture
def offline_hub(tmp_path, bundled_hub):
    uv = shutil.which("uv")
    if not uv:
        pytest.skip("requires uv")
    (tmp_path / "uv").symlink_to(uv)
    (tmp_path / "python3").symlink_to(sys._base_executable)
    info = "demo-1.0.dist-info"
    files = {
        "demo.py": "import sys\ndef run(): print(sys.prefix)\n",
        f"{info}/METADATA": "Metadata-Version: 2.1\nName: demo\nVersion: 1.0\n",
        f"{info}/WHEEL": "Wheel-Version: 1.0\nRoot-Is-Purelib: true\nTag: py3-none-any\n",
        f"{info}/entry_points.txt": "[console_scripts]\ndevice_io_hub = demo:run\n",
    }
    wheel = bundled_hub.parents[1] / "wheels/demo-1.0-py3-none-any.whl"
    with ZipFile(wheel, "w") as archive:
        for path, contents in files.items():
            archive.writestr(path, contents)
        archive.writestr(f"{info}/RECORD", "".join(f"{path},,\n" for path in (*files, f"{info}/RECORD")))

    def run(**overrides):
        env = {
            "PATH": str(tmp_path) + os.pathsep + os.defpath,
            "XDG_CACHE_HOME": str(tmp_path / "cache"),
            "UV_OFFLINE": "1",
            "UV_PYTHON_INSTALL_DIR": str(tmp_path / "managed"),
        }
        return Path(subprocess.check_output([bundled_hub], env=env | overrides, timeout=15, text=True).strip())

    return run


def test_bundled_runtime_reuses_then_repairs_missing_command(offline_hub):
    runtime = offline_hub()
    sentinel = runtime / "warm"
    sentinel.touch()
    assert offline_hub() == runtime
    assert sentinel.exists()
    (runtime / "bin/device_io_hub").unlink()
    assert offline_hub() == runtime
    assert not sentinel.exists()
    assert (runtime.parent / "ready").is_file()


def test_bundled_runtime_tracks_implicit_and_explicit_python(tmp_path, offline_hub):
    initial = Path(sys._base_executable).resolve()
    for minor in range(11, 15):
        alternate = shutil.which(f"python3.{minor}")
        if alternate and minor != sys.version_info.minor:
            break
    else:
        pytest.skip("requires a second supported Python interpreter")
    first = offline_hub()
    assert (first / "bin/python").resolve() == initial
    (tmp_path / "python3").unlink()
    (tmp_path / "python3").symlink_to(alternate)
    second = offline_hub()
    assert second != first
    assert (second / "bin/python").resolve() == Path(alternate).resolve()
    pinned = offline_hub(UV_PYTHON=str(initial))
    assert (pinned / "bin/python").resolve() == initial
