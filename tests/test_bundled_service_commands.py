# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Built-in service functions find the matching executable in their own bundle."""

import os
from pathlib import Path

import pytest
import xr_ai_services
from xr_ai_launcher import Process, run_stack


def test_service_functions_match_checkout_executables():
    checkout = Path(__file__).resolve().parents[1]
    expected = {path.name: path for path in (checkout / "services").glob("*/bin/*") if os.access(path, os.X_OK)}
    assert {name: getattr(xr_ai_services, name)() for name in xr_ai_services.__all__} == expected


@pytest.mark.parametrize("present", [True, False])
async def test_builtin_uses_only_its_bundle_even_with_path_decoy(tmp_path, monkeypatch, present):
    monkeypatch.setattr("xr_ai_launcher._stack.load_credentials", lambda: None)
    monkeypatch.setattr(xr_ai_services, "_services_root", lambda: tmp_path / "wheel/services")
    monkeypatch.setenv("PATH", str(tmp_path) + os.pathsep + os.defpath)
    monkeypatch.chdir(tmp_path)
    decoy = tmp_path / "device_io_hub"
    decoy.write_text("#!/bin/sh\ntouch wrong-command\nexit 88\n")
    decoy.chmod(0o755)
    command = tmp_path / "wheel/services/device-io-hub/bin/device_io_hub"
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


@pytest.mark.parametrize("cancel", [False, True])
def test_hub_setup_reaps_uv_and_never_marks_an_incomplete_runtime_ready(tmp_path, cancel):
    import shutil
    import signal
    import subprocess
    import time

    project = tmp_path / "bundle/services/device-io-hub"
    (project / "bin").mkdir(parents=True)
    (project / "wheels").mkdir()
    (project / "wheels/stub.whl").touch()
    (project / "uv.toml").touch()
    command = project / "bin/device_io_hub"
    source = xr_ai_services.device_io_hub()
    shutil.copy2(source, command)
    shutil.copy2(source.parents[2] / "launch_service.py", project.parent)
    pid_file = tmp_path / "uv.pid"
    uv = tmp_path / "uv"
    uv.write_text(
        '#!/bin/sh\necho $$ > "$PID_FILE.tmp"\nmv "$PID_FILE.tmp" "$PID_FILE"\n'
        + ("exec sleep 30\n" if cancel else "exit 17\n")
    )
    uv.chmod(0o755)
    env = {
        "PATH": str(tmp_path) + os.pathsep + os.defpath,
        "XDG_CACHE_HOME": str(tmp_path / "cache"),
        "PID_FILE": str(pid_file),
    }
    with subprocess.Popen([command, "--help"], env=env) as proc:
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
