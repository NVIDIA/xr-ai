# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise the shipped model launcher with foreground service stand-ins."""

import json
import os
import signal
import subprocess
import sys
import time
from contextlib import suppress
from pathlib import Path

import pytest

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(sys.platform != "linux", reason="Linux service signals"),
]

_MODEL_LAUNCHER = (
    Path(__file__).resolve().parents[1] / "agent-samples/simple-vlm-example/model-servers/main.py"
)
_SERVICES = {
    "speaker_stt": "speaker-stt",
    "pocket_tts_server": "pocket-tts",
    "vlm_server": "vlm-server",
}

_LAUNCH_MODEL_SOURCE = """
import json
import os
import runpy
import sys
from pathlib import Path

import xr_ai_services

# Service path functions target the fixture's command tree.
root = Path(os.environ["XR_AI_TEST_SERVICE_STATE"]) / "services"
projects = {"speaker_stt": "speaker-stt", "pocket_tts_server": "pocket-tts", "vlm_server": "vlm-server"}
for command in json.loads(os.environ["XR_AI_TEST_SERVICE_ORDER"]):
    path = root / projects[command] / "bin" / command
    setattr(xr_ai_services, command, lambda path=path: path)
sys.argv = sys.argv[1:]
runpy.run_path(sys.argv[0], run_name="__main__")
"""

_SERVICE = """
import argparse
import json
import os
import signal
from pathlib import Path

import yaml

parser = argparse.ArgumentParser()
parser.add_argument("--config", type=Path, required=True)
parser.add_argument("--ready-file", type=Path, required=True)
args = parser.parse_args()

name = Path(__file__).name
state = Path(os.environ["XR_AI_TEST_SERVICE_STATE"])
services = json.loads(os.environ["XR_AI_TEST_SERVICE_ORDER"])
for dependency in services[:services.index(name)]:
    previous_ready = Path((state / f"{dependency}.ready-path").read_text())
    assert previous_ready.is_file()
assert args.config.name == f"{name}.yaml"
assert yaml.safe_load(args.config.read_text())
pid = state / f"{name}.pending"
pid.write_text(str(os.getpid()))
pid.replace(state / f"{name}.started")
(state / f"{name}.config").write_text(str(args.config))
if name == services[-1] and os.environ["XR_AI_TEST_TRIGGER"] == "startup":
    raise SystemExit(7)

def stop(*_args):
    (state / f"{name}.stopped").touch()
    raise SystemExit(0)

def fail(*_args):
    raise SystemExit(13)

signal.signal(signal.SIGTERM, stop)
signal.signal(signal.SIGUSR1, fail)
(state / f"{name}.ready-path").write_text(str(args.ready_file))
args.ready_file.touch()
while True:
    signal.pause()
"""


@pytest.mark.parametrize("trigger", ["SIGTERM", "SIGINT", "startup", "runtime"])
def test_model_stack_owns_only_its_foreground_services(tmp_path, trigger):
    for name, project in _SERVICES.items():
        command = tmp_path / "services" / project / "bin" / name
        command.parent.mkdir(parents=True)
        command.write_text(f"#!{sys.executable}\n{_SERVICE}")
        command.chmod(0o755)

    env = os.environ | {
        "HF_HUB_OFFLINE": "1",
        "HOME": str(tmp_path),
        "XR_AI_LOG_ROOT": str(tmp_path / "logs"),
        "XR_AI_TEST_SERVICE_ORDER": json.dumps(list(_SERVICES)),
        "XR_AI_TEST_SERVICE_STATE": str(tmp_path),
        "XR_AI_TEST_TRIGGER": trigger,
    }
    env.pop("HF_TOKEN", None)
    failing_service = next(reversed(_SERVICES))
    output = tmp_path / "launcher.log"
    with output.open("w") as log, subprocess.Popen(
        [sys.executable, "-I", "-c", _LAUNCH_MODEL_SOURCE, str(_MODEL_LAUNCHER), "--gpu-profile", "blackwell_96G"],
        env=env, stderr=log, stdout=log,
    ) as launcher:
        try:
            if trigger != "startup":
                deadline = time.monotonic() + 10
                while "All managed services ready" not in output.read_text():
                    assert launcher.poll() is None and time.monotonic() < deadline, output.read_text()
                    time.sleep(0.02)
                if trigger == "runtime":
                    pid = int((tmp_path / f"{failing_service}.started").read_text())
                    os.kill(pid, signal.SIGUSR1)
                else:
                    launcher.send_signal(getattr(signal, trigger))

            expected = {"startup": 7, "runtime": 13}.get(trigger, 0)
            assert launcher.wait(timeout=10) == expected, output.read_text()
            if trigger in {"startup", "runtime"}:
                phase = "readiness" if trigger == "startup" else "runtime"
                assert f"Process failure: {failing_service} ({phase})" in output.read_text()
            for name in _SERVICES:
                stopped = name != failing_service or trigger not in {"startup", "runtime"}
                assert (tmp_path / f"{name}.stopped").exists() == stopped
                with pytest.raises(ProcessLookupError):
                    os.kill(int((tmp_path / f"{name}.started").read_text()), 0)
                config = Path((tmp_path / f"{name}.config").read_text())
                assert not config.parent.exists()
        finally:
            if launcher.poll() is None:
                launcher.terminate()
                try:
                    launcher.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    launcher.kill()
                    launcher.wait(timeout=5)
            for name, project in _SERVICES.items():
                started = tmp_path / f"{name}.started"
                command = tmp_path / "services" / project / "bin" / name
                with suppress(FileNotFoundError, ProcessLookupError):
                    pid = int(started.read_text())
                    argv = Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")
                    if os.fsencode(command) in argv:
                        os.kill(pid, signal.SIGKILL)
