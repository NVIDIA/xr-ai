# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build the XR AI core wheelhouse with the DeviceIOHub runtime bundle."""

from __future__ import annotations

import argparse
import shutil
import subprocess
import tempfile
from pathlib import Path
from zipfile import ZipFile

_ROOT = Path(__file__).resolve().parents[2]


def _build(project: Path, output: Path) -> Path:
    with tempfile.TemporaryDirectory() as temporary:
        subprocess.run(
            ["uv", "--config-file", str(_ROOT / "uv.toml"), "build", "--wheel", "--out-dir", temporary, str(project)],
            check=True,
        )
        wheel, = Path(temporary).glob("*.whl")
        return Path(shutil.copy2(wheel, output))


def _wheelhouse(output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    client = _build(_ROOT / "agent-sdk/xr-ai-hub", output)
    logging = _build(_ROOT / "utils/xr-ai-logging", output)
    _build(_ROOT / "utils/xr-ai-gpu", output)
    _build(_ROOT / "utils/xr-ai-launcher", output)
    _build(_ROOT / "agent-sdk/xr-ai", output)

    # Stage private package data outside the source tree. Hatch writes the
    # wheel metadata, file permissions and RECORD in a single normal build.
    with tempfile.TemporaryDirectory() as directory:
        project = Path(directory)
        source = _ROOT / "services/xr-ai-services"
        shutil.copy2(source / "pyproject.toml", project)
        package = project / "xr_ai_services"
        shutil.copytree(source / package.name, package, ignore=shutil.ignore_patterns("__pycache__"))
        hub = Path("services/device-io-hub")
        command = hub / "bin/device_io_hub"
        bundle = package / "_bundle"
        (bundle / command.parent).mkdir(parents=True)
        shutil.copy2(_ROOT / "services/launch_service.py", bundle / "services")
        shutil.copy2(_ROOT / command, bundle / command)
        shutil.copy2(_ROOT / "uv.toml", bundle / hub)
        wheels = bundle / hub / "wheels"
        wheels.mkdir()
        for wheel in (client, logging):
            shutil.copy2(wheel, wheels)
        _build(_ROOT / hub, wheels)
        services = _build(project, output)
        with ZipFile(services) as archive:
            entry = archive.getinfo(f"xr_ai_services/_bundle/{command}")
            if not (entry.external_attr >> 16) & 0o111:
                raise RuntimeError("DeviceIOHub command lost its executable mode")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    _wheelhouse(parser.parse_args().output.resolve())
