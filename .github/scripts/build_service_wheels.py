# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build the XR AI core wheelhouse with the DeviceIOHub runtime bundle."""

from __future__ import annotations

import argparse
import shutil
import subprocess
import tempfile
import tomllib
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


def _stage_manifest(source: Path, project: Path, *, services_version: str | None = None) -> str:
    """Give each Hub wheel a local version distinct from the ordinary distribution."""
    text = (source / "pyproject.toml").read_text(encoding="utf-8")
    metadata = tomllib.loads(text)["project"]
    version = metadata["version"]
    local = f"{version}+hub"
    text = text.replace(f'version = "{version}"', f'version = "{local}"', 1)
    if services_version:
        dependency, = (item for item in metadata["dependencies"] if item.startswith("xr-ai-services=="))
        text = text.replace(f'"{dependency}"', f'"{dependency}+hub"')
    staged = tomllib.loads(text)["project"]
    if staged["version"] != local or (
        services_version and f"xr-ai-services=={services_version}" not in staged["dependencies"]
    ):
        raise ValueError(f"Could not stage a matching Hub build for {source}")
    (project / "pyproject.toml").write_text(text, encoding="utf-8")
    return local


def _wheelhouse(output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    client = _build(_ROOT / "agent-sdk/xr-ai-hub", output)
    logging = _build(_ROOT / "utils/xr-ai-logging", output)
    _build(_ROOT / "utils/xr-ai-gpu", output)
    _build(_ROOT / "utils/xr-ai-launcher", output)

    # Stage private package data outside the source tree. Hatch writes the
    # wheel metadata, file permissions and RECORD in a single normal build.
    with tempfile.TemporaryDirectory() as directory:
        project = Path(directory)
        source = _ROOT / "services/xr-ai-services"
        services_version = _stage_manifest(source, project)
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

        core = project / "core"
        core.mkdir()
        _stage_manifest(_ROOT / "agent-sdk/xr-ai", core, services_version=services_version)
        _build(core, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    _wheelhouse(parser.parse_args().output.resolve())
