# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Verify the requirements in the built core distribution wheel."""

import subprocess
import sys
import tomllib
from email.parser import BytesParser
from pathlib import Path, PurePosixPath
from zipfile import ZipFile


def test_core_wheel_has_only_metadata_and_matches_declared_dependencies(tmp_path: Path) -> None:
    project = Path(__file__).resolve().parents[1] / "agent-sdk/xr-ai"
    manifest = tomllib.loads((project / "pyproject.toml").read_text(encoding="utf-8"))
    result = subprocess.run(
        [
            sys.executable,
            "-I",
            "-c",
            "import sys; from hatchling.build import build_wheel; build_wheel(sys.argv[1])",
            str(tmp_path),
        ],
        cwd=project,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr

    (wheel_path,) = tmp_path.glob("xr_ai-*.whl")
    with ZipFile(wheel_path) as wheel:
        files = [PurePosixPath(info.filename) for info in wheel.infolist() if not info.is_dir()]
        (metadata_path,) = (file for file in files if file.name == "METADATA")
        assert metadata_path.parent.name.endswith(".dist-info")
        assert all(file.is_relative_to(metadata_path.parent) for file in files)
        assert all(file.name != "entry_points.txt" for file in files)
        metadata = BytesParser().parsebytes(wheel.read(str(metadata_path)))

    assert metadata["Name"] == "xr-ai"
    assert set(metadata.get_all("Requires-Dist", [])) == set(manifest["project"]["dependencies"])
    assert metadata.get_all("Provides-Extra", []) == []
