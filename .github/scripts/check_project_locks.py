# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///

"""Check independent project locks without selecting new dependency versions."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

from generate_dependency_map import MANIFEST_DIRECTORY, discover_projects


def _check(root: Path) -> int:
    environment = dict(os.environ)
    # Check project discovery rather than CI's optional root qualification override.
    environment.pop("UV_CONFIG_FILE", None)
    failed = []
    for project in discover_projects(root):
        if project.relative_directory.parts[:1] == (MANIFEST_DIRECTORY,):
            continue
        lock = project.directory / "uv.lock"
        if not lock.is_file() or lock.is_symlink():
            print(f"{project.relative_directory}: missing regular uv.lock file", flush=True)
            failed.append(project.relative_directory)
            continue
        result = subprocess.run(
            ["uv", "lock", "--check", "--project", str(project.directory)],
            env=environment, capture_output=True, text=True, check=False,
        )
        if result.returncode:
            print(f"{project.relative_directory}: {result.stderr}", flush=True)
            failed.append(project.relative_directory)
    if failed:
        print("Refresh affected locks with: uv lock --project <directory>")
        return 1
    print("All independent project locks are present and current.")
    return 0


if __name__ == "__main__":
    raise SystemExit(_check(Path(__file__).resolve().parents[2]))
