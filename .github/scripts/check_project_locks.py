# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///

"""Check environment locks and optionally resolve libraries without writing locks."""

from __future__ import annotations

import argparse
import os
import subprocess
from pathlib import Path

from generate_dependency_map import MANIFEST_DIRECTORY, discover_projects


def _owns_environment(directory: Path) -> bool:
    """Classify projects independently of whether their lock is present."""
    if directory == Path("tests"):
        return True
    if directory.parts[:1] == ("services",):
        return directory != Path("services/xr-ai-services")
    if directory.parts[:1] == ("agent-samples",):
        return directory not in {Path("agent-samples/sample-helpers"), Path("agent-samples/xr-render-demo/scene")}
    return False


def _check(root: Path, *, resolve_libraries: bool = False) -> int:
    environment = dict(os.environ)
    # Check project discovery rather than CI's optional root qualification override.
    environment.pop("UV_CONFIG_FILE", None)
    failed = []
    for project in discover_projects(root):
        if project.relative_directory.parts[:1] == (MANIFEST_DIRECTORY,):
            continue
        lock = project.directory / "uv.lock"
        owns_environment = _owns_environment(project.relative_directory)
        if not owns_environment and not resolve_libraries:
            continue
        if owns_environment and (not lock.is_file() or lock.is_symlink()):
            print(f"{project.relative_directory}: missing regular uv.lock file", flush=True)
            failed.append(project.relative_directory)
            continue
        flags = ["--check"] if owns_environment else ["--dry-run", "--upgrade"]
        result = subprocess.run(
            ["uv", "lock", *flags, "--project", str(project.directory)],
            env=environment, capture_output=True, text=True, check=False,
        )
        if result.returncode:
            print(f"{project.relative_directory}: {result.stderr}", flush=True)
            failed.append(project.relative_directory)
    if failed:
        print("Fix dependency conflicts or refresh affected environment locks with uv lock --project <directory>")
        return 1
    print("All independent project locks are present and current.")
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resolve-libraries", action="store_true", help="also check library dependency resolution")
    args = parser.parse_args()
    raise SystemExit(_check(Path(__file__).resolve().parents[2], resolve_libraries=args.resolve_libraries))
