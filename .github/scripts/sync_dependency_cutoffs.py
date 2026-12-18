# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///

"""Copy the root dependency qualification policy into independent uv projects."""

from __future__ import annotations

import argparse
import json
import re
import tomllib
from pathlib import Path

from generate_dependency_map import MANIFEST_DIRECTORY, discover_projects

_BEGIN = "# BEGIN GENERATED DEPENDENCY CUTOFFS"
_END = "# END GENERATED DEPENDENCY CUTOFFS"
_UV_TABLE = re.compile(r"^\[tool\.uv\][ \t]*(?:#.*)?$", re.MULTILINE)


def _policy(root: Path) -> dict:
    data = tomllib.loads((root / "uv.toml").read_text(encoding="utf-8"))
    cutoff = data["exclude-newer"]
    packages = data.get("exclude-newer-package", {})
    if not isinstance(cutoff, str) or not isinstance(packages, dict):
        raise ValueError("uv.toml: expected a cutoff string and a package cutoff table")
    if not all(isinstance(value, str) for value in packages.values()):
        raise ValueError("uv.toml: package cutoffs must be strings")
    return {"exclude-newer": cutoff, "exclude-newer-package": packages}


def _updated(text: str, policy: dict) -> str:
    if text.count(_BEGIN) != text.count(_END) or text.count(_BEGIN) > 1:
        raise ValueError("malformed generated dependency cutoff markers")
    if _BEGIN in text:
        start = text.index(_BEGIN)
        end = text.index(_END) + len(_END)
        if end < start:
            raise ValueError("generated dependency cutoff markers are out of order")
        text = text[:start] + text[end:].removeprefix("\n")
    uv = tomllib.loads(text).get("tool", {}).get("uv", {})
    if "exclude-newer" in uv or "exclude-newer-package" in uv:
        raise ValueError("move project-specific cutoffs into the root uv.toml policy")
    lines = [
        _BEGIN,
        "# Generated from root uv.toml by .github/scripts/sync_dependency_cutoffs.py.",
        f'exclude-newer = {json.dumps(policy["exclude-newer"])}',
    ]
    lines.extend(
        f"exclude-newer-package.{json.dumps(name)} = {json.dumps(value)}"
        for name, value in sorted(policy["exclude-newer-package"].items())
    )
    block = "\n".join([*lines, _END]) + "\n"
    table = _UV_TABLE.search(text)
    if table is None:
        result = text.rstrip() + "\n\n[tool.uv]\n" + block
    else:
        result = text[:table.end()] + "\n" + block + text[table.end():].removeprefix("\n")
    if tomllib.loads(result)["tool"]["uv"]["exclude-newer"] != policy["exclude-newer"]:
        raise ValueError("generated cutoff is not in the tool.uv table")
    return result


def _sync(root: Path, *, check: bool) -> int:
    policy = _policy(root)
    changes: list[tuple[Path, str]] = []
    for project in discover_projects(root):
        if project.relative_directory.parts[:1] == (MANIFEST_DIRECTORY,):
            continue
        path = project.directory / "pyproject.toml"
        if (project.directory / "uv.toml").exists():
            raise ValueError(f"{path}: project uv.toml would shadow the generated cutoff")
        current = path.read_text(encoding="utf-8")
        try:
            expected = _updated(current, policy)
        except ValueError as error:
            raise ValueError(f"{path}: {error}") from error
        if current != expected:
            changes.append((path, expected))
    for path, expected in changes:
        if not check:
            path.write_text(expected, encoding="utf-8")
        print(f"{'Stale' if check else 'Updated'}: {path.relative_to(root)}")
    if check and changes:
        print("Run: uv run --script .github/scripts/sync_dependency_cutoffs.py")
        return 1
    print("Project dependency cutoffs match root uv.toml.")
    return 0


def _main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Report drift without modifying files.")
    args = parser.parse_args()
    try:
        return _sync(Path(__file__).resolve().parents[2], check=args.check)
    except (OSError, ValueError, KeyError) as error:
        print(f"Dependency cutoff synchronization failed: {error}")
        return 1


if __name__ == "__main__":
    raise SystemExit(_main())
