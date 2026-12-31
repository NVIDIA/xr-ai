# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///

"""Generate and check the committed project-lock and client-snapshot SBOM."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
import tomllib
from pathlib import Path

from check_project_locks import _owns_environment

SYFT_VERSION = "1.55.0"
ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "dependency-manifest"


def _project_locks() -> list[Path]:
    # Check status before enumerating the index so staged deletions cannot
    # silently remove projects from the inventory.
    patterns = [
        ":(glob)**/uv.lock", ":(glob)**/pyproject.toml", ":(exclude)apps/",
        ":(exclude)dependency-manifest/uv.lock", ":(exclude)dependency-manifest/pyproject.toml",
    ]
    dirty = subprocess.check_output(
        ["git", "status", "--porcelain", "--untracked-files=all", "--", *patterns,
         "dependency-manifest/android", "dependency-manifest/web-xr-build", "dependency-manifest/qualification.toml"],
        cwd=ROOT, text=True,
    )
    if dirty:
        raise SystemExit("SBOM inputs differ from HEAD; commit or restore the project locks and client snapshots")
    files = subprocess.check_output(["git", "ls-files", "-z", "--", *patterns], cwd=ROOT, text=True)
    paths = {ROOT / name for name in files.split("\0") if name}
    locks = {path for path in paths if path.name == "uv.lock"}
    expected = {
        path.with_name("uv.lock") for path in paths
        if path.name == "pyproject.toml" and _owns_environment(path.parent.relative_to(ROOT))
    }
    if locks != expected:
        raise SystemExit(f"Unpaired project metadata or lock: {sorted(locks ^ expected)}")
    if not locks:
        raise SystemExit("No committed project locks found")
    return sorted(locks)


def _expected_packages(project_locks: list[Path]) -> dict[str, set[tuple[str, str]]]:
    python = {
        (re.sub(r"[-_.]+", "-", p["name"]).lower(), p["version"])
        for path in project_locks
        for p in tomllib.loads(path.read_text())["package"]
        if not {"editable", "virtual"}.intersection(p["source"])
    }
    lock = json.loads((MANIFEST / "web-xr-build/package-lock.json").read_text())
    npm = {(p.get("name", path.rsplit("node_modules/", 1)[-1]), p["version"]) for path, p in lock["packages"].items()}
    java = set()
    for path in sorted((MANIFEST / "android").glob("*.lockfile")):
        for line in path.read_text().splitlines():
            if line and not line.startswith(("#", "empty=")):
                group, name, version = line.split("=", 1)[0].split(":")
                java.add((f"{group}:{name}", version))
    return {"python": python, "npm": npm, "java-archive": java}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "dist/sbom")
    parser.add_argument("--syft", default="syft", help=f"Path to Syft {SYFT_VERSION}")
    args = parser.parse_args()
    version = json.loads(subprocess.check_output([args.syft, "version", "-o", "json"], text=True))
    if version["version"].removeprefix("v") != SYFT_VERSION:
        raise SystemExit(f"Install Syft {SYFT_VERSION}; found {version['version']}")

    output = args.output_dir.resolve()
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    inputs = ["web-xr-build/package.json", "web-xr-build/package-lock.json"]
    project_locks = _project_locks()
    project_inputs = [item for lock in project_locks for item in (lock, lock.with_name("pyproject.toml"))]
    inputs += [str(p.relative_to(MANIFEST)) for p in sorted((MANIFEST / "android").glob("*.lockfile"))]
    input_paths = [MANIFEST / name for name in inputs] + [MANIFEST / "qualification.toml", *project_inputs]
    expected = _expected_packages(project_locks)
    input_hashes = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in input_paths}
    qualification = tomllib.loads((MANIFEST / "qualification.toml").read_text())
    with tempfile.TemporaryDirectory(prefix="xr-ai-sbom-") as temporary:
        staged = Path(temporary)
        for name in inputs:
            target = staged / name
            # Syft discovers Gradle locks by basename. The buildscript lock is
            # stored under a repository-specific name, so give it its own root.
            if name == "android/buildscript-gradle.lockfile":
                target = staged / "android/buildscript/gradle.lockfile"
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(MANIFEST / name, target)

        for path in project_inputs:
            target = staged / "python" / path.relative_to(ROOT)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, target)

        config = staged / "syft.yaml"
        config.write_text("javascript:\n  include-dev-dependencies: true\n")
        subprocess.run(
            [
                args.syft,
                "scan",
                f"dir:{staged}",
                "--config",
                str(config),
                "--source-name",
                "xr-ai-locked-dependencies",
                "--source-version",
                revision,
                "-o",
                f"syft-json={staged / 'xr-ai.syft.json'}",
            ],
            check=True,
            env={**os.environ, "SYFT_CHECK_FOR_APP_UPDATE": "false"},
        )
        document = json.loads((staged / "xr-ai.syft.json").read_text())
        # Syft assigns PyPI identities even to first-party editable and virtual
        # sources. Remove those while retaining third-party git dependencies.
        excluded = {
            (re.sub(r"[-_.]+", "-", p["name"]).lower(), p["version"])
            for path in project_locks
            for p in tomllib.loads(path.read_text())["package"]
            if {"editable", "virtual"}.intersection(p["source"])
        }
        removed_ids = {
            p["id"] for p in document["artifacts"] if p["type"] == "python" and (p["name"], p["version"]) in excluded
        }
        document["artifacts"] = [p for p in document["artifacts"] if p["id"] not in removed_ids]
        document["artifactRelationships"] = [
            r
            for r in document["artifactRelationships"]
            if r["parent"] not in removed_ids and r["child"] not in removed_ids
        ]
        (staged / "xr-ai.syft.json").write_text(json.dumps(document, indent=2) + "\n")
        for ecosystem, packages in expected.items():
            found = set()
            for package in document["artifacts"]:
                if package["type"] != ecosystem:
                    continue
                name = package["name"]
                if ecosystem == "java-archive":
                    name = f"{package['metadata']['pomProject']['groupId']}:{name}"
                found.add((name, package["version"]))
            if not packages or packages != found:
                raise SystemExit(
                    f"Incomplete {ecosystem} inventory: missing={sorted(packages - found)}, "
                    f"unexpected={sorted(found - packages)}"
                )

        subprocess.run(
            [
                args.syft,
                "convert",
                str(staged / "xr-ai.syft.json"),
                "-o",
                f"spdx-json={staged / 'xr-ai.spdx.json'}",
                "-o",
                f"cyclonedx-json={staged / 'xr-ai.cdx.json'}",
            ],
            check=True,
            env={**os.environ, "SYFT_CHECK_FOR_APP_UPDATE": "false"},
        )
        spdx_path = staged / "xr-ai.spdx.json"
        spdx = json.loads(spdx_path.read_text())
        for package in spdx["packages"]:
            location = package.get("downloadLocation", "")
            # SPDX requires an absolute download location. npm's relative file
            # reference identifies a local input, not a retrievable URL.
            if location.startswith("file:"):
                package["downloadLocation"] = "NOASSERTION"
                package["sourceInfo"] = (
                    package.get("sourceInfo", "") + f"; lockfile local download reference: {location}"
                )
        spdx_path.write_text(json.dumps(spdx, indent=2) + "\n")

        output.mkdir(parents=True, exist_ok=True)
        for name in ("xr-ai.syft.json", "xr-ai.spdx.json", "xr-ai.cdx.json"):
            shutil.copyfile(staged / name, output / name)

    evidence = {
        "scope": "Committed Python project locks and client snapshots; not installed or redistributed contents",
        "revision": revision,
        "syft_version": SYFT_VERSION,
        "qualification": {
            "exclude-newer": qualification["exclude-newer"],
            "exclude-newer-package": qualification.get("exclude-newer-package", {}),
        },
        "packages": {kind: len(packages) for kind, packages in expected.items()},
        "inputs": input_hashes,
        "outputs": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(output.glob("xr-ai.*.json"))},
    }
    (output / "provenance.json").write_text(json.dumps(evidence, indent=2, default=str) + "\n")
    print(f"Validated dependency SBOMs: {evidence['packages']} -> {output}")


if __name__ == "__main__":
    main()
