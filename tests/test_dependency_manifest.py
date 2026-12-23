# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for the dependency manifest generator."""

from __future__ import annotations

import importlib.util
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[1]
_SCRIPTS = _ROOT / ".github" / "scripts"


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, _SCRIPTS / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


dependency_map = _load("generate_dependency_map")
dependency_manifest = _load("generate_dependency_manifest")

MANIFEST = dependency_manifest.MANIFEST_DIRECTORY


def _write_project(
    root: Path,
    relative_directory: str,
    *,
    name: str,
    dependencies: tuple[str, ...] = (),
    optional_dependencies: dict[str, tuple[str, ...]] | None = None,
    sources: str = "",
    requires_python: str = ">=3.11,<3.13",
) -> None:
    project = root / relative_directory
    project.mkdir(parents=True, exist_ok=True)
    lines = [
        "[project]",
        f"name = {name!r}",
        "version = '0.1.0'",
        f"requires-python = {requires_python!r}",
        f"dependencies = {list(dependencies)!r}",
    ]
    if optional_dependencies:
        lines.extend(("", "[project.optional-dependencies]"))
        lines.extend(f"{extra} = {list(values)!r}" for extra, values in sorted(optional_dependencies.items()))
    if sources:
        lines.extend(("", "[tool.uv.sources]", sources))
    project.joinpath("pyproject.toml").write_text("\n".join(lines) + "\n")


def _render(root: Path) -> str:
    return dependency_manifest.manifest_toml(dependency_map.discover_projects(root))


def _write_repo(root: Path, *, stale: bool = False, lock: str = "lock v1\n") -> Path:
    """Create a library, a server, and a manifest directory ready for main()."""

    _write_project(root, "agent-sdk/library", name="library")
    _write_project(
        root,
        "services/server",
        name="server",
        dependencies=("library",),
        sources='library = { path = "../../agent-sdk/library", editable = true }',
    )
    manifest_dir = root / MANIFEST
    manifest_dir.mkdir()
    manifest = _render(root)
    if stale:
        manifest = manifest.replace('version = "0.0.0"', 'version = "0.0.1"')
    manifest_dir.joinpath("pyproject.toml").write_text(manifest)
    manifest_dir.joinpath("uv.lock").write_text(lock)
    return manifest_dir


def _fake_lock(calls: list[Path], *, write: str | None = None, error: Exception | None = None):
    def lock_manifest(root: Path) -> None:
        calls.append(root)
        if error is not None:
            raise error
        if write is not None:
            (root / MANIFEST / "uv.lock").write_text(write)

    return lock_manifest


def test_manifest_lists_every_project_with_all_extras(tmp_path: Path) -> None:
    _write_project(
        tmp_path,
        "agent-sdk/library",
        name="library",
        optional_dependencies={"vision": ("pillow",), "audio": ("numpy",)},
    )
    _write_project(
        tmp_path,
        "services/server",
        name="server",
        dependencies=("library",),
        sources='library = { path = "../../agent-sdk/library", editable = true }',
    )

    manifest = _render(tmp_path)

    assert '    "library[audio,vision]",' in manifest
    assert '    "server",' in manifest
    assert '"library" = { path = "../agent-sdk/library", editable = true }' in manifest
    assert '"server"  = { path = "../services/server", editable = true }' in manifest
    assert 'requires-python = ">=3.11,<3.13"' in manifest
    assert "package = false" in manifest
    assert 'conflicts = [[{ extra = "repository" }, { extra = "vllm" }]]' in manifest


def test_manifest_isolates_vllm_projects_without_overriding_dependencies(
    tmp_path: Path,
) -> None:
    _write_project(tmp_path, "services/server", name="server")
    _write_project(tmp_path, "services/embedding", name="embedding-server")

    manifest = _render(tmp_path)

    repository = manifest.split("repository = [", 1)[1].split("]", 1)[0]
    vllm = manifest.split("vllm = [", 1)[1].split("]", 1)[0]
    assert '"server"' in repository
    assert '"embedding-server"' not in repository
    assert '"embedding-server"' in vllm
    assert '"server"' not in vllm
    assert "override-dependencies" not in manifest


def test_manifest_lock_inventories_both_pynvvideocodec_environments() -> None:
    lock = tomllib.loads((_ROOT / MANIFEST / "uv.lock").read_text())
    packages = {package["name"]: package for package in lock["package"]}
    for name, version in (
        ("vllm", "2.0.4"),
        ("device-io-hub", "2.2.3"),
        ("xr-video-memory-service", "2.2.3"),
    ):
        codecs = [
            dependency for dependency in packages[name]["dependencies"]
            if dependency["name"] == "pynvvideocodec"
        ]
        assert codecs and all(codec["version"] == version for codec in codecs)


def test_manifest_lock_preserves_generated_environment_split() -> None:
    lock = tomllib.loads((_ROOT / MANIFEST / "uv.lock").read_text())
    manifest_package = next(
        package
        for package in lock["package"]
        if package["name"] == dependency_manifest.MANIFEST_NAME
    )
    extras = manifest_package["optional-dependencies"]
    vllm_names = {item["name"] for item in extras["vllm"]}
    repository_names = {item["name"] for item in extras["repository"]}

    assert vllm_names == dependency_manifest.VLLM_PROJECTS
    assert vllm_names.isdisjoint(repository_names)
    assert lock["conflicts"] == [[
        {"package": dependency_manifest.MANIFEST_NAME, "extra": "repository"},
        {"package": dependency_manifest.MANIFEST_NAME, "extra": "vllm"},
    ]]


def test_manifest_orders_by_path_not_name(tmp_path: Path) -> None:
    _write_project(tmp_path, "zeta/first", name="aaa")
    _write_project(tmp_path, "alpha/second", name="zzz")

    manifest = _render(tmp_path)

    assert manifest.index('"zzz"') < manifest.index('"aaa"')


def test_manifest_excludes_generated_and_application_projects(tmp_path: Path) -> None:
    _write_project(tmp_path, "agent-sdk/library", name="library")
    _write_project(tmp_path, MANIFEST, name="anything")
    _write_project(tmp_path, "apps/private-app", name="private-app")
    _write_project(tmp_path, "utils/twin", name=dependency_manifest.MANIFEST_NAME)

    manifest = _render(tmp_path)

    assert '"anything"' not in manifest
    assert "anything =" not in manifest
    assert '"private-app"' not in manifest
    assert f'"{dependency_manifest.MANIFEST_NAME}"' in manifest
    assert '"library"' in manifest


def test_manifest_narrows_python_range_to_what_every_project_accepts(tmp_path: Path) -> None:
    _write_project(tmp_path, "agent-sdk/library", name="library")
    _write_project(tmp_path, "services/server", name="server", requires_python=">= 3.12")

    assert 'requires-python = ">=3.12,<3.13"' in _render(tmp_path)


def test_manifest_preserves_a_patch_level_python_floor(tmp_path: Path) -> None:
    _write_project(tmp_path, "agent-sdk/library", name="library")
    _write_project(tmp_path, "services/server", name="server", requires_python=">=3.11.4,<3.14")

    assert 'requires-python = ">=3.11.4,<3.13"' in _render(tmp_path)


def test_manifest_uses_the_strongest_patch_floor_in_the_shared_minor(tmp_path: Path) -> None:
    _write_project(tmp_path, "agent-sdk/library", name="library", requires_python=">=3.11.4,<3.14")
    _write_project(tmp_path, "services/server", name="server", requires_python=">=3.11.8,<3.15")

    assert 'requires-python = ">=3.11.8,<3.14"' in _render(tmp_path)


def test_manifest_rejects_disjoint_python_ranges(tmp_path: Path) -> None:
    _write_project(tmp_path, "agent-sdk/library", name="library", requires_python=">=3.11,<3.12")
    _write_project(tmp_path, "services/server", name="server", requires_python=">=3.12")

    with pytest.raises(ValueError, match="no supported Python version"):
        _render(tmp_path)


def test_manifest_quotes_dotted_project_names(tmp_path: Path) -> None:
    _write_project(tmp_path, "utils/dotted", name="foo.bar")

    manifest = _render(tmp_path)

    assert '"foo.bar" = { path = "../utils/dotted", editable = true }' in manifest
    assert '    "foo.bar",' in manifest


def test_manifest_requires_projects() -> None:
    with pytest.raises(ValueError, match="no projects"):
        dependency_manifest.manifest_toml(())


def test_manifest_lock_pins_uv_and_python(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[list[str], Path]] = []
    monkeypatch.setattr(
        dependency_manifest.subprocess,
        "run",
        lambda args, *, cwd, check: calls.append((args, cwd)),
    )

    dependency_manifest.lock_manifest(tmp_path)

    assert calls == [
        ([
            "uvx",
            f"uv@{dependency_manifest.UV_VERSION}",
            "--config-file",
            "dependency-manifest/qualification.toml",
            "lock",
            "--upgrade",
            "--python",
            dependency_manifest.LOCK_PYTHON,
            "--project",
            dependency_manifest.MANIFEST_DIRECTORY,
        ], tmp_path),
    ]


def test_discovery_tolerates_stale_manifest_sources(tmp_path: Path) -> None:
    _write_project(tmp_path, "services/moved", name="library")
    _write_project(
        tmp_path,
        MANIFEST,
        name=dependency_manifest.MANIFEST_NAME,
        dependencies=("library",),
        sources='library = { path = "../agent-sdk/library", editable = true }',
    )

    names = {project.name for project in dependency_map.discover_projects(tmp_path)}

    assert names == {"library", dependency_manifest.MANIFEST_NAME}


def test_check_reports_stale_manifest_without_locking(tmp_path: Path, monkeypatch, capsys) -> None:
    manifest_dir = _write_repo(tmp_path, stale=True)
    calls: list[Path] = []
    monkeypatch.setattr(dependency_manifest, "lock_manifest", _fake_lock(calls))

    assert dependency_manifest.main(["--check"], root=tmp_path) == 1

    out = capsys.readouterr().out
    assert "pyproject.toml is stale" in out
    assert "+++ generated dependency-manifest/pyproject.toml" in out
    assert calls == []
    assert 'version = "0.0.1"' in manifest_dir.joinpath("pyproject.toml").read_text()
    assert manifest_dir.joinpath("uv.lock").read_text() == "lock v1\n"


def test_check_reports_stale_lock_and_restores_it(tmp_path: Path, monkeypatch, capsys) -> None:
    manifest_dir = _write_repo(tmp_path)
    monkeypatch.setattr(dependency_manifest, "lock_manifest", _fake_lock([], write="lock v2\n"))

    assert dependency_manifest.main(["--check"], root=tmp_path) == 1

    assert "uv.lock is stale" in capsys.readouterr().out
    assert manifest_dir.joinpath("uv.lock").read_text() == "lock v1\n"


def test_check_reports_lock_failure_distinctly(tmp_path: Path, monkeypatch, capsys) -> None:
    manifest_dir = _write_repo(tmp_path)
    error = subprocess.CalledProcessError(2, ["uv", "lock"])
    monkeypatch.setattr(dependency_manifest, "lock_manifest", _fake_lock([], error=error))

    assert dependency_manifest.main(["--check"], root=tmp_path) == 1

    out = capsys.readouterr().out
    assert "lock failed" in out
    assert "stale" not in out
    assert manifest_dir.joinpath("uv.lock").read_text() == "lock v1\n"


def test_check_passes_when_current(tmp_path: Path, monkeypatch, capsys) -> None:
    _write_repo(tmp_path)
    monkeypatch.setattr(dependency_manifest, "lock_manifest", _fake_lock([], write="lock v1\n"))

    assert dependency_manifest.main(["--check"], root=tmp_path) == 0
    assert "are current" in capsys.readouterr().out


def test_check_reports_missing_lock(tmp_path: Path, monkeypatch, capsys) -> None:
    manifest_dir = _write_repo(tmp_path)
    manifest_dir.joinpath("uv.lock").unlink()
    monkeypatch.setattr(dependency_manifest, "lock_manifest", _fake_lock([]))

    assert dependency_manifest.main(["--check"], root=tmp_path) == 1
    assert "generation failed" in capsys.readouterr().out


def test_write_regenerates_and_locks(tmp_path: Path, monkeypatch, capsys) -> None:
    manifest_dir = _write_repo(tmp_path, stale=True)
    calls: list[Path] = []
    monkeypatch.setattr(dependency_manifest, "lock_manifest", _fake_lock(calls, write="lock v2\n"))

    assert dependency_manifest.main([], root=tmp_path) == 0

    assert "Updated" in capsys.readouterr().out
    assert calls == [tmp_path]
    assert manifest_dir.joinpath("pyproject.toml").read_text() == _render(tmp_path)
    assert manifest_dir.joinpath("uv.lock").read_text() == "lock v2\n"


def test_write_reports_already_current(tmp_path: Path, monkeypatch, capsys) -> None:
    _write_repo(tmp_path)
    monkeypatch.setattr(dependency_manifest, "lock_manifest", _fake_lock([], write="lock v1\n"))

    assert dependency_manifest.main([], root=tmp_path) == 0
    assert "already current" in capsys.readouterr().out


def test_generation_error_is_reported(tmp_path: Path, monkeypatch, capsys) -> None:
    _write_repo(tmp_path)
    _write_project(tmp_path, "utils/other", name="other", requires_python=">=3.13")
    monkeypatch.setattr(dependency_manifest, "lock_manifest", _fake_lock([]))

    assert dependency_manifest.main(["--check"], root=tmp_path) == 1
    assert "generation failed" in capsys.readouterr().out


@pytest.mark.parametrize("change", ["new", "renamed", "deleted-source"])
def test_manifest_check_detects_membership_drift(tmp_path: Path, monkeypatch, change: str) -> None:
    manifest_dir = _write_repo(tmp_path)
    if change == "new":
        _write_project(tmp_path, "services/new-server", name="new-server")
    elif change == "renamed":
        project = tmp_path / "services" / "server" / "pyproject.toml"
        project.write_text(project.read_text().replace("name = 'server'", "name = 'renamed-server'"))
    else:
        manifest = manifest_dir / "pyproject.toml"
        lines = [line for line in manifest.read_text().splitlines() if '"server"' not in line]
        manifest.write_text("\n".join(lines) + "\n")
    calls: list[Path] = []
    monkeypatch.setattr(dependency_manifest, "lock_manifest", _fake_lock(calls))

    assert dependency_manifest.main(["--check"], root=tmp_path) == 1
    assert calls == []


def test_manifest_excludes_only_explicit_incompatible_project(tmp_path: Path) -> None:
    _write_repo(tmp_path)
    _write_project(tmp_path, "services/speaker-stt", name="xr-ai-speaker-stt", requires_python=">=3.12,<3.14")
    _write_project(tmp_path, "services/clef-server", name="clef-server")

    manifest = tomllib.loads(_render(tmp_path))
    assert "xr-ai-speaker-stt" not in manifest["tool"]["uv"]["sources"]
    assert "clef-server" in manifest["tool"]["uv"]["sources"].keys()
    assert manifest["project"]["requires-python"] == ">=3.11,<3.13"


@pytest.fixture
def archived_snapshot(tmp_path, monkeypatch):
    monkeypatch.setenv("UV_OFFLINE", "1")
    monkeypatch.setenv("UV_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("UV_PYTHON", sys.executable)
    monkeypatch.setenv("UV_PYTHON_DOWNLOADS", "never")
    monkeypatch.delenv("UV_CONFIG_FILE", raising=False)
    manifest = _write_repo(tmp_path)
    for path in tmp_path.rglob("pyproject.toml"):
        path.write_text(path.read_text().replace("<3.13", "<3.15"))
    (manifest / "qualification.toml").write_text('exclude-newer = "2026-01-01T00:00:00Z"\n')
    # Use uv's real metadata representation; no hand-written lock can prove
    # agreement between the archive's declarations and the resolver.
    (manifest / "uv.lock").unlink()
    subprocess.run(
        ["uv", "--config-file", str(manifest / "qualification.toml"), "lock", "--project", str(manifest)],
        check=True, capture_output=True,
    )
    run = subprocess.run

    def run_snapshot_tool(args, **kwargs):
        # Exercise real uv validation without downloading a historical binary
        # or a different interpreter for these synthetic offline snapshots.
        if args[:2] == ["uvx", f"uv@{dependency_manifest.UV_VERSION}"]:
            args = ["uv", *args[2:]]
        return run(args, **kwargs)

    monkeypatch.setattr(dependency_manifest, "LOCK_PYTHON", sys.executable)
    monkeypatch.setattr(dependency_manifest.subprocess, "run", run_snapshot_tool)
    return tmp_path, manifest


def test_archived_metadata_is_independent_of_current_sources(archived_snapshot):
    root, manifest = archived_snapshot
    project = root / "agent-sdk/library/pyproject.toml"
    project.write_text(project.read_text().replace("version = '0.1.0'", "version = '0.2.0'"))
    before = {p.name: p.read_bytes() for p in manifest.iterdir()}
    assert dependency_manifest.main(["--check-snapshot"], root=root) == 0
    assert {p.name: p.read_bytes() for p in manifest.iterdir()} == before


@pytest.mark.parametrize("change", ["dependency", "extra", "source", "python", "version", "conflicts"])
def test_archived_metadata_drift_is_rejected(archived_snapshot, change, capsys):
    root, directory = archived_snapshot
    path = directory / "pyproject.toml"
    original = path.read_text()
    manifest = tomllib.loads(original)
    if change == "dependency":
        dependency = manifest["project"]["optional-dependencies"]["repository"][0]
        changed = original.replace(f'"{dependency}",', f'"{dependency}==0.0.1",', 1)
    elif change == "extra":
        changed = original.replace("[tool.uv]", 'new = []\n\n[tool.uv]')
    elif change == "source":
        source = manifest["tool"]["uv"]["sources"]["library"]["path"]
        changed = original.replace(source, "../different-library")
    elif change == "python":
        changed = original.replace(manifest["project"]["requires-python"], ">=3.12,<3.13")
    elif change == "version":
        changed = original.replace('version = "0.0.0"', 'version = "0.0.1"')
    else:
        changed = "\n".join(line for line in original.splitlines() if not line.startswith("conflicts ="))
    path.write_text(changed)
    assert dependency_manifest.main(["--check-snapshot"], root=root) == 1
    assert "differ" in capsys.readouterr().out
    assert path.read_text() == changed


@pytest.mark.parametrize("cutoff", ["invalid", "2099-01-01T00:00:00Z", "2026-01-01T00:00:00"])
def test_archived_snapshot_rejects_invalid_qualification(tmp_path, monkeypatch, cutoff):
    manifest = _write_repo(tmp_path)
    (manifest / "qualification.toml").write_text(f'exclude-newer = "{cutoff}"\n')
    calls = []
    monkeypatch.setattr(dependency_manifest.subprocess, "run", lambda *args, **kwargs: calls.append(args))
    assert dependency_manifest.main(["--check-snapshot"], root=tmp_path) == 1
    assert calls == []
