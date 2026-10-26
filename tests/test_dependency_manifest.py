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
            "uv.toml",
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



def test_manifest_preserves_shared_service_overrides(tmp_path: Path) -> None:
    for directory, name in (("services/stt", "stt"), ("services/tts", "tts")):
        _write_project(tmp_path, directory, name=name)
        with (tmp_path / directory / "pyproject.toml").open("a") as project:
            project.write('\n[tool.uv]\noverride-dependencies = ["hydra-core==1.3.7"]\n')
    # An excluded environment must not change the inventory's resolution policy.
    _write_project(tmp_path, "services/speaker", name="xr-ai-speaker-stt")
    with (tmp_path / "services/speaker/pyproject.toml").open("a") as project:
        project.write('\n[tool.uv]\noverride-dependencies = ["hydra-core==1.3.2"]\n')

    data = tomllib.loads(_render(tmp_path))
    assert data["tool"]["uv"]["override-dependencies"] == ["hydra-core==1.3.7"]


def test_manifest_rejects_conflicting_service_overrides(tmp_path: Path) -> None:
    for name, version in (("stt", "1.3.7"), ("tts", "1.3.2")):
        _write_project(tmp_path, f"services/{name}", name=name)
        with (tmp_path / f"services/{name}/pyproject.toml").open("a") as project:
            project.write(f'\n[tool.uv]\noverride-dependencies = ["hydra-core=={version}"]\n')

    with pytest.raises(ValueError, match="conflicting override for hydra-core"):
        _render(tmp_path)


def test_manifest_preserves_override_source_identity(tmp_path: Path) -> None:
    source = 'lightning = { git = "https://example.com/lightning", rev = "abc123" }'
    for name in ("stt", "tts"):
        _write_project(tmp_path, f"services/{name}", name=name, dependencies=("lightning",), sources=source)
        with (tmp_path / f"services/{name}/pyproject.toml").open("a") as project:
            project.write('\n[tool.uv]\noverride-dependencies = ["lightning==2.6.6"]\n')

    data = tomllib.loads(_render(tmp_path))
    assert data["tool"]["uv"]["sources"]["lightning"] == {
        "git": "https://example.com/lightning", "rev": "abc123",
    }


def test_manifest_rejects_conflicting_override_sources(tmp_path: Path) -> None:
    for name, revision in (("stt", "abc123"), ("tts", "def456")):
        _write_project(
            tmp_path, f"services/{name}", name=name, dependencies=("lightning",),
            sources=f'lightning = {{ git = "https://example.com/lightning", rev = "{revision}" }}',
        )
        with (tmp_path / f"services/{name}/pyproject.toml").open("a") as project:
            project.write('\n[tool.uv]\noverride-dependencies = ["lightning==2.6.6"]\n')

    with pytest.raises(ValueError, match="conflicting source for lightning"):
        _render(tmp_path)


@pytest.mark.parametrize("service", ["stt-server", "magpie-tts", "speaker-stt"])
def test_manifest_lock_preserves_lightning_git_source(service: str) -> None:
    lock = tomllib.loads((_ROOT / MANIFEST / "uv.lock").read_text())
    lightning = [package for package in lock["package"] if package["name"] == "lightning"]
    assert len(lightning) == 1
    project = tomllib.loads((_ROOT / "services" / service / "pyproject.toml").read_text())
    source = project["tool"]["uv"]["sources"]["lightning"]
    assert lightning[0]["source"]["git"] == f"{source['git']}?rev={source['rev']}#{source['rev']}"
