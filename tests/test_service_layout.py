# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Repository contracts for the final reusable-service layout."""
import ast
import fcntl
import importlib
import importlib.util
import os
import re
import signal
import subprocess
import sys
import sysconfig
import time
import tomllib
from contextlib import asynccontextmanager, contextmanager
from pathlib import Path
from unittest.mock import AsyncMock

import pytest
import yaml
from device_io_hub._config_loader import load_config as _load_hub_config
from device_io_hub.capture.config import load_capture_config


def load_hub_config(path):
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(sys, "argv", ["device_io_hub", "--config", str(path)])
        return _load_hub_config()

_ROOT = Path(__file__).resolve().parents[1]
_REQUIRED_SERVICES = {
    "cloudxr-runtime",
    "embedding-server",
    "magpie-tts",
    "nemotron-omni-llm",
    "nemotron3-nano-llm",
    "openxr-service",
    "pocket-tts",
    "rag-service",
    "speaker-stt",
    "stt-server",
    "video-memory-service",
    "vlm-server",
    "device-io-hub",
}
_MODEL_SERVICES = {
    "clef-server": ("clef-server", "clef_server", 8120),
    "embedding-server": ("embedding-server", "embedding_server", 8109),
    "magpie-tts": ("magpie-tts-server", "magpie_tts_server", 8104),
    "nemotron-omni-llm": (
        "nemotron-omni-llm-server",
        "nemotron_omni_llm_server",
        8108,
    ),
    "nemotron3-nano-llm": (
        "nemotron3-nano-llm-server",
        "nemotron3_nano_llm_server",
        8107,
    ),
    "pocket-tts": ("pocket-tts-server", "pocket_tts_server", 8105),
    "speaker-stt": ("xr-ai-speaker-stt", "speaker_stt", 8102),
    "stt-server": ("stt-server", "stt_server", 8103),
    "vlm-server": ("vlm-server", "vlm_server", 8100),
}
_LEGACY_PROJECTS = (
    "agent-samples/model-servers",
    "ai-services/embedding-server",
    "ai-services/vlm-server",
    "ai-services/stt-server",
    "ai-services/llm/llama_nemotron",
    "ai-services/llm/nemotron3_nano",
    "ai-services/llm/nemotron_omni",
    "ai-services/tts/piper",
    "ai-services/tts/magpie",
)
_LEGACY_ROOTS = {"ai-services", "cloudxr-runtime", "server-runtime"}
_ALLOWED_LEGACY_REFERENCES = {
    Path("docs/source/reference/migration-history/through-v0.3.0-beta.md"),
    Path("tests/test_service_layout.py"),
}
_HUB_PROJECT = _ROOT / "services" / "device-io-hub"
_SAMPLES = {
    "conversation-example",
    "procedure-capture-guide",
    "lab-instrument-monitoring",
    "simple-vlm-example",
    "tea-making-sample",
    "xr-render-demo",
}
_RETIRED_AGENT_SDK_PATHS = (
    "agent-sdk/xr-ai-hub-client",
    "agent-sdk/xr-ai-agent-runtime",
    "agent-sdk/xr-ai-pipecat",
    "agent-sdk/xr-ai-hub/xr_ai_agent",
    "agent-sdk/xr-ai-models/xr_ai_models/config.py",
    "agent-sdk/xr-ai-models/xr_ai_models/factory.py",
    "agent-sdk/xr-ai-models/xr_ai_models/openai_compat.py",
    "agent-sdk/xr-ai-models/xr_ai_models/protocols.py",
)
_RETIRED_AGENT_SDK_MODULES = (
    "xr_ai_agent",
    "xr_ai_pipecat",
    "xr_ai_models.config",
    "xr_ai_models.factory",
    "xr_ai_models.openai_compat",
    "xr_ai_models.protocols",
)
_RETIRED_AGENT_SDK_REFERENCES = (
    "agent-sdk/xr-ai-hub-client/",
    "agent-sdk/xr-ai-agent-runtime/",
)
def _tracked_paths() -> list[Path]:
    try:
        output = subprocess.run(
            ["git", "-C", str(_ROOT), "ls-files", "-z"],
            check=True,
            capture_output=True,
        ).stdout
    except (FileNotFoundError, subprocess.CalledProcessError):
        pytest.skip("service-layout tracked-path checks require a git checkout")
    return [Path(path.decode()) for path in output.split(b"\0") if path]


def _load_module(name: str, relative: str):
    path = _ROOT / relative
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_retired_agent_sdk_surfaces_are_absent() -> None:
    for relative in _RETIRED_AGENT_SDK_PATHS:
        assert not (_ROOT / relative).exists(), relative


def test_retired_agent_sdk_modules_are_not_importable() -> None:
    for module in _RETIRED_AGENT_SDK_MODULES:
        assert importlib.util.find_spec(module) is None, module


def test_reusable_services_are_direct_children() -> None:
    services = _ROOT / "services"
    tracked_paths = _tracked_paths()

    discovered = {
        project.name
        for project in services.iterdir()
        if project.is_dir()
        and any(
            "model_cache" in (yaml.safe_load(config.read_text()) or {})
            for config in project.glob("*/default.yaml")
        )
    }
    assert _MODEL_SERVICES.keys() == discovered
    assert _REQUIRED_SERVICES <= {
        path.name for path in services.iterdir() if path.is_dir()
    }

    services_path = Path("services")
    nested_projects = sorted(
        path.relative_to(services_path)
        for path in tracked_paths
        if path.name == "pyproject.toml"
        and path.is_relative_to(services_path)
        and path.parent.parent != services_path
    )
    assert not nested_projects, f"nested service projects remain: {nested_projects}"

    legacy_projects = tuple(Path(project) for project in _LEGACY_PROJECTS)
    stale = [
        path
        for path in tracked_paths
        if any(path.is_relative_to(project) for project in legacy_projects)
    ]
    assert not stale, f"tracked legacy model-service files remain: {stale}"

    # Ignored model caches can leave empty legacy directories in local checkouts.
    tracked_roots = {path.parts[0] for path in tracked_paths}
    assert _LEGACY_ROOTS.isdisjoint(tracked_roots)


_linux_setup = pytest.mark.skipif(sys.platform != "linux", reason="XR setup uses Linux child subreaping")


@_linux_setup
async def test_xr_render_downloads_once_and_reuses_executable(tmp_path, monkeypatch):
    sample = _load_module("render_download", "agent-samples/xr-render-demo/main.py")
    source = tmp_path / "test.AppImage"
    source.write_bytes(b"local test release")
    cache = tmp_path / "cache"
    monkeypatch.delenv("LOVR_BIN", raising=False)
    monkeypatch.setattr(sample, "_LOVR_CACHE", cache)
    monkeypatch.setattr(sample, "_LOVR_BASE_URL", tmp_path.as_uri())
    monkeypatch.setattr(sample, "_LOVR_ASSETS", {(sys.platform, sample.platform.machine().lower()): source.name})
    await sample._ensure_lovr_bin()
    cached = cache / source.name
    assert cached.read_bytes() == source.read_bytes()
    assert os.access(cached, os.X_OK)
    source.unlink()
    monkeypatch.setattr(sample, "_BASE", tmp_path)
    (tmp_path / "scene").mkdir()
    (tmp_path / "scene/scene_service.yaml").write_text("# use defaults")
    # Even root cannot open a directory as a writable lock file.
    (cache / "download.lock").unlink()
    (cache / "download.lock").mkdir()
    monkeypatch.delenv("LOVR_BIN")
    await sample._ensure_lovr_bin()
    assert Path(os.environ["LOVR_BIN"]) == cached


@pytest.mark.parametrize("step", [
    "lock",
    pytest.param("download", marks=_linux_setup),
    pytest.param("build", marks=_linux_setup),
])
@pytest.mark.parametrize("signum", [signal.SIGINT, signal.SIGTERM])
def test_xr_setup_cancels_before_services_and_reaps_owned_children(tmp_path, step, signum):
    # Keep signal handling and any deliberately stalled setup in an isolated app.
    started = tmp_path / "started"
    env = dict(os.environ, STARTED=str(started), STEP=step, NV_DEVICE_PROFILE="auto-webrtc")
    env.pop("LOVR_BIN", None)
    (tmp_path / "scene").mkdir()
    (tmp_path / "scene/scene_service.yaml").write_text("{}")
    (tmp_path / "xr_render_demo").mkdir()
    (tmp_path / "xr_render_demo/_download_lovr.py").write_text("""
import os, signal, sys
from pathlib import Path
signal.signal(signal.SIGTERM, signal.SIG_IGN)
signal.alarm(15)
Path(sys.argv[2]).write_bytes(b"incomplete")
marker = Path(os.environ["STARTED"])
marker.with_suffix(".tmp").write_text(str(os.getpid()))
marker.with_suffix(".tmp").rename(marker)
signal.pause()
""")
    if step == "build":
        (tmp_path / "npm").symlink_to(sys.executable)
        env["PATH"] = f"{tmp_path}{os.pathsep}{env['PATH']}"
        (tmp_path / ".sdk-version").write_text("test")
        (tmp_path / "package.json").write_text('{"dependencies":{"livekit-client":"test"}}')
        (tmp_path / "build.sh").write_text("""
trap '' TERM
sleep 15 &
echo "$$ $!" > "$STARTED.tmp"
mv "$STARTED.tmp" "$STARTED"
wait
""")
    run = """
import main, os, sys
from pathlib import Path
root = Path(os.environ["STARTED"]).parent
main._BASE = root
main._LOVR_CACHE = root
main._LOVR_ASSETS = {(sys.platform, main.platform.machine().lower()): "test.AppImage"}
async def setup():
    if os.environ["STEP"] == "build":
        await main._ensure_web_vendor(root / "build.sh", root / "vendor")
    else:
        if os.environ["STEP"] == "lock":
            (root / "started").touch()
        await main._ensure_lovr_bin()
main.run_with_signal_shutdown(setup())
"""
    with (tmp_path / "download.lock").open("a") as lock:
        if step == "lock":
            fcntl.flock(lock, fcntl.LOCK_EX)
        with subprocess.Popen(
            [sys.executable, "-c", run], cwd=_ROOT / "agent-samples/xr-render-demo", env=env,
        ) as app:
            try:
                deadline = time.monotonic() + 5
                while not started.exists() and app.poll() is None and time.monotonic() < deadline:
                    time.sleep(0.02)
                assert started.exists()
                app.send_signal(signum)
                assert app.wait(timeout=5) == 0
            finally:
                if app.poll() is None:
                    app.kill()
        for pid in started.read_text().split():
            with pytest.raises(ProcessLookupError):
                os.kill(int(pid), 0)
        assert not (tmp_path / "test.AppImage").exists()
        assert not (tmp_path / "test.AppImage.partial").exists()


async def test_xr_render_repairs_an_incomplete_web_xr_vendor_bundle(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sample = _load_module(
        "service_layout_render_vendor_bundle",
        "agent-samples/xr-render-demo/main.py",
    )
    vendor_dir = tmp_path / "web-xr/vendor"
    vendor_dir.mkdir(parents=True)
    (vendor_dir / "cloudxr-sdk.esm.mjs").write_text("cloudxr")
    build_script = tmp_path / "web-xr-build/build.sh"
    build_script.parent.mkdir(parents=True)
    build_script.write_text("#!/bin/sh\n")
    (build_script.parent / ".sdk-version").write_text("6.2.0\n")
    (build_script.parent / "package.json").write_text(
        '{"dependencies":{"livekit-client":"^2.21.0"}}\n'
    )
    version_marker = vendor_dir / ".cloudxr-sdk-version"
    livekit_version_marker = vendor_dir / ".livekit-client-version"
    calls: list[list[str]] = []
    produce_livekit = True

    async def fake_run(command: list[str], *, cwd: Path) -> int:
        calls.append(command)
        if produce_livekit:
            (vendor_dir / "livekit-client.esm.mjs").write_text("livekit")
            version_marker.write_text("6.2.0\n")
            livekit_version_marker.write_text("^2.21.0\n")
        return 0

    monkeypatch.setattr(sample.shutil, "which", lambda _command: "/usr/bin/npm")
    monkeypatch.setattr(sample, "_run_setup", fake_run)

    await sample._ensure_web_vendor(build_script, vendor_dir)
    assert calls == [["bash", str(build_script)]]

    calls.clear()
    await sample._ensure_web_vendor(build_script, vendor_dir)
    assert calls == []

    (vendor_dir / "livekit-client.esm.mjs").unlink()
    produce_livekit = False
    with pytest.raises(SystemExit, match="completed without producing"):
        await sample._ensure_web_vendor(build_script, vendor_dir)
    assert calls == [["bash", str(build_script)]]


async def test_xr_render_rebuilds_stale_web_xr_vendor_bundle(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sample = _load_module(
        "service_layout_render_stale_vendor_bundle",
        "agent-samples/xr-render-demo/main.py",
    )
    vendor_dir = tmp_path / "web-xr/vendor"
    vendor_dir.mkdir(parents=True)
    (vendor_dir / "cloudxr-sdk.esm.mjs").write_text("cloudxr-6.1")
    (vendor_dir / "livekit-client.esm.mjs").write_text("livekit")
    version_marker = vendor_dir / ".cloudxr-sdk-version"
    version_marker.write_text("6.1.0\n")
    build_script = tmp_path / "web-xr-build/build.sh"
    build_script.parent.mkdir(parents=True)
    build_script.write_text("#!/bin/sh\n")
    (build_script.parent / ".sdk-version").write_text("6.2.0\n")
    (build_script.parent / "package.json").write_text(
        '{"dependencies":{"livekit-client":"^2.21.0"}}\n'
    )
    livekit_version_marker = vendor_dir / ".livekit-client-version"
    livekit_version_marker.write_text("^2.20.0\n")
    calls: list[list[str]] = []

    async def fake_run(command: list[str], *, cwd: Path) -> int:
        calls.append(command)
        version_marker.write_text("6.2.0\n")
        livekit_version_marker.write_text("^2.21.0\n")
        return 0

    monkeypatch.setattr(sample.shutil, "which", lambda _command: "/usr/bin/npm")
    monkeypatch.setattr(sample, "_run_setup", fake_run)

    await sample._ensure_web_vendor(build_script, vendor_dir)

    assert calls == [["bash", str(build_script)]]
    assert version_marker.read_text().strip() == "6.2.0"

    calls.clear()
    await sample._ensure_web_vendor(build_script, vendor_dir)
    assert calls == []


@pytest.mark.parametrize("matching_version", [False, True])
def test_web_xr_build_installs_the_exact_npm_sdk_without_tarballs(
    tmp_path: Path, matching_version: bool,
) -> None:
    build_dir = tmp_path / "web-xr-build"
    vendor_dir = tmp_path / "web-xr" / "vendor"
    fake_bin = tmp_path / "bin"
    build_dir.mkdir()
    vendor_dir.mkdir(parents=True)
    fake_bin.mkdir()
    build_script = build_dir / "build.sh"
    build_script.write_text(
        (_ROOT / "client-samples/web-xr-build/build.sh").read_text()
    )
    build_script.chmod(0o755)
    (build_dir / ".sdk-version").write_text("6.2.0\n")
    (build_dir / "package.json").write_text(
        '{"dependencies":{"@nvidia/cloudxr":"'
        + ("6.2.0" if matching_version else "6.1.0")
        + '","livekit-client":"^2.21.0"}}\n'
    )
    stale_package = build_dir / "node_modules" / "@nvidia" / "cloudxr"
    stale_package.mkdir(parents=True)
    (stale_package / "stale").write_text("6.1")
    (build_dir / "package-lock.json").write_text("existing npm lock")
    (vendor_dir / "cloudxr-sdk.esm.mjs").write_text("cloudxr-6.1")
    (vendor_dir / "livekit-client.esm.mjs").write_text("livekit")
    (vendor_dir / ".cloudxr-sdk-version").write_text("6.1.0\n")
    fake_npm = fake_bin / "npm"
    fake_npm.write_text(
        "#!/bin/sh\n"
        "set -eu\n"
        "if [ \"$1\" = install ]; then\n"
        "  test -e node_modules/@nvidia/cloudxr/stale\n"
        "  test -e package-lock.json\n"
        "  test ! -e sdk.tgz\n"
        "  printf installed > installed\n"
        "  mkdir -p node_modules/livekit-client/dist\n"
        "  printf livekit > node_modules/livekit-client/dist/livekit-client.esm.mjs\n"
        "elif [ \"$1\" = run ]; then\n"
        "  mkdir -p ../web-xr/vendor\n"
        "  printf cloudxr-6.2 > ../web-xr/vendor/cloudxr-sdk.esm.mjs\n"
        "fi\n"
    )
    fake_npm.chmod(0o755)
    env = {**os.environ, "PATH": f"{fake_bin}:{os.environ['PATH']}"}

    result = subprocess.run([str(build_script)], cwd=build_dir, env=env, capture_output=True, text=True)
    if not matching_version:
        assert result.returncode != 0
        assert "must be pinned to .sdk-version" in result.stderr
        assert not (build_dir / "installed").exists()
        assert (vendor_dir / ".cloudxr-sdk-version").read_text().strip() == "6.1.0"
        return
    assert result.returncode == 0, result.stderr
    assert (build_dir / "installed").read_text() == "installed"
    assert not (build_dir / "sdk.tgz").exists()
    assert (build_dir / "package-lock.json").read_text() == "existing npm lock"
    assert (vendor_dir / ".cloudxr-sdk-version").read_text().strip() == "6.2.0"
    assert (vendor_dir / ".livekit-client-version").read_text().strip() == "^2.21.0"
    assert (vendor_dir / "cloudxr-sdk.esm.mjs").read_text() == "cloudxr-6.2"


def test_every_service_editable_source_path_resolves() -> None:
    for directory in _REQUIRED_SERVICES:
        project = _ROOT / "services" / directory
        metadata = tomllib.loads((project / "pyproject.toml").read_text())

        sources = metadata.get("tool", {}).get("uv", {}).get("sources", {})
        for source in sources.values():
            if path := source.get("path"):
                assert (project / path).resolve().exists(), (
                    f"{directory}: missing editable source {path}"
                )


def test_model_service_projects_preserve_their_public_contracts() -> None:
    for directory, (package, command, port) in _MODEL_SERVICES.items():
        project = _ROOT / "services" / directory
        metadata = tomllib.loads((project / "pyproject.toml").read_text())
        resource = project / command / "default.yaml"
        config = yaml.safe_load(resource.read_text())

        assert metadata["project"]["name"] == package
        assert command in metadata["project"]["scripts"]
        assert config["port"] == port
        assert Path(os.path.normpath(resource.parent / config["model_cache"])) == _ROOT / "models", (
            f"{directory}: model_cache must target the repo models directory"
        )


def test_device_io_hub_preserves_its_package_and_command() -> None:
    metadata = tomllib.loads((_HUB_PROJECT / "pyproject.toml").read_text())

    assert metadata["project"]["name"] == "device-io-hub"
    assert metadata["project"]["scripts"] == {
        "device_io_capture": "device_io_hub.capture.__main__:run",
        "device_io_capture_render": "device_io_hub.capture._render_cli:run",
        "device_io_hub": "device_io_hub.__main__:run",
    }
    assert metadata["tool"]["hatch"]["build"]["targets"]["wheel"]["packages"] == [
        "device_io_hub"
    ]
    assert (_HUB_PROJECT / "device_io_hub" / "__main__.py").is_file()
    assert (_HUB_PROJECT / "device_io_hub" / "capture" / "__main__.py").is_file()
    assert (_HUB_PROJECT / "device_io_hub" / "capture" / "_render_cli.py").is_file()


@pytest.mark.parametrize("sample_name", sorted(_SAMPLES))
async def test_sample_processes_use_installed_commands_and_sample_configs(sample_name, monkeypatch):
    expected = {
        "conversation-example": ["hub", "capture"],
        "lab-instrument-monitoring": ["hub", "capture"],
        "procedure-capture-guide": ["hub", "capture"],
        "simple-vlm-example": ["hub", "capture"],
        "tea-making-sample": ["hub", "capture", "rag"],
        "xr-render-demo": ["hub", "capture", "cloudxr", "video-memory", "scene", "openxr-service"],
    }
    root = _ROOT / "agent-samples" / sample_name
    sample = _load_module("service_layout_sample", f"agent-samples/{sample_name}/main.py")
    commands = {
        "hub": _HUB_PROJECT / "bin/device_io_hub",
        "capture": _HUB_PROJECT / "bin/device_io_capture",
        "rag": _ROOT / "services/rag-service/bin/rag_service",
        "cloudxr": _ROOT / "services/cloudxr-runtime/bin/cloudxr_runtime",
        "video-memory": _ROOT / "services/video-memory-service/bin/video_memory_service",
        "scene": Path(sysconfig.get_path("scripts")) / "xr_render_scene",
        "openxr-service": _ROOT / "services/openxr-service/bin/openxr_service",
    }
    launches = _capture_launches(sample, monkeypatch)
    await sample.main(["--session-recording"])
    processes, = launches
    assert [process.name for process in processes] == expected[sample_name]
    for process in processes:
        assert process.command == commands[process.name]
        if process.config is not None:
            config = Path(process.config)
            assert config.is_relative_to(root / ("scene" if process.name == "scene" else "yaml"))
            assert config.is_file()
        if process.name == "cloudxr":
            assert process.config == root / "yaml/cloudxr_runtime.yaml"


@pytest.mark.parametrize("sample_name", sorted(_SAMPLES))
@pytest.mark.parametrize("subdir", ["", "model-servers"])
def test_source_launchers_need_no_sample_installation(sample_name, subdir, tmp_path):
    source = _ROOT / "agent-samples" / sample_name / subdir
    metadata = tomllib.loads((source / "pyproject.toml").read_text())
    assert "build-system" not in metadata
    assert "scripts" not in metadata["project"]
    if not subdir:
        package = source / sample_name.replace("-", "_")
        assert (package / "app.py").is_file()
        assert not (package / "__main__.py").exists()
    helper = "xr-ai-sample-helpers"
    requirement = f"{helper}[profiles]" if subdir else helper
    assert requirement in metadata["project"]["dependencies"]
    assert "xr-ai-services" in metadata["project"]["dependencies"]
    sources = metadata["tool"]["uv"]["sources"]
    assert all("/services/" not in entry["path"] for name, entry in sources.items() if name != "xr-ai-services")
    service_source = sources["xr-ai-services"]
    assert service_source["editable"] is True
    assert (source / service_source["path"]).resolve() == _ROOT / "services/xr-ai-services"
    helper_source = sources[helper]
    helper_project = (source / helper_source["path"]).resolve()
    assert helper_source["editable"] is True
    assert helper_project == _ROOT / "agent-samples/sample-helpers"
    helper_metadata = tomllib.loads((helper_project / "pyproject.toml").read_text())
    assert helper_metadata["project"]["name"] == helper
    assert "scripts" not in helper_metadata["project"]
    result = subprocess.run(
        [sys.executable, "-I", str(source / "main.py"), "--help"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
    assert ("--gpu-profile" if subdir else "--session-recording") in result.stdout


@pytest.mark.parametrize(
    "sample_name, custom_endpoints",
    [*((name, False) for name in sorted(_SAMPLES)), ("conversation-example", True)],
)
async def test_sample_capture_is_opt_in_and_starts_immediately_after_hub(
    sample_name: str, custom_endpoints: bool, monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    sample = _load_module(
        f"service_layout_{sample_name.replace('-', '_')}_capture",
        f"agent-samples/{sample_name}/main.py",
    )
    assert sample.parse_args([]).session_recording is False
    assert sample.parse_args(["--session-recording"]).session_recording is True
    with pytest.raises(SystemExit) as exc:
        sample.parse_args(["--capture"])
    assert exc.value.code == 2
    launches = _capture_launches(sample, monkeypatch)
    if custom_endpoints:
        config_root = tmp_path / "yaml"
        config_root.mkdir()
        endpoints = {
            "hub_sub_addr": f"ipc://{tmp_path}/custom-pub",
            "hub_push_addr": f"ipc://{tmp_path}/custom-in",
        }
        for name in ("device_io_hub.yaml", "media_capture.yaml"):
            original = yaml.safe_load((sample._BASE / "yaml" / name).read_text())
            (config_root / name).write_text(yaml.safe_dump(original | endpoints))
        monkeypatch.setattr(sample, "_BASE", tmp_path)
    await sample.main([])
    await sample.main(["--session-recording"])
    defaults, processes = launches
    assert "capture" not in [process.name for process in defaults]
    names = [process.name for process in processes]
    hub_index = names.index("hub")
    assert names[hub_index + 1] == "capture"
    assert [process for process in processes if process.name != "capture"] == defaults
    capture = processes[hub_index + 1]
    assert capture.command == _HUB_PROJECT / "bin/device_io_capture"
    config = load_capture_config(sample._BASE / capture.config)
    hub = load_hub_config(processes[hub_index].config)
    assert config.profile == "demo"
    assert config.session_mode == "participant"
    assert Path(config.out_dir) == Path(f"~/.local/share/xr-ai/captures/{sample_name}").expanduser()
    assert config.hub_sub_addr == hub.hub_sub_addr
    assert config.hub_push_addr == hub.hub_push_addr
    if custom_endpoints:
        assert config.hub_sub_addr == endpoints["hub_sub_addr"]
        assert config.hub_push_addr == endpoints["hub_push_addr"]


def _stub_app(sample, monkeypatch):
    package, entry_point = {
        "conversation-example": ("conversation_example", "run_conversation"),
        "lab-instrument-monitoring": ("lab_instrument_monitoring", "monitor_instruments"),
        "procedure-capture-guide": ("procedure_capture_guide", "capture_or_guide"),
        "simple-vlm-example": ("simple_vlm_example", "answer_visual_questions"),
        "tea-making-sample": ("tea_making_sample", "run_tea_workflow"),
        "xr-render-demo": ("xr_render_demo", "run_xr_demo"),
    }[sample._BASE.name]
    monkeypatch.syspath_prepend(str(sample._BASE))
    app = importlib.import_module(f"{package}.app")
    run_app = AsyncMock()
    monkeypatch.setattr(app, entry_point, run_app)
    return run_app


def _stub_stack(sample, monkeypatch, inspect_processes):
    @asynccontextmanager
    async def stack(processes, **kwargs):
        inspect_processes(processes, **kwargs)
        yield

    monkeypatch.setattr(sample, "run_stack", stack)


def _capture_launches(sample, monkeypatch):
    launches = []
    monkeypatch.setattr(sample, "setup_logging", lambda *args, **kwargs: None)
    _stub_app(sample, monkeypatch)
    _stub_stack(sample, monkeypatch, launches.append)
    if sample._BASE.name == "xr-render-demo":
        monkeypatch.setattr(sample, "_ensure_lovr_bin", AsyncMock())
        monkeypatch.setattr(sample, "_ensure_web_vendor", AsyncMock())
        monkeypatch.setattr(sample, "read_device_profile", lambda path: "webrtc")
    return launches


@pytest.mark.parametrize("sample_name", ["tea-making-sample", "lab-instrument-monitoring"])
async def test_sample_run_passes_capture_and_preserves_web_event_option(
    sample_name: str, monkeypatch: pytest.MonkeyPatch,
) -> None:
    sample = _load_module(
        f"service_layout_{sample_name.replace('-', '_')}_capture_run",
        f"agent-samples/{sample_name}/main.py",
    )
    launches = []
    monkeypatch.setattr(sample, "setup_logging", lambda *args, **kwargs: None)
    app = _stub_app(sample, monkeypatch)
    _stub_stack(sample, monkeypatch, lambda processes, **kwargs: launches.append(processes))
    await sample.main(["--session-recording", "--expose-web-events"])
    processes = launches.pop()
    assert app.await_args.args[0].web_events_host == "0.0.0.0"
    assert [process.name for process in processes][:2] == ["hub", "capture"]
    await sample.main([])
    processes = launches.pop()
    assert app.await_args.args[0].web_events_host == "127.0.0.1"
    assert "capture" not in [process.name for process in processes]


@pytest.mark.parametrize("sample_name, extra", [
    ("conversation-example", []),
    ("conversation-example", ["--session-recording"]),
    ("simple-vlm-example", []),
    ("simple-vlm-example", ["--session-recording"]),
    ("xr-render-demo", []),
    ("xr-render-demo", ["--session-recording"]),
    ("tea-making-sample", ["--session-recording", "--expose-web-events"]),
    ("lab-instrument-monitoring", ["--session-recording", "--expose-web-events"]),
    ("procedure-capture-guide", []),
    ("procedure-capture-guide", ["--output-root", "evidence"]),
    ("procedure-capture-guide", ["--mode", "guide", "example-guides/tea-making/guide.yaml"]),
    ("procedure-capture-guide", ["--session-recording"]),
    ("procedure-capture-guide", ["--output-root", "evidence", "--session-recording"]),
    ("procedure-capture-guide", ["--mode", "guide", "example-guides/tea-making/guide.yaml", "--session-recording"]),
])
@pytest.mark.parametrize("relative", [False, True])
async def test_sample_selects_deployment_hub_config(sample_name, extra, relative, tmp_path, monkeypatch):
    sample = _load_module(f"hub_selection_{sample_name.replace('-', '_')}", f"agent-samples/{sample_name}/main.py")
    selected = tmp_path / "customer" / "hub.yaml"
    selected.parent.mkdir()
    selected.write_text("web_server_port: 9443\n")
    original = (sample._BASE / "yaml/device_io_hub.yaml").read_bytes()
    launches = []
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sample, "setup_logging", lambda *args, **kwargs: None)
    _stub_app(sample, monkeypatch)
    _stub_stack(sample, monkeypatch, lambda processes, **kwargs: launches.append(processes))
    if sample_name == "xr-render-demo":
        monkeypatch.setattr(sample, "read_device_profile", lambda path: "webrtc")
        monkeypatch.setattr(sample, "_ensure_web_vendor", AsyncMock())
        monkeypatch.setattr(sample, "_ensure_lovr_bin", AsyncMock())

    await sample.main(extra)
    argument = selected.relative_to(tmp_path) if relative else selected
    await sample.main([*extra, "--hub-config", str(argument)])
    defaults, configured = launches
    default_hub = next(p for p in defaults if p.name == "hub")
    assert default_hub.config == sample._BASE / "yaml/device_io_hub.yaml"
    assert next(p for p in configured if p.name == "hub").config == selected
    assert [(p.name, p.command) for p in configured] == [
        (p.name, p.command) for p in defaults
    ]
    assert (sample._BASE / "yaml/device_io_hub.yaml").read_bytes() == original
    assert selected.read_text() == "web_server_port: 9443\n"


@pytest.mark.parametrize("sample_name, extra", [
    ("conversation-example", []),
    ("conversation-example", ["--session-recording"]),
    ("simple-vlm-example", []),
    ("xr-render-demo", []),
    ("tea-making-sample", []),
    ("lab-instrument-monitoring", []),
    ("procedure-capture-guide", []),
    ("procedure-capture-guide", ["--output-root", "evidence"]),
    ("procedure-capture-guide", ["--mode", "guide", "Tea Making"]),
    ("procedure-capture-guide", ["--session-recording"]),
    ("procedure-capture-guide", ["--output-root", "evidence", "--session-recording"]),
    ("procedure-capture-guide", ["--mode", "guide", "Tea Making", "--session-recording"]),
])
@pytest.mark.parametrize("port", [None, 8093])
async def test_sample_passes_explicit_health_port(sample_name, extra, port, monkeypatch, tmp_path):
    sample = _load_module(f"health_selection_{sample_name.replace('-', '_')}", f"agent-samples/{sample_name}/main.py")
    events = []
    app_ready = tmp_path / "app.ready" if port is not None else None
    monkeypatch.setattr(sample, "setup_logging", lambda *args, **kwargs: None)

    @contextmanager
    def health(health_port):
        assert health_port == port
        events.append("health started")

        @asynccontextmanager
        async def mark_ready():
            yield app_ready
            events.append("readiness cleared")

        yield mark_ready
        events.append("health stopped")

    @asynccontextmanager
    async def launch(processes):
        assert ("capture" in [process.name for process in processes]) == ("--session-recording" in extra)
        events.append("services ready")
        yield
        events.append("services stopped")

    async def run_app(config, *, ready_file, _log_file):
        assert config.models_config.is_file()
        assert config.models_config.parent == sample._BASE / "yaml"
        assert ready_file == app_ready
        events.append("app ran")

    app = _stub_app(sample, monkeypatch)
    app.side_effect = run_app
    monkeypatch.setattr(sample, "run_stack", launch)
    monkeypatch.setattr(sample, "serve_readiness", health)
    if sample_name == "xr-render-demo":
        monkeypatch.setattr(sample, "read_device_profile", lambda path: "webrtc")
        monkeypatch.setattr(sample, "_ensure_web_vendor", AsyncMock())
        monkeypatch.setattr(sample, "_ensure_lovr_bin", AsyncMock())
    assert sample.parse_args([]).health_port is None
    with pytest.raises(SystemExit) as error:
        sample.parse_args(["--health-port", "invalid"])
    assert error.value.code == 2
    await sample.main([*extra, *(["--health-port", str(port)] if port is not None else [])])
    assert events == [
        "health started", "services ready", "app ran", "readiness cleared", "services stopped", "health stopped",
    ]


async def test_render_custom_hub_keeps_browser_assets_deployment_owned(tmp_path, monkeypatch):
    sample = _load_module("render_deployment_assets", "agent-samples/xr-render-demo/main.py")
    monkeypatch.setattr(sample, "setup_logging", lambda *args, **kwargs: None)
    _stub_app(sample, monkeypatch)
    monkeypatch.delenv("DEVICE_IO_HUB_NO_WEB_CLIENT", raising=False)
    config_path = tmp_path / "hub.yaml"
    config_path.write_text("enable_web_server: true\nweb_client_dir: portal\n")

    def launch(processes):
        assert processes[0].config == config_path
        assert Path(load_hub_config(config_path).web_client_dir) == tmp_path / "portal"

    _stub_stack(sample, monkeypatch, launch)
    monkeypatch.setattr(sample, "_ensure_lovr_bin", AsyncMock())
    monkeypatch.setattr(sample, "read_device_profile", lambda _: pytest.fail("deployment owns browser configuration"))
    monkeypatch.setattr(sample, "_ensure_web_vendor", lambda *_: pytest.fail("unexpected browser build"))
    await sample.main(["--hub-config", str(config_path)])


def test_hub_configuration_web_client_paths_resolve(monkeypatch) -> None:
    from device_io_hub._config_loader import load_config

    reference_path = _HUB_PROJECT / "device_io_hub.yaml"
    monkeypatch.setattr(
        sys,
        "argv",
        ["device_io_hub", "--config", str(reference_path)],
    )
    reference = load_config()
    assert Path(reference.web_client_dir) == _ROOT / "client-samples" / "web"

    config_paths = sorted(
        (_ROOT / "agent-samples").glob("*/yaml/device_io_hub.yaml")
    )
    assert {path.parents[1].name for path in config_paths} == _SAMPLES
    for config_path in config_paths:
        config = yaml.safe_load(config_path.read_text())
        sample = config_path.parents[1].name
        assert (config_path.parent / config["web_client_dir"]).resolve() == (
            _ROOT / "client-samples" / ("web-xr" if sample == "xr-render-demo" else "web")
        )


@pytest.mark.parametrize("profile", ["auto-webrtc", "auto-native"])
async def test_render_default_hub_serves_the_selected_browser_profile(profile, monkeypatch) -> None:
    monkeypatch.setenv("DEVICE_IO_HUB_NO_WEB_CLIENT", "0")
    sample = _load_module("render_browser_profile", "agent-samples/xr-render-demo/main.py")
    monkeypatch.setattr(sample, "setup_logging", lambda *args, **kwargs: None)
    monkeypatch.setattr(sample, "_ensure_lovr_bin", AsyncMock())
    monkeypatch.setattr(sample, "read_device_profile", lambda _: profile)
    seen = []

    web_builds = []

    async def ensure_web_vendor(build, vendor):
        web_builds.append((build, vendor))

    def launch(processes, **_kwargs):
        config_path = next(process.config for process in processes if process.name == "hub")
        assert config_path == sample._HUB_CONFIG
        web = load_hub_config(config_path).web_client_dir
        if profile == "auto-native":
            assert web == ""
        else:
            client = Path(web).resolve()
            assert client == _ROOT / "client-samples/web-xr"
            assert (client / "index.html").is_file()
            assert (client / "StreamKit/index.js").is_file()
        seen.append(config_path)

    monkeypatch.setattr(sample, "_ensure_web_vendor", ensure_web_vendor)
    _stub_app(sample, monkeypatch)
    _stub_stack(sample, monkeypatch, launch)
    await sample.main([])
    expected_builds = [(_ROOT / "client-samples/web-xr-build/build.sh", _ROOT / "client-samples/web-xr/vendor")]
    assert web_builds == (expected_builds if profile == "auto-webrtc" else [])
    assert seen == [sample._HUB_CONFIG]
    assert os.environ["DEVICE_IO_HUB_NO_WEB_CLIENT"] == "0"


def test_tracked_text_has_no_retired_service_paths() -> None:
    stale: list[tuple[str, str]] = []

    for relative in _tracked_paths():
        if relative in _ALLOWED_LEGACY_REFERENCES:
            continue
        path = _ROOT / relative
        if not path.is_file():
            continue
        data = path.read_bytes()
        if b"\0" in data:
            continue
        try:
            text = data.decode()
        except UnicodeDecodeError:
            continue
        stale.extend(
            (f"{relative}:{line_number}", legacy)
            for line_number, line in enumerate(text.splitlines(), start=1)
            for legacy in _LEGACY_PROJECTS
            if legacy in line
        )
        stale.extend(
            (f"{relative}:{line_number}", "server-runtime/")
            for line_number, line in enumerate(text.splitlines(), start=1)
            if "server-runtime/" in line
        )
        stale.extend(
            (f"{relative}:{line_number}", legacy)
            for line_number, line in enumerate(text.splitlines(), start=1)
            for legacy in _RETIRED_AGENT_SDK_REFERENCES
            if legacy in line
        )
    assert not stale, f"retired service paths remain: {stale}"


def _legacy_service_roots(text: str) -> list[str]:
    return [
        legacy
        for legacy in ("server-runtime/", "ai-services/", "../cloudxr-runtime")
        if re.search(rf"(?<![\w-]){re.escape(legacy)}", text)
    ]


def test_manifests_and_ci_have_no_legacy_service_roots() -> None:
    stale: list[tuple[str, str]] = []
    for relative in _tracked_paths():
        if not (
            relative.name == "pyproject.toml"
            or relative.parts[0] == ".github"
            or relative in {Path("ruff.toml"), Path("sonar-project.properties")}
        ):
            continue
        text = (_ROOT / relative).read_text()
        stale.extend(
            (str(relative), legacy)
            for legacy in _legacy_service_roots(text)
        )

    assert not stale, f"legacy service roots remain in manifests or CI: {stale}"


@pytest.mark.parametrize("reference,retired", [
    ("ai-services/vlm-server", True),
    ("../ai-services/vlm-server", True),
    ("../../server-runtime/worker", True),
    ("../cloudxr-runtime", True),
    ("services/xr-ai-services/**/*.py", False),
    ("../services/xr-ai-services", False),
    ("../services/cloudxr-runtime", False),
])
def test_legacy_service_root_check_matches_path_components(reference, retired):
    assert bool(_legacy_service_roots(f'path: "{reference}"\n')) is retired


def test_developer_samples_import_public_xr_ai_apis() -> None:
    for path in _tracked_paths():
        if path.parts[0] != "agent-samples" or path.suffix != ".py":
            continue
        for node in ast.walk(ast.parse((_ROOT / path).read_text())):
            if isinstance(node, ast.ImportFrom) and node.module:
                modules = [node.module]
                if node.module.startswith("xr_ai_"):
                    assert not any(alias.name.startswith("_") for alias in node.names), path
            elif isinstance(node, ast.Import):
                modules = [alias.name for alias in node.names]
            else:
                continue
            for module in modules:
                if module.startswith("xr_ai_"):
                    assert not any(part.startswith("_") for part in module.split(".")), (path, module)
