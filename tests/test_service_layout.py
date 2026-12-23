# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Repository contracts for the final reusable-service layout."""
import ast
import importlib.util
import os.path
import subprocess
import sys
import tomllib
from pathlib import Path
from unittest.mock import Mock

import pytest
import yaml
from device_io_hub.capture.config import load_capture_config
from xr_ai_launcher import configure_sample_services

_ROOT = Path(__file__).resolve().parents[1]
_REQUIRED_SERVICES = {
    "livekit-server",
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
_SAMPLE_WEB_CLIENTS = {
    "conversation-example": _ROOT / "client-samples" / "web",
    "procedure-capture-guide": _ROOT / "client-samples" / "web",
    "lab-instrument-monitoring": _ROOT / "client-samples" / "web",
    "simple-vlm-example": _ROOT / "client-samples" / "web",
    "tea-making-sample": _ROOT / "client-samples" / "web",
    "xr-render-demo": _ROOT / "client-samples" / "web-xr",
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


def _model_cache_default(package: Path) -> str:
    defaults: list[str] = []

    for node in (
        node
        for path in package.rglob("*.py")
        for node in ast.walk(ast.parse(path.read_text()))
    ):
        if not isinstance(node, ast.Call):
            continue
        if isinstance(node.func, ast.Name) and node.func.id == "resolve_model_cache":
            defaults.extend(
                ast.literal_eval(keyword.value)
                for keyword in node.keywords
                if keyword.arg == "default"
            )
        elif (
            isinstance(node.func, ast.Attribute)
            and node.func.attr == "get"
            and len(node.args) >= 2
            and isinstance(node.args[0], ast.Constant)
            and node.args[0].value == "model_cache"
        ):
            defaults.append(ast.literal_eval(node.args[1]))
        elif (
            isinstance(node.func, ast.Name)
            and node.func.id == "_string"
            and len(node.args) >= 3
            and isinstance(node.args[1], ast.Constant)
            and node.args[1].value == "model_cache"
        ):
            defaults.append(ast.literal_eval(node.args[2]))

    assert len(defaults) == 1, f"expected one model_cache default in {package}"
    return defaults[0]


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
            for config in project.glob("*.yaml")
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


def test_xr_render_checks_the_web_xr_vendor_bundle() -> None:
    source = (_ROOT / "agent-samples/xr-render-demo/main.py").read_text()

    assert "client-samples/web-xr/vendor" in source
    assert "client-samples/web/vendor" not in source
    assert 'vendor_dir / "cloudxr-sdk.esm.mjs"' in source
    assert 'vendor_dir / "livekit-client.esm.mjs"' in source


def test_xr_render_repairs_an_incomplete_web_xr_vendor_bundle(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sample = _load_module(
        "service_layout_render_vendor_bundle",
        "agent-samples/xr-render-demo/main.py",
    )
    sample_root = tmp_path / "agent-samples" / "xr-render-demo"
    sample_root.mkdir(parents=True)
    vendor_dir = (sample_root / "../../client-samples/web-xr/vendor").resolve()
    vendor_dir.mkdir(parents=True)
    (vendor_dir / "cloudxr-sdk.esm.mjs").write_text("cloudxr")
    build_script = (
        sample_root / "../../client-samples/web-xr-build/build.sh"
    ).resolve()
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

    def fake_run(command: list[str], *, cwd: str) -> subprocess.CompletedProcess:
        calls.append(command)
        if produce_livekit:
            (vendor_dir / "livekit-client.esm.mjs").write_text("livekit")
            version_marker.write_text("6.2.0\n")
            livekit_version_marker.write_text("^2.21.0\n")
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(sample, "_BASE", sample_root)
    monkeypatch.setattr(sample.shutil, "which", lambda _command: "/usr/bin/npm")
    monkeypatch.setattr(sample.subprocess, "run", fake_run)

    sample._ensure_web_vendor()
    assert calls == [[str(build_script)]]

    calls.clear()
    sample._ensure_web_vendor()
    assert calls == []

    (vendor_dir / "livekit-client.esm.mjs").unlink()
    produce_livekit = False
    with pytest.raises(SystemExit, match="completed without producing"):
        sample._ensure_web_vendor()
    assert calls == [[str(build_script)]]


def test_xr_render_rebuilds_stale_web_xr_vendor_bundle(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sample = _load_module(
        "service_layout_render_stale_vendor_bundle",
        "agent-samples/xr-render-demo/main.py",
    )
    sample_root = tmp_path / "agent-samples" / "xr-render-demo"
    sample_root.mkdir(parents=True)
    vendor_dir = (sample_root / "../../client-samples/web-xr/vendor").resolve()
    vendor_dir.mkdir(parents=True)
    (vendor_dir / "cloudxr-sdk.esm.mjs").write_text("cloudxr-6.1")
    (vendor_dir / "livekit-client.esm.mjs").write_text("livekit")
    version_marker = vendor_dir / ".cloudxr-sdk-version"
    version_marker.write_text("6.1.0\n")
    build_script = (
        sample_root / "../../client-samples/web-xr-build/build.sh"
    ).resolve()
    build_script.parent.mkdir(parents=True)
    build_script.write_text("#!/bin/sh\n")
    (build_script.parent / ".sdk-version").write_text("6.2.0\n")
    (build_script.parent / "package.json").write_text(
        '{"dependencies":{"livekit-client":"^2.21.0"}}\n'
    )
    livekit_version_marker = vendor_dir / ".livekit-client-version"
    livekit_version_marker.write_text("^2.20.0\n")
    calls: list[list[str]] = []

    def fake_run(command: list[str], *, cwd: str) -> subprocess.CompletedProcess:
        calls.append(command)
        version_marker.write_text("6.2.0\n")
        livekit_version_marker.write_text("^2.21.0\n")
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(sample, "_BASE", sample_root)
    monkeypatch.setattr(sample.shutil, "which", lambda _command: "/usr/bin/npm")
    monkeypatch.setattr(sample.subprocess, "run", fake_run)

    sample._ensure_web_vendor()

    assert calls == [[str(build_script)]]
    assert version_marker.read_text().strip() == "6.2.0"

    calls.clear()
    sample._ensure_web_vendor()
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
        config = yaml.safe_load((project / f"{command}.yaml").read_text())

        assert metadata["project"]["name"] == package
        assert command in metadata["project"]["scripts"]
        assert config["port"] == port
        assert Path(os.path.normpath(project / config["model_cache"])) == _ROOT / "models", (
            f"{directory}: model_cache must target the repo models directory"
        )
        default = _model_cache_default(project / command)
        assert Path(os.path.normpath(project / default)) == _ROOT / "models", (
            f"{directory}: default model cache must target the repo models directory"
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


def test_standalone_livekit_project_installs_without_the_hub() -> None:
    project = _ROOT / "services/livekit-server"
    metadata = tomllib.loads((project / "pyproject.toml").read_text())["project"]
    assert metadata["scripts"] == {
        "livekit_server": "livekit_server.__main__:run",
    }
    assert "device-io-hub" not in metadata["dependencies"]
    assert (project / "livekit_server/__main__.py").is_file()

def test_standalone_frontend_installs_without_hub_or_livekit() -> None:
    project = _ROOT / "services/web-frontend"
    metadata = tomllib.loads((project / "pyproject.toml").read_text())["project"]
    assert metadata["scripts"] == {"web_frontend": "web_frontend.__main__:run"}
    assert all(not any(name in dependency for name in ("livekit", "device-io-hub", "cloudxr"))
               for dependency in metadata["dependencies"])
    assert (project / "web_frontend/__main__.py").is_file()


def test_sample_process_projects_resolve() -> None:
    simple_vlm = _load_module(
        "service_layout_simple_vlm",
        "agent-samples/simple-vlm-example/main.py",
    )
    render_demo = _load_module(
        "service_layout_render_demo",
        "agent-samples/xr-render-demo/main.py",
    )

    declarations = [
        (
            _ROOT / "agent-samples/simple-vlm-example",
            simple_vlm.PROCESSES,
        ),
        (
            _ROOT / "agent-samples/xr-render-demo",
            render_demo._build_processes(),
        ),
    ]

    for sample_root, processes in declarations:
        for process in processes:
            project = (sample_root / process.project).resolve()
            assert (project / "pyproject.toml").is_file(), (
                f"{process.name}: process project does not resolve: {project}"
            )


def test_simple_vlm_declares_livekit_hub_worker_and_frontend() -> None:
    sample = _load_module(
        "service_layout_simple_vlm",
        "agent-samples/simple-vlm-example/main.py",
    )
    assert [process.name for process in sample.PROCESSES] == ["livekit", "hub", "worker", "web-frontend"]


@pytest.mark.parametrize(
    "sample_name",
    ["simple-vlm-example", "xr-render-demo", "tea-making-sample", "lab-instrument-monitoring",
     "procedure-capture-guide"],
)
def test_sample_capture_is_opt_in_and_starts_immediately_after_hub(
    sample_name: str,
) -> None:
    sample = _load_module(
        f"service_layout_{sample_name.replace('-', '_')}_capture",
        f"agent-samples/{sample_name}/main.py",
    )
    assert sample._parser().parse_args([]).session_recording is False
    assert sample._parser().parse_args(["--session-recording"]).session_recording is True
    with pytest.raises(SystemExit) as exc:
        sample._parser().parse_args(["--capture"])
    assert exc.value.code == 2
    worker_args = (sample._WORKER_CONFIG,) if sample_name == "tea-making-sample" else ()
    defaults = sample._build_processes(*worker_args)
    assert "capture" not in [process.name for process in defaults]

    processes = sample._build_processes(*worker_args, capture=True)
    names = [process.name for process in processes]
    hub_index = names.index("hub")
    assert names[hub_index + 1] == "capture"
    assert [process for process in processes if process.name != "capture"] == defaults
    capture = processes[hub_index + 1]
    assert capture.project == "../../services/device-io-hub"
    assert capture.command == "device_io_capture"
    config = load_capture_config(sample._BASE / capture.config)
    hub = yaml.safe_load((sample._BASE / processes[hub_index].config).read_text())
    assert config.profile == "demo"
    assert config.session_mode == "participant"
    assert Path(config.out_dir) == Path(f"~/.local/share/xr-ai/captures/{sample_name}").expanduser()
    assert config.hub_sub_addr == hub.get("ipc_pub_addr", "ipc:///tmp/xr_hub_pub")
    assert config.hub_push_addr == hub.get("ipc_in_addr", "ipc:///tmp/xr_hub_in")


@pytest.mark.parametrize("sample_name", ["simple-vlm-example", "xr-render-demo"])
@pytest.mark.parametrize("enabled", [False, True])
def test_sample_run_passes_session_recording(
    sample_name: str, enabled: bool, monkeypatch: pytest.MonkeyPatch,
) -> None:
    sample = _load_module(
        f"service_layout_{sample_name.replace('-', '_')}_recording_run",
        f"agent-samples/{sample_name}/main.py",
    )
    launches = []
    monkeypatch.setattr(sample, "setup_logging", lambda *args, **kwargs: None)
    monkeypatch.setattr(sample, "run_stack", lambda processes, base, **kwargs: launches.append(processes))
    if sample_name == "xr-render-demo":
        monkeypatch.setattr(sample, "read_device_profile", lambda path: "webrtc")
        monkeypatch.setattr(sample, "_ensure_web_vendor", lambda: None)
        monkeypatch.setattr(sample, "_ensure_lovr_bin", lambda: None)

    sample.run(["--session-recording"] if enabled else [])

    assert len(launches) == 1
    names = [process.name for process in launches[0]]
    if enabled:
        assert names.count("capture") == 1
        assert names[names.index("hub") + 1] == "capture"
    else:
        assert "capture" not in names


@pytest.mark.parametrize("sample_name", ["tea-making-sample", "lab-instrument-monitoring"])
def test_sample_run_passes_capture_and_preserves_web_event_option(
    sample_name: str, monkeypatch: pytest.MonkeyPatch,
) -> None:
    sample = _load_module(
        f"service_layout_{sample_name.replace('-', '_')}_capture_run",
        f"agent-samples/{sample_name}/main.py",
    )
    launches = []
    monkeypatch.setattr(sample, "setup_logging", lambda *args, **kwargs: None)
    def capture_launch(processes, base, **kwargs):
        worker = next(process for process in processes if process.name == "worker")
        config = yaml.safe_load(Path(worker.config).read_text())
        launches.append((processes, config["web_events_host"]))

    monkeypatch.setattr(sample, "run_stack", capture_launch)
    sample.run(["--session-recording", "--expose-web-events"])
    processes, host = launches.pop()
    assert host == "0.0.0.0"
    assert [process.name for process in processes][:3] == ["livekit", "hub", "capture"]
    sample.run([])
    processes, host = launches.pop()
    assert host == "127.0.0.1"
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
def test_sample_selects_deployment_hub_config(sample_name, extra, relative, tmp_path, monkeypatch):
    sample = _load_module(f"hub_selection_{sample_name.replace('-', '_')}", f"agent-samples/{sample_name}/main.py")
    selected = tmp_path / "customer" / "hub.yaml"
    selected.parent.mkdir()
    selected.write_text("web_server_port: 9443\n")
    original = (sample._BASE / "yaml/device_io_hub.yaml").read_bytes()
    launches = []
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sample, "setup_logging", lambda *args, **kwargs: None)
    monkeypatch.setattr(sample, "run_stack", lambda processes, base, **kwargs: launches.append((processes, kwargs)))
    if sample_name == "xr-render-demo":
        monkeypatch.setattr(sample, "read_device_profile", lambda path: "webrtc")
        monkeypatch.setattr(sample, "_ensure_web_vendor", lambda: None)
        monkeypatch.setattr(sample, "_ensure_lovr_bin", lambda: None)

    sample.run(extra)
    argument = selected.relative_to(tmp_path) if relative else selected
    sample.run([*extra, "--hub-config", str(argument)])
    (defaults, default_options), (configured, configured_options) = launches
    assert configured_options == default_options
    from livekit_server.config import load_server_config

    assert defaults[0].command == "livekit_server"
    assert defaults[0].config is None
    hub = yaml.safe_load(original)
    assert hub.get("room_name", "xr-room") == load_server_config(None).room_name
    assert defaults[-1].command == "web_frontend"
    assert defaults[-1].config == ("yaml/web_frontend.yaml" if sample_name == "xr-render-demo" else None)
    services = {"livekit", "web-frontend", "cloudxr"}
    assert [p for p in configured if p.name in services] == [p for p in defaults if p.name in services]
    if sample_name == "xr-render-demo":
        assert next(p for p in defaults if p.name == "cloudxr").environment == {
            "XR_AI_CLOUDXR_EXTERNAL_WEB_SIGNALING": "1",
        }
    assert next(p for p in defaults if p.name == "hub").config == "yaml/device_io_hub.yaml"
    assert next(p for p in configured if p.name == "hub").config == selected
    assert [(p.name, p.project, p.command) for p in configured] == [
        (p.name, p.project, p.command) for p in defaults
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
def test_sample_passes_explicit_health_port(sample_name, extra, port, monkeypatch):
    sample = _load_module(f"health_selection_{sample_name.replace('-', '_')}", f"agent-samples/{sample_name}/main.py")
    launches = []
    monkeypatch.setattr(sample, "setup_logging", lambda *args, **kwargs: None)
    def launch(processes, base, **kwargs):
        assert ("capture" in [process.name for process in processes]) == ("--session-recording" in extra)
        launches.append(kwargs)

    monkeypatch.setattr(sample, "run_stack", launch)
    if sample_name == "xr-render-demo":
        monkeypatch.setattr(sample, "read_device_profile", lambda path: "webrtc")
        monkeypatch.setattr(sample, "_ensure_web_vendor", lambda: None)
        monkeypatch.setattr(sample, "_ensure_lovr_bin", lambda: None)
    assert sample._parser().parse_args([]).health_port is None
    with pytest.raises(SystemExit) as error:
        sample._parser().parse_args(["--health-port", "invalid"])
    assert error.value.code == 2
    sample.run([*extra, *(["--health-port", str(port)] if port is not None else [])])
    options, = launches
    assert options["health_port"] == port


@pytest.mark.parametrize("sample_name", sorted(_SAMPLE_WEB_CLIENTS))
def test_sample_can_select_each_service_independently(tmp_path, monkeypatch, sample_name):
    sample = _load_module(f"independent_{sample_name}", f"agent-samples/{sample_name}/main.py")
    launches = []
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sample, "setup_logging", lambda *args, **kwargs: None)
    monkeypatch.setattr(sample, "run_stack", lambda processes, base, **kwargs: launches.append((processes, kwargs)))

    if sample_name == "xr-render-demo":
        monkeypatch.setattr(sample, "read_device_profile", lambda _: "webrtc")
        monkeypatch.setattr(sample, "_ensure_lovr_bin", lambda: None)
        monkeypatch.setattr(sample, "_ensure_web_vendor", lambda: None)
    def configure(processes, base):
        assert base == sample._BASE
        return configure_sample_services(processes, tmp_path)

    monkeypatch.setattr(sample, "configure_sample_services", configure)
    settings = tmp_path / "services.toml"
    (tmp_path / "frontend.yaml").touch()
    (tmp_path / "livekit.yaml").touch()
    settings.write_text('[livekit]\nlaunch_mode = "reuse"\n[web-frontend]\nconfig = "frontend.yaml"\n')
    sample.run(["--hub-config", "hub.yaml"])
    processes, _ = launches.pop()
    by_name = {process.name: process for process in processes}
    assert by_name["livekit"].launch_mode == "reuse"
    assert by_name["hub"].config == tmp_path / "hub.yaml"
    assert by_name["web-frontend"].config == tmp_path / "frontend.yaml"

    settings.write_text('[livekit]\nconfig = "livekit.yaml"\n[web-frontend]\nlaunch_mode = "reuse"\n')
    args = ["--output-root", "evidence"] if sample_name == "procedure-capture-guide" else []
    sample.run(args)
    processes, _ = launches.pop()
    by_name = {process.name: process for process in processes}
    assert by_name["web-frontend"].launch_mode == "reuse"
    assert by_name["livekit"].config == tmp_path / "livekit.yaml"
    assert by_name["hub"].config == "yaml/device_io_hub.yaml"


def test_native_render_uses_a_frontend_without_browser_assets(monkeypatch):
    from web_frontend.config import load_config

    sample = _load_module("render_native_frontend", "agent-samples/xr-render-demo/main.py")
    captured = []
    monkeypatch.setattr(sample, "setup_logging", lambda *args, **kwargs: None)
    monkeypatch.setattr(sample, "run_stack", lambda processes, base, **kwargs: captured.append((processes, kwargs)))
    monkeypatch.setattr(sample, "read_device_profile", lambda _: "auto-native")
    monkeypatch.setattr(sample, "_ensure_lovr_bin", lambda: None)
    monkeypatch.setattr(sample, "_ensure_web_vendor", lambda: pytest.fail("native clients do not use the web app"))
    sample.run([])
    (processes, _options), = captured
    frontend = next(p for p in processes if p.name == "web-frontend")
    assert frontend.config == "yaml/native_frontend.yaml"
    config = load_config(sample._BASE / frontend.config)
    assert config.web_client_dir is None
    assert all(route.path != "/sign_in" for route in config.routes)
    assert next(process for process in processes if process.name == "cloudxr").environment == {}



@pytest.mark.parametrize(("profile", "selection", "expected", "webxr"), [
    ("auto-native", "custom.yaml", "custom.yaml", False),
    ("auto-native", "stock", "yaml/native_frontend.yaml", False),
    ("webrtc", "custom.yaml", "custom.yaml", True),
    ("webrtc", None, None, False),
])
def test_render_frontend_selection_is_independent_of_hub(tmp_path, monkeypatch, profile, selection, expected, webxr):
    sample = _load_module("render_deployment_assets", "agent-samples/xr-render-demo/main.py")
    launches = []
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sample, "setup_logging", lambda *args, **kwargs: None)
    monkeypatch.setattr(sample, "run_stack", lambda processes, base, **kwargs: launches.append(processes))
    monkeypatch.setattr(sample, "_ensure_lovr_bin", lambda: None)
    monkeypatch.setattr(sample, "read_device_profile", lambda _: profile)
    vendor = Mock()
    monkeypatch.setattr(sample, "_ensure_web_vendor", vendor)

    def configure(processes, base):
        assert base == sample._BASE
        return configure_sample_services(processes, tmp_path)

    monkeypatch.setattr(sample, "configure_sample_services", configure)
    if selection == "custom.yaml":
        (tmp_path / selection).touch()
    if selection is None:
        (tmp_path / "services.toml").write_text('[web-frontend]\nlaunch_mode = "reuse"\n')
    elif selection != "stock":
        (tmp_path / "services.toml").write_text(f'[web-frontend]\nconfig = "{selection}"\n')
    sample.run(["--hub-config", "hub.yaml"])

    processes, = launches
    transports = {p.name: p for p in processes}
    assert transports["hub"].config == tmp_path / "hub.yaml"
    if expected is None:
        assert transports["web-frontend"].launch_mode == "reuse"
    else:
        path = tmp_path / expected if expected == "custom.yaml" else expected
        assert transports["web-frontend"].config == path
    assert transports["cloudxr"].environment == ({"XR_AI_CLOUDXR_EXTERNAL_WEB_SIGNALING": "1"} if webxr else {})
    assert vendor.called is webxr


def test_render_demo_declares_application_and_transport_processes() -> None:
    sample = _load_module(
        "service_layout_render",
        "agent-samples/xr-render-demo/main.py",
    )
    assert [process.name for process in sample._build_processes()] == [
        "livekit", "hub", "cloudxr", "video-memory", "scene", "openxr-service", "worker", "web-frontend",
    ]


def test_sample_hub_projects_resolve() -> None:
    sample_projects: dict[str, str] = {}
    for main_path in sorted((_ROOT / "agent-samples").glob("*/main.py")):
        tree = ast.parse(main_path.read_text(), filename=str(main_path))
        for call in (node for node in ast.walk(tree) if isinstance(node, ast.Call)):
            if not isinstance(call.func, ast.Name) or call.func.id != "Process":
                continue
            if len(call.args) < 2:
                continue
            if (
                not isinstance(call.args[0], ast.Constant)
                or call.args[0].value != "hub"
            ):
                continue
            project = call.args[1]
            assert isinstance(project, ast.Constant) and isinstance(project.value, str)
            sample_projects[main_path.parent.name] = project.value

    assert {"simple-vlm-example", "xr-render-demo"} <= sample_projects.keys()
    for sample, project in sample_projects.items():
        sample_root = _ROOT / "agent-samples" / sample
        assert (sample_root / project).resolve() == _HUB_PROJECT


def test_browser_client_paths_resolve_in_hub_reference_and_sample_frontends(monkeypatch) -> None:
    from device_io_hub._config_loader import load_config
    from web_frontend.config import load_config as load_frontend_config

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
    assert {path.parents[1].name for path in config_paths} == _SAMPLE_WEB_CLIENTS.keys()
    for config_path in config_paths:
        sample = config_path.parents[1].name
        frontend_config = (
            config_path.with_name("web_frontend.yaml") if sample == "xr-render-demo"
            else _ROOT / "services/web-frontend/web_frontend.yaml"
        )
        assert load_frontend_config(frontend_config).web_client_dir == _SAMPLE_WEB_CLIENTS[sample]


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
            for legacy in ("server-runtime/", "ai-services/", "../cloudxr-runtime")
            if legacy in text
        )

    assert not stale, f"legacy service roots remain in manifests or CI: {stale}"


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
