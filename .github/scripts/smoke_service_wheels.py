# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise one source app with checkout and pip-installed SDKs on Linux."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import tempfile
import time
import tomllib
from email.parser import BytesParser
from http.client import HTTPConnection
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

_ROOT = Path(__file__).resolve().parents[2]
_FIXTURE = _ROOT / "tests/fixtures/wheel_hub"
_ENTRY = Path("services/device-io-hub/bin/device_io_hub")
_QUERY = """
import json
import xr_ai_launcher, xr_ai_hub
from xr_ai_sample_helpers import readiness, shutdown
import xr_ai_services
print(json.dumps([str(xr_ai_services.device_io_hub()), xr_ai_services.__file__,
                  xr_ai_launcher.__file__, xr_ai_hub.__file__,
                  readiness.__file__, shutdown.__file__]))
"""


def _run(args, cwd, env) -> str:
    result = subprocess.run(args, cwd=cwd, env=env, capture_output=True, text=True, timeout=300)
    if result.returncode:
        raise RuntimeError(f"{args[0]} failed ({result.returncode})\n{result.stdout}\n{result.stderr}")
    return result.stdout


def _snapshot(folder: Path) -> dict:
    return {
        path.relative_to(folder): (path.stat().st_mtime_ns, hashlib.sha256(path.read_bytes()).digest())
        for path in folder.rglob("*") if path.is_file()
    }


def _exercise(app: Path, env: dict, run: Path, runtime: Path, sdk: Path, source: Path, web_port: int) -> None:
    for trace in ("app.jsonl", "hub.jsonl"):
        (run / trace).unlink(missing_ok=True)
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    env = env | {"XRAI_WHEEL_HUB_HEALTH_PORT": str(port)}
    log = run / "output.log"
    with log.open("w") as stream:
        process = subprocess.Popen(
            ["uv", "run", "python", "main.py"], cwd=app, env=env,
            stdout=stream, stderr=subprocess.STDOUT,
        )
    try:
        deadline = time.monotonic() + 45
        response = run / "hub.jsonl"
        app_trace = run / "app.jsonl"
        while not (response.exists() and '"event": "response"' in response.read_text()
                   and app_trace.exists() and '"event": "ready"' in app_trace.read_text()):
            if process.poll() is not None or time.monotonic() >= deadline:
                raise RuntimeError("No Hub response:\n" + log.read_text())
            time.sleep(.05)
        health = HTTPConnection("127.0.0.1", port, timeout=5)
        try:
            health.request("GET", "/healthz")
            status = health.getresponse()
            assert status.status == 200 and json.loads(status.read()) == {"status": "ready"}
        finally:
            health.close()
        web = HTTPConnection("127.0.0.1", web_port, timeout=5)
        try:
            web.request("GET", "/")
            asset = web.getresponse()
            assert asset.status == 200 and asset.read() == (_ROOT / "client-samples/web/index.html").read_bytes()
        finally:
            web.close()
        process.send_signal(signal.SIGTERM)
        assert process.wait(timeout=25) == 0, log.read_text()
    finally:
        if process.poll() is None:
            process.terminate()
            process.wait(timeout=25)
    events = [json.loads(line) for line in response.read_text().splitlines()]
    assert [event["event"] for event in events] == ["start", "response", "stop"], events
    assert events[1]["payload"] == "pong:wheel-smoke"
    assert all(event["room"] == "wheel-smoke" and Path(event["prefix"]) == runtime for event in events)
    assert not Path(f"/proc/{events[0]['pid']}").exists(), "Hub was not reaped"
    app_events = [json.loads(line) for line in (run / "app.jsonl").read_text().splitlines()]
    assert [event["event"] for event in app_events] == ["ready", "stop"]
    assert Path(app_events[0]["prefix"]) == sdk != runtime
    for key in ("hub_client", "launcher"):
        assert Path(app_events[0][key]).is_relative_to(source)
    assert Path(events[0]["module"]).is_relative_to(runtime if source == sdk else source)
    assert not Path(f"/proc/{app_events[0]['pid']}").exists(), "app was not reaped"
    print(f"PASS uv run python main.py in {app} using {sdk}, "
          f"aggregate health, web client, echo, SIGTERM and reaping via {runtime}", flush=True)


def _requirement_names(requirements: list[str]) -> set[str]:
    return {
        re.split(r"[^\w.-]", requirement, maxsplit=1)[0].lower().replace("_", "-")
        for requirement in requirements
    }


def _local_projects(root: Path) -> dict[str, Path]:
    """Collect checkout projects reachable through local uv sources."""
    projects = {}
    pending = [root]
    while pending:
        project = pending.pop()
        manifest = tomllib.loads((project / "pyproject.toml").read_text(encoding="utf-8"))
        name = manifest["project"]["name"]
        if name in projects:
            continue
        projects[name] = project
        sources = manifest.get("tool", {}).get("uv", {}).get("sources", {})
        for dependency in _requirement_names(manifest["project"].get("dependencies", [])):
            source = sources.get(dependency, {})
            if "path" in source:
                pending.append((project / source["path"]).resolve())
    return projects


def _check_wheel(archive: ZipFile) -> str:
    metadata_path, = (name for name in archive.namelist() if name.endswith(".dist-info/METADATA"))
    metadata = BytesParser().parsebytes(archive.read(metadata_path))
    requirements = _requirement_names(metadata.get_all("Requires-Dist", []))
    assert "xr-ai-sample-helpers" not in requirements
    if metadata["Name"] == "xr-ai-launcher":
        assert "xr-ai-services" not in requirements
        assert not any("_bundle/" in name for name in archive.namelist())

    for name in archive.namelist():
        assert not {".git", ".github", "agent-samples", "xr_ai_sample_helpers", ".venv"} & set(Path(name).parts)
    return metadata["Name"]


def _smoke(wheels: Path, work: Path) -> None:
    sdk_sources = _local_projects(_ROOT / "agent-sdk/xr-ai")
    distributions = {}
    for wheel in wheels.glob("*.whl"):
        with ZipFile(wheel) as archive:
            name = _check_wheel(archive)
            metadata, = (item for item in archive.namelist() if item.endswith(".dist-info/METADATA"))
            distributions[name] = BytesParser().parsebytes(archive.read(metadata))
    assert sdk_sources.keys() <= set(distributions)
    core = distributions["xr-ai"]
    services_version = distributions["xr-ai-services"]["Version"]
    assert services_version.endswith("+hub") and core["Version"].endswith("+hub")
    assert f"xr-ai-services=={services_version}" in core.get_all("Requires-Dist")
    requirement = f'xr-ai=={core["Version"]}'
    hub_project = _ROOT / _ENTRY.parents[1]
    hub_sources = _local_projects(hub_project)
    services, = wheels.glob("xr_ai_services-*.whl")
    with ZipFile(services) as archive:
        info = archive.getinfo(f"xr_ai_services/_bundle/{_ENTRY}")
        assert (info.external_attr >> 16) & 0o111
        assert archive.read(info) == (_ROOT / _ENTRY).read_bytes()
        prefix = "xr_ai_services/_bundle/"
        helper = "services/launch_service.py"
        assert archive.read(prefix + helper) == (_ROOT / helper).read_bytes()
        runtime = _ENTRY.parents[1]
        uv_config = str(runtime / "uv.toml")
        assert archive.read(prefix + uv_config) == (_ROOT / "uv.toml").read_bytes()
        bundled = []
        for name in archive.namelist():
            if not name.startswith(prefix):
                continue
            relative = name.removeprefix(prefix)
            if relative in (helper, str(_ENTRY), uv_config):
                continue
            # The Hub-only prototype ships its own wheels, never a source checkout
            # or unrelated service payloads.
            path = Path(relative)
            assert path.parent == runtime / "wheels" and path.suffix == ".whl", name
            with ZipFile(BytesIO(archive.read(name))) as nested:
                bundled.append(_check_wheel(nested))
        assert sorted(bundled) == sorted(hub_sources)

    env = os.environ.copy()
    for key in ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV", "UV_PROJECT_ENVIRONMENT", "UV_WORKING_DIR"):
        env.pop(key, None)
    env["UV_CACHE_DIR"] = _run(["uv", "cache", "dir"], work, env).strip()
    env.update(XDG_CACHE_HOME=str(work / "cache"), XR_AI_LOG_ROOT=str(work / "logs"),
               XRAI_WHEEL_HUB_RUN_DIR=str(work), PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1")
    # Restrict the fixture to uv and the system tools. Never invoke real Docker.
    tools = work / "tools"
    tools.mkdir()
    (tools / "uv").symlink_to(shutil.which("uv"))
    docker = tools / "docker"
    docker.write_text("#!/bin/sh\nexit 99\n")
    docker.chmod(0o755)
    env["PATH"] = os.pathsep.join([str(tools), os.defpath])

    # pip must replace the path-only wheel even when its public version matches.
    ordinary = work / "ordinary"
    _run(["uv", "build", "--wheel", "--out-dir", ordinary, _ROOT / "services/xr-ai-services"], work, env)
    upgrade = work / "upgrade"
    _run(["uv", "venv", "--seed", upgrade], work, env)
    pip = [upgrade / "bin/python", "-m", "pip"]
    _run([*pip, "install", "--no-index", "--find-links", ordinary, "xr-ai-services"], work, env)
    locate = [upgrade / "bin/python", "-I", "-B", "-c", "import xr_ai_services as s; print(s.device_io_hub())"]
    plain = subprocess.run(locate, cwd=work, env=env, capture_output=True, text=True, timeout=10)
    assert plain.returncode and "Built-in service 'device_io_hub' is missing" in plain.stderr
    _run([*pip, "install", "--find-links", wheels, requirement], work, env)
    _run([*pip, "check"], work, env)
    assert Path(_run(locate, work, env).strip()).is_relative_to(upgrade)
    print("PASS pip replaced the ordinary services wheel with the Hub build", flush=True)

    checkout = work / "checkout"
    projects = sdk_sources | hub_sources
    for project in (*projects.values(), _ROOT / "client-samples/web"):
        shutil.copytree(project, checkout / project.relative_to(_ROOT), symlinks=True,
                        ignore=shutil.ignore_patterns(".venv", "uv.lock", "__pycache__", "node_modules"))
    for relative in ("uv.toml", "services/launch_service.py"):
        shutil.copy2(_ROOT / relative, checkout / relative)

    config = "".join(f"hub_{key}_addr: ipc://{work}/{path}\n" for key, path in
                     (("push", "in"), ("sub", "pub"), ("file_push", "file-in"), ("file_sub", "file-pub")))
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        web_port = probe.getsockname()[1]
    config += ("room_name: wheel-smoke\nenable_web_server: true\nenable_token_server: false\n"
               f"web_server_host: 127.0.0.1\nweb_server_port: {web_port}\nweb_server_tls: false\n")
    for mode in ("checkout", "pip", "uv"):
        installed = mode != "checkout"
        source = Path(tempfile.mkdtemp(dir=work)) if installed else checkout
        app = source / "sample"
        app.mkdir()
        shutil.copy2(_FIXTURE / "main.py", app)
        helpers = source / "sample-helpers"
        shutil.copytree(_ROOT / "agent-samples/sample-helpers", helpers,
                        ignore=shutil.ignore_patterns(".venv", "uv.lock", "__pycache__"))
        (app / "hub.yaml").write_text(config)
        sdk = app / ".venv"
        if mode == "uv":
            (app / "pyproject.toml").write_text(
                '[project]\nname = "source-app"\nversion = "0.0.1"\nrequires-python = ">=3.11,<3.15"\n'
                f'dependencies = ["{requirement}", "xr-ai-sample-helpers"]\n'
                '[tool.uv.sources]\nxr-ai-sample-helpers = {path = "../sample-helpers", editable = true}\n'
                f'[tool.uv]\nfind-links = [{json.dumps(str(wheels))}]\n'
            )
            _run(["uv", "sync"], app, env)
        else:
            if installed:
                _run(["uv", "venv", "--seed", str(sdk)], app, env)
                pip = [sdk / "bin/python", "-m", "pip"]
                _run([*pip, "install", "--find-links", wheels, requirement], app, env)
                _run([*pip, "check"], app, env)
            else:
                _run(["uv", "sync", "--project", "agent-sdk/xr-ai"], checkout,
                     env | {"UV_PROJECT_ENVIRONMENT": str(sdk)})
            _run(["uv", "pip", "install", "--python", sdk / "bin/python", "--editable", "../sample-helpers"], app, env)
        assert not shutil.which("device_io_hub", path=env["PATH"])
        result = _run([sdk / "bin/python", "-I", "-B", "-c", _QUERY], app, env)
        command, services_file, launcher_file, client_file, readiness, shutdown = map(Path, json.loads(result))
        assert readiness == helpers / "xr_ai_sample_helpers/readiness.py"
        assert shutdown == helpers / "xr_ai_sample_helpers/shutdown.py"
        expected = sdk if installed else checkout
        assert launcher_file.is_relative_to(expected) and client_file.is_relative_to(expected)
        assert services_file.is_relative_to(expected)
        assert command == (services_file.parent / "_bundle" if installed else checkout) / _ENTRY
        assert os.access(command, os.X_OK)
        before = _snapshot(sdk) if installed else None
        assert "usage: device_io_hub" in _run([command, "--help"], app, env)
        if installed:
            runtime, = (work / "cache/xr-ai/device-io-hub").glob("*/venv")
        else:
            runtime = checkout / "services/device-io-hub/.venv"
        _run([runtime / "bin/python", "-I", "-B", "-c",
              "from device_io_hub._config_loader import load_config; cfg = load_config(); "
              "assert not cfg.enable_web_server and not cfg.enable_token_server"], app, env)
        site, = (runtime / "lib").glob("python*/site-packages")
        shutil.copy2(_FIXTURE / "sitecustomize.py", site)
        created = (runtime / "pyvenv.cfg").stat().st_mtime_ns
        _exercise(app, env, work, runtime, sdk, expected, web_port)
        assert (runtime / "pyvenv.cfg").stat().st_mtime_ns == created
        if installed:
            after = _snapshot(sdk)
            changed = [str(p) for p in before.keys() | after.keys() if before.get(p) != after.get(p)]
            assert not changed, f"launch modified the installed SDK: {changed}"
            absent = "import xr_ai_services; xr_ai_services.stt_server()"
            error = subprocess.run([sdk / "bin/python", "-B", "-I", "-c", absent], env=env, cwd=app,
                                   timeout=10, text=True, capture_output=True)
            assert error.returncode and "Built-in service 'stt_server' is missing" in error.stderr
            print("PASS sample helper excluded, identical entry, warm cache, "
                  "unchanged SDK and missing-service diagnostic", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wheelhouse", type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="xrw-") as directory:
        _smoke(args.wheelhouse.resolve(), Path(directory))
