# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Docker configuration and foreground ownership tests."""

from __future__ import annotations

import json
import os
import signal
import socket
import subprocess
import threading
import time
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from xr_ai_vllm import _docker
from xr_ai_vllm._docker import (
    _already_logged_in,
    _LogStreamer,
    _registry_for,
    build_create_argv,
    run,
)

_EARLY_CUDA_ALLOCATION_FAILURE = (
    'File "/opt/vllm/vllm/v1/worker/gpu_worker.py", line 282, in init_device\n'
    "  self.init_snapshot = MemorySnapshot(device=self.device)\n"
    'File "/opt/vllm/vllm/utils/mem_utils.py", line 108, in measure\n'
    "  self.free_memory, self.total_memory = current_platform.mem_get_info(device)\n"
    "torch.AcceleratorError: CUDA error: out of memory\n"
    "cudaErrorMemoryAllocation\n"
)


class TestRegistryFor:
    def test_nvcr_registry(self):
        assert _registry_for("nvcr.io/nvidia/vllm:26.04-py3") == "nvcr.io"

    def test_unqualified_name_no_registry(self):
        # A bare name with no slash and no dot/colon in the first component.
        assert _registry_for("myimage") is None

    def test_registry_with_port(self):
        # host:port/image has a colon in the first segment
        assert _registry_for("localhost:5000/myimage:latest") == "localhost:5000"

    def test_tagged_unqualified_name_no_registry(self):
        # A bare image with a tag must not be misread as a registry just
        # because the tag's `:` looks like a host:port marker.
        assert _registry_for("myimage:latest") is None

    def test_namespace_no_registry(self):
        # slash present but first segment has no dot or colon — Docker Hub library namespace
        assert _registry_for("library/myimage") is None

    def test_tagged_namespace_no_registry(self):
        # same as above with an explicit tag — still not a registry reference
        assert _registry_for("library/myimage:latest") is None


class TestAlreadyLoggedIn:
    @pytest.fixture(autouse=True)
    def default_docker_config(self, monkeypatch):
        monkeypatch.delenv("DOCKER_CONFIG", raising=False)

    def test_no_docker_config(self, tmp_path, monkeypatch):
        monkeypatch.setattr("xr_ai_vllm._docker._DOCKER_CONFIG", tmp_path / "config.json")
        assert not _already_logged_in("nvcr.io")

    def test_registry_in_auths(self, tmp_path, monkeypatch):
        cfg = tmp_path / "config.json"
        cfg.write_text(json.dumps({"auths": {"nvcr.io": {"auth": "dG9rZW4="}}}))
        monkeypatch.setattr("xr_ai_vllm._docker._DOCKER_CONFIG", cfg)
        assert _already_logged_in("nvcr.io")

    def test_other_registry_not_present(self, tmp_path, monkeypatch):
        cfg = tmp_path / "config.json"
        cfg.write_text(json.dumps({"auths": {"docker.io": {}}}))
        monkeypatch.setattr("xr_ai_vllm._docker._DOCKER_CONFIG", cfg)
        assert not _already_logged_in("nvcr.io")

    def test_corrupt_config_returns_false(self, tmp_path, monkeypatch):
        cfg = tmp_path / "config.json"
        cfg.write_text("not json{{{")
        monkeypatch.setattr("xr_ai_vllm._docker._DOCKER_CONFIG", cfg)
        assert not _already_logged_in("nvcr.io")

    def test_isolated_config_logs_in_despite_global_auth(self, tmp_path, monkeypatch):
        global_config = tmp_path / "global" / "config.json"
        global_config.parent.mkdir()
        global_config.write_text(json.dumps({"auths": {"nvcr.io": {}}}))
        monkeypatch.setattr(_docker, "_DOCKER_CONFIG", global_config)
        isolated_config = tmp_path / "isolated"
        isolated_config.mkdir()
        monkeypatch.setenv("DOCKER_CONFIG", str(isolated_config))
        monkeypatch.setenv("NGC_API_KEY", "nvapi-test")
        monkeypatch.setattr(_docker, "_LOGIN_DONE", set())

        with patch("xr_ai_vllm._docker.subprocess.run") as login:
            login.return_value.returncode = 0
            _docker._maybe_ngc_login("nvcr.io/nim/meta/llama-3.1-8b-instruct:2.0.10")

        login.assert_called_once_with(
            ["docker", "login", "nvcr.io", "-u", "$oauthtoken", "--password-stdin"],
            input=b"nvapi-test",
            stdout=_docker.subprocess.DEVNULL,
            stderr=_docker.subprocess.PIPE,
            check=False,
            timeout=4,
        )

    def test_login_cache_is_scoped_to_docker_config(self, tmp_path, monkeypatch):
        config_a = tmp_path / "config-a"
        config_b = tmp_path / "config-b"
        config_a.mkdir()
        config_b.mkdir()
        monkeypatch.setenv("NGC_API_KEY", "nvapi-test")
        monkeypatch.setattr(_docker, "_LOGIN_DONE", set())
        image = "nvcr.io/nim/meta/llama-3.1-8b-instruct:2.0.10"

        with patch("xr_ai_vllm._docker.subprocess.run") as login:
            login.return_value.returncode = 0
            monkeypatch.setenv("DOCKER_CONFIG", str(config_a))
            _docker._maybe_ngc_login(image)
            assert login.call_count == 1

            monkeypatch.setenv("DOCKER_CONFIG", str(config_b))
            _docker._maybe_ngc_login(image)
            assert login.call_count == 2

            _docker._maybe_ngc_login(image)
            assert login.call_count == 2


class TestBuildCreateArgv:
    def _base_kwargs(self, tmp_path: Path) -> dict:
        return dict(
            image="nvcr.io/nvidia/vllm:26.04-py3",
            container_name="xr-ai-vllm-vlm",
            model_cache=tmp_path / "models",
            hf_token="tok123",
            cuda_visible_devices=None,
            extra_env=None,
            extra_pip=None,
            vllm_argv=["vllm", "serve", "my-model", "--host", "0.0.0.0", "--port", "8100"],
        )

    def test_contains_docker_create(self, tmp_path):
        argv = build_create_argv(**self._base_kwargs(tmp_path))
        assert argv[0] == "docker"
        assert argv[1:3] == ["create", "--pull=never"]

    def test_labels_new_container_only_under_test_session(self, monkeypatch, tmp_path):
        monkeypatch.delenv(_docker.TEST_SESSION_ENV, raising=False)
        plain = build_create_argv(**self._base_kwargs(tmp_path))
        monkeypatch.setenv(_docker.TEST_SESSION_ENV, "mine")
        tagged = build_create_argv(**self._base_kwargs(tmp_path))
        label = f"{_docker.TEST_SESSION_LABEL}=mine"
        assert label not in plain
        assert tagged[tagged.index(label) - 1] == "--label"

    def test_container_name_present(self, tmp_path):
        argv = build_create_argv(**self._base_kwargs(tmp_path))
        assert "--name" in argv
        idx = argv.index("--name")
        assert argv[idx + 1] == "xr-ai-vllm-vlm"

    def test_network_host(self, tmp_path):
        argv = build_create_argv(**self._base_kwargs(tmp_path))
        assert "--network" in argv
        assert argv[argv.index("--network") + 1] == "host"

    def test_nvidia_runtime_all_gpus_when_no_cuda_filter(self, tmp_path):
        # nvidia runtime (not legacy --gpus) so the launch works under both
        # legacy and CDI toolkit modes; "all" requests every GPU.
        argv = build_create_argv(**self._base_kwargs(tmp_path))
        assert "--gpus" not in argv
        assert argv[argv.index("--runtime") + 1] == "nvidia"
        env_flags = [argv[i + 1] for i, a in enumerate(argv) if a == "-e"]
        assert "NVIDIA_VISIBLE_DEVICES=all" in env_flags

    def test_cuda_visible_devices_applied(self, tmp_path):
        kwargs = self._base_kwargs(tmp_path)
        kwargs["cuda_visible_devices"] = "0,1"
        argv = build_create_argv(**kwargs)
        assert argv[argv.index("--runtime") + 1] == "nvidia"
        env_flags = [argv[i + 1] for i, a in enumerate(argv) if a == "-e"]
        assert "NVIDIA_VISIBLE_DEVICES=0,1" in env_flags

    def test_hf_token_passed_by_name_only(self, tmp_path):
        kwargs = self._base_kwargs(tmp_path)
        kwargs["hf_token"] = "hf_secret"
        argv = build_create_argv(**kwargs)
        # Name-only -e keeps the token off the ps-visible argv.
        assert "HF_TOKEN" in argv
        assert not any("hf_secret" in a for a in argv)

    def test_no_hf_token_when_none(self, tmp_path):
        kwargs = self._base_kwargs(tmp_path)
        kwargs["hf_token"] = None
        argv = build_create_argv(**kwargs)
        env_flags = [argv[i + 1] for i, a in enumerate(argv) if a == "-e"]
        assert not any(f.startswith("HF_TOKEN=") for f in env_flags)

    def test_extra_env_included(self, tmp_path):
        kwargs = self._base_kwargs(tmp_path)
        kwargs["extra_env"] = {"MY_VAR": "my_val"}
        argv = build_create_argv(**kwargs)
        env_flags = [argv[i + 1] for i, a in enumerate(argv) if a == "-e"]
        assert any(f == "MY_VAR=my_val" for f in env_flags)

    def test_xet_high_performance_enabled_by_default(self, tmp_path, monkeypatch):
        monkeypatch.delenv("HF_XET_HIGH_PERFORMANCE", raising=False)
        monkeypatch.delenv("HF_HUB_DISABLE_XET", raising=False)
        monkeypatch.delenv("HF_HUB_ENABLE_HF_TRANSFER", raising=False)
        argv = build_create_argv(**self._base_kwargs(tmp_path))
        env_flags = [argv[i + 1] for i, a in enumerate(argv) if a == "-e"]
        assert "HF_XET_HIGH_PERFORMANCE=1" in env_flags
        assert not any("HF_HUB_ENABLE_HF_TRANSFER" in flag for flag in env_flags)

    def test_xet_high_performance_forwards_host_override(self, tmp_path, monkeypatch):
        monkeypatch.setenv("HF_XET_HIGH_PERFORMANCE", "0")
        argv = build_create_argv(**self._base_kwargs(tmp_path))
        env_flags = [argv[i + 1] for i, a in enumerate(argv) if a == "-e"]
        assert "HF_XET_HIGH_PERFORMANCE=0" in env_flags

    @pytest.mark.parametrize(
        ("name", "value"),
        [
            ("HF_HUB_DISABLE_XET", "1"),
            ("HF_HUB_ENABLE_HF_TRANSFER", "1"),
        ],
    )
    def test_forwards_host_download_override(
        self, tmp_path, monkeypatch, name, value
    ):
        monkeypatch.setenv(name, value)
        argv = build_create_argv(**self._base_kwargs(tmp_path))
        env_flags = [argv[i + 1] for i, a in enumerate(argv) if a == "-e"]
        assert f"{name}={value}" in env_flags

    def test_extra_env_overrides_host_download_setting(
        self, tmp_path, monkeypatch
    ):
        monkeypatch.setenv("HF_XET_HIGH_PERFORMANCE", "1")
        kwargs = self._base_kwargs(tmp_path)
        kwargs["extra_env"] = {"HF_XET_HIGH_PERFORMANCE": "0"}
        argv = build_create_argv(**kwargs)
        env_flags = [argv[i + 1] for i, a in enumerate(argv) if a == "-e"]
        assert "HF_XET_HIGH_PERFORMANCE=0" in env_flags
        assert "HF_XET_HIGH_PERFORMANCE=1" not in env_flags

    def test_model_cache_volume_mounted(self, tmp_path):
        kwargs = self._base_kwargs(tmp_path)
        argv = build_create_argv(**kwargs)
        cache = str(kwargs["model_cache"])
        assert "-v" in argv
        idx = argv.index("-v")
        assert argv[idx + 1] == f"{cache}:{cache}"

    def test_image_present(self, tmp_path):
        argv = build_create_argv(**self._base_kwargs(tmp_path))
        assert "nvcr.io/nvidia/vllm:26.04-py3" in argv

    def test_shell_overrides_image_entrypoint(self, tmp_path):
        kwargs = self._base_kwargs(tmp_path)
        image = "vllm/vllm-openai:v0.20.0"
        kwargs["image"] = image
        argv = build_create_argv(**kwargs)
        image_index = argv.index(image)
        assert argv[image_index - 2 : image_index] == ["--entrypoint", "/bin/bash"]
        assert argv[image_index + 1] == "-c"

    def test_resolves_cached_snapshot_before_any_hub_bootstrap(self, tmp_path):
        bash_cmd = build_create_argv(**self._base_kwargs(tmp_path))[-1]
        local = bash_cmd.index(" local my-model")
        assert local < bash_cmd.index("import hf_xet") < bash_cmd.index(" download my-model")
        assert bash_cmd.endswith(
            'vllm serve "$model_path" --served-model-name my-model '
            "--host 0.0.0.0 --port 8100"
        )

    def test_bootstraps_xet_stack_before_download(self, tmp_path):
        argv = build_create_argv(**self._base_kwargs(tmp_path))
        bash_cmd = argv[-1]
        assert bash_cmd.count("import hf_xet") == 2
        assert "huggingface_hub.file_download import xet_get" in bash_cmd
        assert "python3 -m pip install -q" in bash_cmd
        assert _docker._HF_XET_REQUIREMENT in bash_cmd
        assert "huggingface-hub>=" not in bash_cmd
        assert bash_cmd.index("import hf_xet") < bash_cmd.index(" download my-model")

    def test_skips_xet_bootstrap_when_disabled_in_extra_env(self, tmp_path):
        kwargs = self._base_kwargs(tmp_path)
        kwargs["extra_env"] = {"HF_HUB_DISABLE_XET": "1"}
        argv = build_create_argv(**kwargs)
        env_flags = [argv[i + 1] for i, arg in enumerate(argv) if arg == "-e"]
        bash_cmd = argv[-1]
        assert "HF_HUB_DISABLE_XET=1" in env_flags
        assert "import hf_xet" not in bash_cmd
        assert _docker._HF_XET_REQUIREMENT not in bash_cmd
        assert " download my-model" in bash_cmd

    def test_forwards_explicit_offline_mode(self, tmp_path, monkeypatch):
        monkeypatch.setenv("HF_HUB_OFFLINE", "1")
        monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")

        argv = build_create_argv(**self._base_kwargs(tmp_path))
        env_flags = [argv[i + 1] for i, arg in enumerate(argv) if arg == "-e"]

        assert "HF_HUB_OFFLINE=1" in env_flags
        assert "TRANSFORMERS_OFFLINE=1" in env_flags

    def test_keeps_explicit_served_model_name(self, tmp_path):
        kwargs = self._base_kwargs(tmp_path)
        kwargs["vllm_argv"] = [*kwargs["vllm_argv"], "--served-model-name=alias"]

        bash_cmd = build_create_argv(**kwargs)[-1]

        assert bash_cmd.count("--served-model-name") == 1
        assert bash_cmd.endswith("--served-model-name=alias")

    def test_extra_pip_uses_no_build_isolation(self, tmp_path):
        # mamba-ssm and causal-conv1d both `import torch` from setup.py at
        # config time — pip's default isolated build env has no torch and
        # the source build aborts. The extra_pip install path must pass
        # --no-build-isolation so the build sees the container's torch.
        kwargs = self._base_kwargs(tmp_path)
        kwargs["extra_pip"] = ["mamba-ssm", "causal-conv1d"]
        argv = build_create_argv(**kwargs)
        bash_cmd = argv[-1]
        assert "python3 -m pip install -q" in bash_cmd
        assert "pip install -q --no-build-isolation mamba-ssm causal-conv1d" in bash_cmd
        assert bash_cmd.index("python3 -m pip install -q") < bash_cmd.index(
            "pip install -q --no-build-isolation"
        )


class _FakeLogProc:
    """Stands in for the `docker logs -f` Popen inside _LogStreamer."""

    def __init__(self):
        self._done = threading.Event()

    def wait(self, timeout=None):
        self._done.wait(timeout)
        return 0

    def poll(self):
        return 0 if self._done.is_set() else None

    def terminate(self):
        self._done.set()

    kill = terminate


def _wait_for(predicate, timeout_s=5.0):
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.02)
    return False


class TestLogStreamer:
    def _make(self, monkeypatch, tmp_path, *, since=None):
        attached: list[_FakeLogProc] = []
        monkeypatch.setattr(
            "xr_ai_vllm._docker._container_log_path",
            lambda name: tmp_path / f"{name}.log",
        )

        def _fake_attach(self):
            proc = _FakeLogProc()
            attached.append(proc)
            return proc

        monkeypatch.setattr(_LogStreamer, "_attach", _fake_attach)
        return _LogStreamer("fake-container", since=since), attached

    def test_reattaches_after_streamer_exit(self, monkeypatch, tmp_path):
        streamer, attached = self._make(monkeypatch, tmp_path)
        try:
            assert _wait_for(lambda: len(attached) == 1)
            attached[0].terminate()  # simulate "docker logs -f" dying
            assert _wait_for(lambda: len(attached) == 2)
        finally:
            streamer.stop()

    def test_stop_terminates_streamer(self, monkeypatch, tmp_path):
        streamer, attached = self._make(monkeypatch, tmp_path)
        assert _wait_for(lambda: len(attached) == 1)
        streamer.stop()
        assert attached[0].poll() is not None
        assert not streamer._thread.is_alive()

    def test_reattach_passes_since(self, monkeypatch, tmp_path):
        """A re-attach must not replay the container log from the start."""
        streamer, attached = self._make(monkeypatch, tmp_path)
        try:
            assert _wait_for(lambda: len(attached) == 1)
            assert streamer._since is None
            attached[0].terminate()
            assert _wait_for(lambda: len(attached) == 2)
            assert streamer._since is not None
        finally:
            streamer.stop()

    def test_reattach_never_replays_before_attempt_boundary(
        self, monkeypatch, tmp_path,
    ):
        boundary = "2099-01-01T00:00:00+00:00"
        streamer, attached = self._make(
            monkeypatch,
            tmp_path,
            since=boundary,
        )
        try:
            assert _wait_for(lambda: len(attached) == 1)
            attached[0].terminate()
            assert _wait_for(lambda: len(attached) == 2)
            assert streamer._since == boundary
        finally:
            streamer.stop()

    def test_unwritable_log_path_ends_supervisor(self, monkeypatch, tmp_path):
        monkeypatch.setattr(
            "xr_ai_vllm._docker._container_log_path",
            lambda name: tmp_path / "missing-dir" / f"{name}.log",
        )
        streamer = _LogStreamer("fake-container")
        assert _wait_for(lambda: not streamer._thread.is_alive())
        streamer.stop()

    def test_popen_oserror_ends_supervisor(self, monkeypatch, tmp_path):
        monkeypatch.setattr(
            "xr_ai_vllm._docker._container_log_path",
            lambda name: tmp_path / f"{name}.log",
        )
        monkeypatch.setattr(
            "xr_ai_vllm._docker.subprocess.Popen",
            lambda *a, **kw: (_ for _ in ()).throw(OSError("no fds")),
        )
        streamer = _LogStreamer("fake-container")
        assert _wait_for(lambda: not streamer._thread.is_alive())
        streamer.stop()


def test_post_mortem_is_scoped_to_current_attempt(tmp_path):
    log_path = tmp_path / "container.log"
    started_at = "2026-09-02T18:28:21.123456789Z"
    result = MagicMock(stdout=b"current failure\n", stderr=b"")

    with patch("xr_ai_vllm._docker.subprocess.run", return_value=result) as run:
        _docker._append_post_mortem(
            "some-name",
            log_path,
            since=started_at,
        )

    run.assert_called_once_with(
        [
            "docker",
            "logs",
            "--since",
            started_at,
            "--tail",
            "200",
            "some-name",
        ],
        capture_output=True,
        check=False,
        timeout=2,
    )
    assert "current failure" in log_path.read_text(encoding="utf-8")


class _FakeDocker:
    """Model containers independently from their mutable names and client calls."""

    container_id = "a" * 64
    other_id = "b" * 64

    def __init__(self, monkeypatch, tmp_path):
        self.calls: list[list[str]] = []
        self.containers: dict[str, dict] = {}
        self.create_hook = lambda: None
        self.start_hook = lambda: None
        self.remove_hook = lambda: None
        self.start_count = 0
        self.fail_removal = False
        self.fail_verification = False
        self.delay_registration = False
        self.oom_killed = False
        self.log = ""
        self.log_root = tmp_path
        monkeypatch.setenv("XR_AI_LOG_ROOT", str(tmp_path))
        monkeypatch.delenv("XR_AI_LOG_NAMESPACE", raising=False)
        monkeypatch.delenv("NGC_API_KEY", raising=False)
        monkeypatch.setattr(_docker.subprocess, "run", self.command)
        monkeypatch.setattr(_docker.subprocess, "Popen", self.follow)
        monkeypatch.setattr(_docker, "_SPARK_UMA_RETRY_DELAY_S", 0)

    def command(self, argv, **kwargs):
        assert argv[0] == "docker"
        assert 0 < kwargs["timeout"] <= 5
        cmd = argv[1:]
        self.calls.append(cmd)
        out = ""
        if cmd[0] == "version":
            out = "29.0.0"
        elif cmd[:2] == ["image", "inspect"]:
            out = "[]"
        elif cmd[0] == "create":
            name = cmd[cmd.index("--name") + 1]
            if any(container["name"] == name for container in self.containers.values()):
                return subprocess.CompletedProcess(argv, 1, "", "container name already in use")
            assert kwargs["start_new_session"]
            owner = next(label for label in cmd if label.startswith("xr-ai-vllm.owner="))
            self.containers[self.container_id] = {"name": name, "owner": owner, "running": False}
            self.create_hook()
            out = self.container_id
        elif cmd[:2] == ["container", "ls"]:
            assert "--no-trunc" in cmd
            if self.fail_verification:
                return subprocess.CompletedProcess(argv, 1, "", "daemon unavailable")
            selector = cmd[-1]
            if self.delay_registration and selector.startswith("label="):
                self.delay_registration = False
                return subprocess.CompletedProcess(argv, 0, "", "")
            out = "\n".join(
                container_id for container_id, state in self.containers.items()
                if selector in (f"label={state.get('owner')}", f"id={container_id}")
            )
        elif cmd[0] == "logs":
            assert cmd[-1] == self.container_id
            return subprocess.CompletedProcess(argv, 0, self.log.encode(), b"")
        else:
            container_id = cmd[-1]
            assert container_id == self.container_id
            state = self.containers.get(container_id)
            if state is None:
                return subprocess.CompletedProcess(argv, 1, "", "container does not exist")
            if cmd[0] == "start":
                self.start_count += 1
                state["running"] = True
                self.start_hook()
            elif cmd[0] == "inspect":
                out = str(self.oom_killed if "OOMKilled" in cmd[2] else state["running"]).lower()
            elif cmd[0] == "stop":
                state["running"] = False
            elif cmd[0] == "rm":
                self.remove_hook()
                if self.fail_removal:
                    return subprocess.CompletedProcess(argv, 1, "", "removal denied")
                del self.containers[container_id]
            else:
                pytest.fail(f"unexpected docker command {cmd}")
        return subprocess.CompletedProcess(argv, 0, out, "")

    def follow(self, argv, **kwargs):
        assert argv[:3] == ["docker", "logs", "-f"]
        assert argv[-1] == self.container_id
        kwargs["stdout"].write(self.log.encode())
        return _FakeLogProc()

    def stopped(self):
        return any(command[0] == "stop" and command[-1] == self.container_id for command in self.calls)

    def removed(self):
        return ["rm", "--force", self.container_id] in self.calls

    def add_foreign(self, name):
        self.containers[self.other_id] = {"name": name, "running": True}


def _run_kwargs(tmp_path, port):
    return dict(
        image="vllm/vllm-openai:v0.20.0",
        container_name="xr-ai-vllm-test",
        log_prefix="test",
        vllm_argv=["vllm", "serve", "model", "--gpu-memory-utilization", "0.78"],
        host="127.0.0.1",
        port=port,
        model_cache=tmp_path / "models",
        hf_token=None,
        cuda_visible_devices="1",
        extra_env=None,
        extra_pip=None,
        ready_file=tmp_path / "ready",
    )


@pytest.mark.parametrize("stage", ["create", "startup", "ready"])
@pytest.mark.parametrize("signum", [signal.SIGINT, signal.SIGTERM])
def test_owned_container_is_removed_on_signal(monkeypatch, tmp_path, unused_tcp_port, stage, signum):
    docker = _FakeDocker(monkeypatch, tmp_path)
    kwargs = _run_kwargs(tmp_path, unused_tcp_port)

    def terminate():
        os.kill(os.getpid(), signum)

    if stage == "create":
        docker.create_hook = terminate
    elif stage == "startup":
        docker.start_hook = terminate

    def health_ok(_url, **_kwargs):
        if kwargs["ready_file"].exists():
            # While the original ID remains alive, a renamed unrelated
            # container can now own its old name.
            docker.containers[docker.container_id]["name"] = "renamed-original"
            docker.add_foreign(kwargs["container_name"])
            terminate()
        return True

    monkeypatch.setattr(_docker._lifecycle, "health_ok", health_ok)
    with pytest.raises(SystemExit) as exc:
        run(**kwargs)

    assert exc.value.code == 128 + signum
    assert not kwargs["ready_file"].exists()
    assert docker.stopped() and docker.removed()
    assert docker.container_id not in docker.containers
    assert (docker.other_id in docker.containers) == (stage == "ready")


@pytest.mark.parametrize("outcome", ["removed", "delayed", "retained", "unverifiable"])
def test_shutdown_after_removal_timeout(monkeypatch, tmp_path, unused_tcp_port, outcome):
    docker = _FakeDocker(monkeypatch, tmp_path)
    kwargs = _run_kwargs(tmp_path, unused_tcp_port)
    clock = MagicMock()
    clock.monotonic.return_value = 0.0

    def advance(seconds):
        clock.monotonic.return_value += seconds
        assert clock.monotonic.return_value <= 2
        if outcome == "delayed":
            del docker.containers[docker.container_id]

    def timeout_removal():
        if outcome == "removed":
            del docker.containers[docker.container_id]
        docker.fail_verification = outcome == "unverifiable"
        raise subprocess.TimeoutExpired(["docker", "rm"], 3)

    def command(argv, **options):
        if argv[1:3] == ["container", "ls"]:
            assert argv[-1] == f"id={docker.container_id}"
            assert 0 < options["timeout"] <= 2 - clock.monotonic.return_value
        return docker.command(argv, **options)

    def health_ok(_url, **_kwargs):
        if kwargs["ready_file"].exists():
            docker.containers[docker.container_id]["name"] = "renamed-original"
            docker.add_foreign(kwargs["container_name"])
            signal.raise_signal(signal.SIGTERM)
        return True

    docker.remove_hook = timeout_removal
    clock.sleep.side_effect = advance
    monkeypatch.setattr(_docker, "time", clock)
    monkeypatch.setattr(_docker.subprocess, "run", command)
    monkeypatch.setattr(_docker._lifecycle, "health_ok", health_ok)

    if outcome in ("removed", "delayed"):
        with pytest.raises(SystemExit) as exc:
            run(**kwargs)
        assert exc.value.code == 128 + signal.SIGTERM
        assert docker.container_id not in docker.containers
    else:
        message = "daemon unavailable" if outcome == "unverifiable" else "could not remove"
        with pytest.raises(RuntimeError, match=message):
            run(**kwargs)
        assert docker.container_id in docker.containers

    assert not kwargs["ready_file"].exists()
    assert docker.stopped() and docker.containers[docker.other_id]["running"]
    assert docker.calls.count(["rm", "--force", docker.container_id]) == 1


def test_busy_port_fails_without_contacting_docker(monkeypatch, tmp_path):
    docker = _FakeDocker(monkeypatch, tmp_path)
    with socket.create_server(("127.0.0.1", 0)) as listener:
        with pytest.raises(RuntimeError, match="Address already in use"):
            run(**_run_kwargs(tmp_path, listener.getsockname()[1]))
    assert not docker.calls


def test_foreign_name_conflict_keeps_existing_container(monkeypatch, tmp_path, unused_tcp_port):
    docker = _FakeDocker(monkeypatch, tmp_path)
    kwargs = _run_kwargs(tmp_path, unused_tcp_port)
    docker.add_foreign(kwargs["container_name"])
    with pytest.raises(RuntimeError, match="container name already in use"):
        run(**kwargs)
    assert docker.containers == {docker.other_id: {"name": kwargs["container_name"], "running": True}}
    assert not docker.stopped() and not docker.removed()


@pytest.mark.parametrize("delay_registration", [False, True])
def test_lost_create_response_recovers_owned_id(
    monkeypatch, tmp_path, unused_tcp_port, delay_registration,
):
    docker = _FakeDocker(monkeypatch, tmp_path)
    kwargs = _run_kwargs(tmp_path, unused_tcp_port)
    docker.add_foreign("unrelated")
    docker.delay_registration = delay_registration

    def lose_response():
        raise subprocess.TimeoutExpired(["docker", "create"], 5)

    docker.create_hook = lose_response
    with pytest.raises(subprocess.TimeoutExpired):
        run(**kwargs)

    assert docker.removed()
    assert set(docker.containers) == {docker.other_id}


@pytest.mark.parametrize("removal_error", ["daemon unavailable", "removal denied"])
def test_cleanup_errors_surface(monkeypatch, tmp_path, unused_tcp_port, removal_error):
    docker = _FakeDocker(monkeypatch, tmp_path)
    docker.fail_removal = removal_error == "removal denied"
    docker.fail_verification = removal_error == "daemon unavailable"

    def fail_readiness(_url, **_kwargs):
        raise ValueError("readiness failed")

    monkeypatch.setattr(_docker._lifecycle, "health_ok", fail_readiness)
    with pytest.raises(RuntimeError, match=removal_error) as exc:
        run(**_run_kwargs(tmp_path, unused_tcp_port))

    assert isinstance(exc.value.__context__, ValueError)
    assert docker.removed()


def test_runtime_health_failure_requires_consecutive_misses(monkeypatch, tmp_path, unused_tcp_port):
    docker = _FakeDocker(monkeypatch, tmp_path)
    kwargs = _run_kwargs(tmp_path, unused_tcp_port)
    probes = iter([False, True, False, False])
    observed = []

    def health_ok(_url, **_kwargs):
        if not kwargs["ready_file"].exists():
            return True
        assert docker.containers[docker.container_id]["running"]
        observed.append(next(probes))
        return observed[-1]

    monkeypatch.setattr(_docker._lifecycle, "health_ok", health_ok)
    monkeypatch.setattr(_docker._lifecycle._ShutdownRequest, "wait", lambda *_: None)
    with pytest.raises(SystemExit, match="1"):
        run(**kwargs)

    assert observed == [False, True, False, False]
    assert not kwargs["ready_file"].exists()
    assert docker.removed()


def test_cleanup_accepts_container_already_removed(monkeypatch, tmp_path, unused_tcp_port):
    docker = _FakeDocker(monkeypatch, tmp_path)
    kwargs = _run_kwargs(tmp_path, unused_tcp_port)

    def remove_after_readiness(_url, **_kwargs):
        if kwargs["ready_file"].exists():
            del docker.containers[docker.container_id]
            return False
        return True

    monkeypatch.setattr(_docker._lifecycle, "health_ok", remove_after_readiness)
    monkeypatch.setattr(_docker._lifecycle._ShutdownRequest, "wait",
                        lambda *_: pytest.fail("container loss should fail immediately"))
    with pytest.raises(SystemExit, match="1"):
        run(**kwargs)
    assert not docker.containers
    assert docker.removed()


@pytest.mark.parametrize(
    ("spark", "oom_killed", "retry_count"),
    [(False, False, 0), (True, True, 0), (True, False, 1)],
)
def test_failed_startup_diagnoses_and_retries_once(
    monkeypatch, tmp_path, unused_tcp_port, caplog, spark, oom_killed, retry_count,
):
    docker = _FakeDocker(monkeypatch, tmp_path)
    docker.log = _EARLY_CUDA_ALLOCATION_FAILURE
    docker.oom_killed = oom_killed

    def crash():
        docker.containers[docker.container_id]["running"] = False

    docker.start_hook = crash
    kwargs = _run_kwargs(tmp_path, unused_tcp_port)
    with pytest.raises(SystemExit, match="1"):
        run(**kwargs, spark_uma=spark)

    assert docker.start_count == retry_count + 1
    assert not kwargs["ready_file"].exists()
    assert "failed before readiness" in caplog.text
    assert "cudaErrorMemoryAllocation" in (tmp_path / f"{kwargs['container_name']}.log").read_text()
    assert docker.stopped() and docker.removed()


def test_spark_retry_reaches_readiness_and_cleans_up_on_shutdown(monkeypatch, tmp_path, unused_tcp_port):
    docker = _FakeDocker(monkeypatch, tmp_path)
    docker.log = _EARLY_CUDA_ALLOCATION_FAILURE
    kwargs = _run_kwargs(tmp_path, unused_tcp_port)
    ready_starts = []

    def start():
        if docker.start_count == 1:
            docker.containers[docker.container_id]["running"] = False
        else:
            docker.log = ""

    def health_ok(_url, **_kwargs):
        if kwargs["ready_file"].exists():
            ready_starts.append(docker.start_count)
            signal.raise_signal(signal.SIGTERM)
        return True

    docker.start_hook = start
    monkeypatch.setattr(_docker._lifecycle, "health_ok", health_ok)
    with pytest.raises(SystemExit) as exc:
        run(**kwargs, spark_uma=True)

    assert exc.value.code == 128 + signal.SIGTERM
    assert ready_starts == [2]
    assert not kwargs["ready_file"].exists()
    assert docker.stopped() and docker.removed()
    assert docker.container_id not in docker.containers


def test_retry_start_timeout_removes_container(monkeypatch, tmp_path, unused_tcp_port):
    docker = _FakeDocker(monkeypatch, tmp_path)
    docker.log = _EARLY_CUDA_ALLOCATION_FAILURE

    def fail_start():
        if docker.start_count == 1:
            docker.containers[docker.container_id]["running"] = False
        else:
            raise subprocess.TimeoutExpired(["docker", "start", docker.container_id], 5)

    docker.start_hook = fail_start
    with pytest.raises(subprocess.TimeoutExpired):
        run(**_run_kwargs(tmp_path, unused_tcp_port), spark_uma=True)
    assert docker.start_count == 2
    assert docker.stopped() and docker.removed()


def test_signal_during_retry_delay_removes_container(monkeypatch, tmp_path, unused_tcp_port):
    docker = _FakeDocker(monkeypatch, tmp_path)
    docker.log = _EARLY_CUDA_ALLOCATION_FAILURE
    kwargs = _run_kwargs(tmp_path, unused_tcp_port)

    def crash():
        docker.containers[docker.container_id]["running"] = False

    def terminate_on_retry(shutdown, _seconds):
        os.kill(os.getpid(), signal.SIGTERM)
        shutdown.check()

    docker.start_hook = crash
    monkeypatch.setattr(_docker._lifecycle._ShutdownRequest, "wait", terminate_on_retry)
    with pytest.raises(SystemExit, match="143"):
        run(**kwargs, spark_uma=True)

    assert docker.start_count == 1
    assert docker.stopped() and docker.removed()


def test_docker_availability_reports_daemon_error(monkeypatch, caplog):
    probe = MagicMock(return_value=subprocess.CompletedProcess([], 1, "", "permission denied"))
    monkeypatch.setattr(_docker.subprocess, "run", probe)
    assert not _docker._docker_available()
    assert probe.call_count == 1
    assert "permission denied" in caplog.text


@pytest.mark.parametrize("timeout", [False, True])
@pytest.mark.parametrize("after_ready", [False, True], ids=["warmup", "runtime"])
def test_healthy_backend_survives_inconclusive_inspect(monkeypatch, tmp_path, unused_tcp_port, timeout, after_ready):
    docker = _FakeDocker(monkeypatch, tmp_path)
    kwargs = _run_kwargs(tmp_path, unused_tcp_port)
    inspect = _docker._container_state
    failures = []

    probes = []

    def transient_error(container_id, attribute):
        if attribute == "Running" and kwargs["ready_file"].exists() == after_ready and not failures:
            failures.append(container_id)
            if timeout:
                raise subprocess.TimeoutExpired("docker inspect", 2)
            return None
        return inspect(container_id, attribute)

    def healthy(_url, **_kwargs):
        if failures:
            probes.append(kwargs["ready_file"].exists())
            if probes[-1]:
                os.kill(os.getpid(), signal.SIGTERM)
        return True

    monkeypatch.setattr(_docker, "_container_state", transient_error)
    monkeypatch.setattr(_docker._lifecycle, "health_ok", healthy)
    with pytest.raises(SystemExit) as exc:
        run(**kwargs)
    assert exc.value.code == 128 + signal.SIGTERM
    assert failures == [docker.container_id]
    assert probes == ([True] if after_ready else [False, True])
    assert not kwargs["ready_file"].exists()
    assert docker.removed()
