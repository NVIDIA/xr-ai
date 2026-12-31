# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Foreground lifecycle for vLLM in an NGC Docker container."""
from __future__ import annotations

import inspect
import json
import logging
import os
import re
import shlex
import subprocess
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from uuid import uuid4

from . import _diagnostics, _hf_snapshot, _lifecycle

log = logging.getLogger(__name__)

_DOCKER_CONFIG = Path.home() / ".docker" / "config.json"
_LOGIN_DONE: set[tuple[Path, str]] = set()
_OWNER_LABEL = "xr-ai-vllm.owner"
# When this env var is set, containers this module creates also carry
# ``xr-ai-test-session=<value>`` so a test harness can find and remove exactly
# the containers it launched — never ones a live launcher owns.
TEST_SESSION_ENV = "XR_AI_TEST_SESSION"
TEST_SESSION_LABEL = "xr-ai-test-session"
_HF_DOWNLOAD_ENV_KEYS = (
    "HF_XET_HIGH_PERFORMANCE",
    "HF_HUB_DISABLE_XET",
    "HF_HUB_ENABLE_HF_TRANSFER",
    "HF_HUB_OFFLINE",
    "TRANSFORMERS_OFFLINE",
)
_HF_XET_VERSION_SPEC = ">=1.1.2,<2.0.0"
_HF_XET_REQUIREMENT = f"hf-xet{_HF_XET_VERSION_SPEC}"
_HF_XET_IMPORT_CHECK = (
    "import hf_xet; "
    "from huggingface_hub.file_download import xet_get; "
    "from importlib.metadata import version; "
    "from packaging.specifiers import SpecifierSet; "
    f"assert SpecifierSet({_HF_XET_VERSION_SPEC!r}).contains(version('hf-xet'))"
)
_HF_SNAPSHOT_CODE = inspect.getsource(_hf_snapshot)
_SPARK_UMA_RETRY_DELAY_S = 10.0
_CONTAINER_LIST_TIMEOUT_S = 2.0
_DAEMON_RECHECK_INTERVAL_S = 0.5


def build_create_argv(
    *,
    image: str,
    container_name: str,
    model_cache: Path,
    hf_token: str | None,
    cuda_visible_devices: str | None,
    extra_env: dict[str, str] | None,
    extra_pip: list[str] | None,
    vllm_argv: list[str],
) -> list[str]:
    """Build the Docker container creation command for vLLM.

    The container resolves the model (``vllm_argv[2]``) and its
    ``--revision`` from the mounted cache before CUDA starts, and downloads
    it only when the cached snapshot is absent. vLLM then
    serves the snapshot directory, so it makes no Hub metadata request.
    """
    env_vars: dict[str, str] = {
        "HF_HOME": str(model_cache),
        "HF_XET_HIGH_PERFORMANCE": os.environ.get(
            "HF_XET_HIGH_PERFORMANCE", "1"
        ),
    }
    for key in _HF_DOWNLOAD_ENV_KEYS[1:]:
        if key in os.environ:
            env_vars[key] = os.environ[key]
    if extra_env:
        env_vars.update(extra_env)

    argv: list[str] = ["docker", "create", "--pull=never", "--name", container_name]
    if test_session := os.environ.get(TEST_SESSION_ENV):
        argv += ["--label", f"{TEST_SESSION_LABEL}={test_session}"]
    argv += ["--network", "host"]
    # vLLM workers communicate via /dev/shm; the default 64 MiB tmpfs is too
    # small for the KV cache shards.  --ipc host gives them the host's larger
    # shared memory namespace.
    argv += ["--ipc", "host"]

    # Request GPUs via the nvidia runtime, not the legacy `--gpus` hook.
    # Under nvidia-container-toolkit `mode = "auto"`, `--gpus` is rejected
    # whenever the toolkit auto-detects CDI mode (the prestart hook refuses
    # with "use --runtime=nvidia instead"), so it fails non-deterministically
    # across hosts. The nvidia runtime injects devices itself and works under
    # both legacy and CDI modes — don't depend on a host's mutable toolkit
    # mode. NVIDIA_VISIBLE_DEVICES takes the same comma list as
    # CUDA_VISIBLE_DEVICES, or "all".
    argv += ["--runtime", "nvidia"]
    argv += ["-e", f"NVIDIA_VISIBLE_DEVICES={cuda_visible_devices or 'all'}"]
    # The NGC image sets compute,utility,video, but set it explicitly so a
    # non-NGC image (or one with a narrower default) still gets CUDA compute.
    argv += ["-e", "NVIDIA_DRIVER_CAPABILITIES=compute,utility"]

    if hf_token:
        # Name-only passthrough keeps the token off the ps-visible argv;
        # the Docker client receives the value in its environment.
        argv += ["-e", "HF_TOKEN"]
    for key, val in env_vars.items():
        argv += ["-e", f"{key}={val}"]

    argv += ["-v", f"{model_cache}:{model_cache}"]

    # Some vLLM images default to `vllm serve`; override the entrypoint so
    # dependency checks and optional setup installs run before the server.
    argv += ["--entrypoint", "/bin/bash", image]
    xet_check = shlex.join(["python3", "-c", _HF_XET_IMPORT_CHECK])
    xet_install = shlex.join(
        ["python3", "-m", "pip", "install", "-q", _HF_XET_REQUIREMENT]
    )
    xet_disabled = env_vars.get("HF_HUB_DISABLE_XET", "").upper() in {
        "1",
        "ON",
        "YES",
        "TRUE",
    }
    model = vllm_argv[2]
    serve_args = vllm_argv[3:]
    if not any(
        arg == "--served-model-name" or arg.startswith("--served-model-name=")
        for arg in serve_args
    ):
        # vLLM names a model served from a directory after its path.
        serve_args = ["--served-model-name", model, *serve_args]

    def snapshot(mode: str) -> str:
        return shlex.join([
            "python3", "-c", _HF_SNAPSHOT_CODE,
            mode, model, _flag_value(serve_args, "--revision") or "",
        ])

    download: list[str] = []
    if not xet_disabled:
        # Images vary in their Hub/Xet stack. Repair a missing or incompatible
        # hf-xet wheel, then re-check the complete Hub integration so an
        # incapable Hub or install failure stops startup instead of falling
        # back to HTTPS.
        download.extend([f"( {xet_check} || {xet_install} )", xet_check])
    download.append(f'model_path="$({snapshot("download")})"')
    # A cache hit skips every Hub request. A miss downloads before vLLM starts
    # CUDA; any other resolver failure, including a miss under
    # HF_HUB_OFFLINE, stops startup with the resolver's error.
    resolve = (
        f'model_path="$({snapshot("local")})"\n'
        'status=$?\n'
        f'if [ "$status" -eq {_hf_snapshot.CACHE_MISS} ]; then\n'
        f'    {" && ".join(download)} || exit 1\n'
        'elif [ "$status" -ne 0 ]; then\n'
        '    exit "$status"\n'
        'fi'
    )
    commands: list[str] = []
    if extra_pip:
        # extra_pip is the seam for models whose architecture needs a wheel
        # the NGC image doesn't bundle (e.g. mamba-ssm for Nemotron-Omni's
        # hybrid backbone). Use --no-build-isolation so the source build
        # can see the container's pre-installed torch — mamba-ssm and its
        # causal_conv1d peer both `import torch` from setup.py at config
        # time, and pip's default isolated build env doesn't have it.
        commands.append(
            f"pip install -q --no-build-isolation {shlex.join(extra_pip)}"
        )
    commands.append(
        f'exec {shlex.join(vllm_argv[:2])} "$model_path" {shlex.join(serve_args)}'
    )
    argv += ["-c", f"{resolve}\n{' && '.join(commands)}"]
    return argv


def _flag_value(args: list[str], flag: str) -> str | None:
    """Return the value of *flag* in *args* (``--flag v`` or ``--flag=v``)."""
    for index, arg in enumerate(args):
        if arg == flag and index + 1 < len(args):
            return args[index + 1]
        if arg.startswith(f"{flag}="):
            return arg.split("=", 1)[1]
    return None


# ── docker container helpers ─────────────────────────────────────────────────


def _docker_available() -> bool:
    try:
        result = subprocess.run(
            ["docker", "version", "--format", "{{.Server.Version}}"],
            check=False,
            capture_output=True,
            text=True,
            errors="replace",
            timeout=3,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        log.error(
            "docker backend requires Docker Engine and the NVIDIA Container "
            "Toolkit; could not run `docker version`: %s",
            exc,
        )
        return False
    if result.returncode == 0:
        return True
    detail = (result.stderr or result.stdout or "no command output").strip()
    log.error(
        "docker backend requires Docker Engine and the NVIDIA Container "
        "Toolkit; `docker version` failed (rc=%d): %s",
        result.returncode,
        detail,
    )
    return False


_CONTAINER_ID_RE = re.compile(r"[0-9a-f]{64}")


def _docker_command(
    args: list[str], *, timeout: float = 3, env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    # Group shutdown also reaches the service's children. An isolated Docker
    # client can finish reporting the result of its bounded daemon mutation.
    return subprocess.run(
        ["docker", *args], env=env, timeout=timeout, start_new_session=True,
        check=False, capture_output=True, text=True, errors="replace",
    )


def _command_detail(result: subprocess.CompletedProcess[str]) -> str:
    return (result.stderr or result.stdout).strip() or f"exit status {result.returncode}"


def _list_containers(selector: str, *, timeout: float = _CONTAINER_LIST_TIMEOUT_S) -> list[str]:
    result = _docker_command([
        "container", "ls", "--all", "--quiet", "--no-trunc", "--filter", selector,
    ], timeout=timeout)
    if result.returncode:
        raise RuntimeError(f"could not verify Docker containers matching {selector}: {_command_detail(result)}")
    ids = result.stdout.split()
    if any(not _CONTAINER_ID_RE.fullmatch(value) for value in ids):
        raise RuntimeError("Docker returned an invalid container ID during ownership verification")
    return ids


def _create_container(
    argv: list[str], container_name: str, env: dict[str, str] | None,
) -> str:
    owner = f"{_OWNER_LABEL}={uuid4().hex}"
    args = argv[1:]
    args[1:1] = ["--label", owner]
    try:
        result = _docker_command(args, timeout=5, env=env)
        container_id = result.stdout.strip()
        if result.returncode or not _CONTAINER_ID_RE.fullmatch(container_id):
            raise RuntimeError(f"could not create Docker container {container_name}: "
                               f"{_command_detail(result)}")
        return container_id
    except (OSError, RuntimeError, subprocess.TimeoutExpired) as exc:
        # A failed CLI response may still follow successful creation in the
        # daemon. A unique creation label recovers the ID without using a name
        # or port shared with another invocation.
        ids = _list_containers(f"label={owner}")
        if not ids and isinstance(exc, subprocess.TimeoutExpired):
            # A request can still be completing in the daemon when the
            # timed-out client exits. Give registration a second observation.
            time.sleep(_DAEMON_RECHECK_INTERVAL_S)
            ids = _list_containers(f"label={owner}")
        for container_id in ids:
            _remove_owned_container(container_id, started=False)
        raise


def _start_container(container_id: str) -> None:
    result = _docker_command(["start", container_id], timeout=5)
    if result.returncode:
        raise RuntimeError(f"could not start Docker container {container_id}: "
                           f"{_command_detail(result)}")


def _container_state(container_id: str, attribute: str) -> str | None:
    result = _docker_command(["inspect", "--format", "{{.State." + attribute + "}}", container_id])
    if result.returncode:
        log.error("could not inspect Docker container %s: %s", container_id, _command_detail(result))
        return None
    return result.stdout.strip().lower()


def _remove_owned_container(container_id: str, *, started: bool = True) -> None:
    # Force removal also covers failed starts, interrupted stops, and
    # containers that do not honor their stop signal.
    if started:
        try:
            _docker_command(["stop", "-t", "4", container_id], timeout=5)
        except (OSError, subprocess.TimeoutExpired) as exc:
            log.warning("could not stop Docker container %s: %s", container_id, exc)
    timed_out = False
    try:
        result = _docker_command(["rm", "--force", container_id])
        detail = _command_detail(result) if result.returncode else "container is still listed"
    except (OSError, subprocess.TimeoutExpired) as exc:
        detail = str(exc)
        timed_out = isinstance(exc, subprocess.TimeoutExpired)

    # The daemon can still be removing the container after the client times
    # out. Recheck only its immutable ID within the original inventory budget.
    deadline = time.monotonic() + _CONTAINER_LIST_TIMEOUT_S
    while (remaining := deadline - time.monotonic()) > 0:
        if container_id not in _list_containers(f"id={container_id}", timeout=remaining):
            return
        if not timed_out:
            break
        remaining = deadline - time.monotonic()
        if remaining <= _DAEMON_RECHECK_INTERVAL_S:
            break
        time.sleep(_DAEMON_RECHECK_INTERVAL_S)
    raise RuntimeError(f"could not remove owned Docker container {container_id}: {detail}")


# ── NGC auth ────────────────────────────────────────────────────────────────


def _registry_for(image: str) -> str | None:
    """Return the registry host for *image* if it is fully qualified, else None.

    A registry is only present when the reference contains a `/` AND the first
    segment looks like a host (contains `.` for a hostname or `:` for a port).
    Without the `/` check a bare tagged image like ``"myimage:latest"`` would
    be misread as a registry because of the tag's colon.
    """
    if "/" not in image:
        return None
    head = image.split("/", 1)[0]
    return head if "." in head or ":" in head else None


def _docker_config_path() -> Path:
    config_dir = os.environ.get("DOCKER_CONFIG")
    return Path(config_dir) / "config.json" if config_dir else _DOCKER_CONFIG


def _already_logged_in(registry: str) -> bool:
    """Best-effort: True if Docker's active config has credentials for *registry*."""
    try:
        data = json.loads(_docker_config_path().read_text())
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        return False
    return registry in data.get("auths", {})


def _maybe_ngc_login(image: str) -> None:
    """Run `docker login nvcr.io` if the image needs NGC auth and a key is available.

    Skips silently if (a) image is not from nvcr.io, (b) NGC_API_KEY is not set,
    or (c) docker is already authenticated to that registry.
    """
    registry = _registry_for(image)
    if registry != "nvcr.io":
        return
    login_key = (_docker_config_path(), registry)
    if login_key in _LOGIN_DONE or _already_logged_in(registry):
        _LOGIN_DONE.add(login_key)
        return
    token = os.environ.get("NGC_API_KEY", "").strip()
    if not token:
        return
    try:
        result = subprocess.run(
            ["docker", "login", registry, "-u", "$oauthtoken", "--password-stdin"],
            input=token.encode(),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            check=False,
            timeout=4,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        log.warning(
            "could not run `docker login %s` for image %s: %s",
            registry,
            image,
            exc,
        )
        return
    if result.returncode == 0:
        _LOGIN_DONE.add(login_key)
        log.debug("docker login %s succeeded via NGC_API_KEY", registry)
    else:
        log.warning(
            "`docker login %s` for image %s failed: %s",
            registry,
            image,
            (result.stderr or b"").decode(errors="replace").strip(),
        )


# ── log forwarding ──────────────────────────────────────────────────────────


def _container_log_path(container_name: str) -> Path:
    """Sibling log file inside the per-run xr-ai-logging directory.

    Reads ``XR_AI_LOG_NAMESPACE`` / ``XR_AI_LOG_TIMESTAMP`` / ``XR_AI_LOG_ROOT``
    stamped by ``setup_logging`` so the container log lands next to the
    wrapper's own log. Falls back to ``XR_AI_LOG_ROOT`` (or ``/tmp``) when
    the env vars are absent (e.g. running this module outside a stack).
    """
    ns    = os.environ.get("XR_AI_LOG_NAMESPACE")
    stamp = os.environ.get("XR_AI_LOG_TIMESTAMP")
    root  = Path(os.environ.get("XR_AI_LOG_ROOT", "/tmp"))
    if ns and stamp:
        log_dir = root / f"log_{ns}_{stamp}"
    else:
        log_dir = root
    log_dir.mkdir(parents=True, exist_ok=True)
    return log_dir / f"{container_name}.log"


def _parse_timestamp(value: str | None) -> datetime | None:
    """Parse Docker/Python RFC3339 timestamps for log-boundary comparisons."""
    if not value:
        return None
    normalized = re.sub(r"(\.\d{6})\d+", r"\1", value)
    if normalized.endswith("Z"):
        normalized = f"{normalized[:-1]}+00:00"
    try:
        parsed = datetime.fromisoformat(normalized)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


class _LogStreamer:
    """Follow the owned container's output in a sibling log file.

    The initial ``--since`` boundary includes early startup output and
    excludes earlier attempts. The follower reconnects if it exits.
    """

    def __init__(
        self, container_name: str, *, since: str | None = None,
        log_name: str | None = None,
    ) -> None:
        self._name    = container_name
        self.log_path = _container_log_path(log_name or container_name)
        self._stop_evt  = threading.Event()
        self._proc: subprocess.Popen | None = None
        self._announced = False
        # Reattachments advance the cursor with a small overlap.
        self._since = since
        self._not_before = _parse_timestamp(since)
        self._thread = threading.Thread(
            target=self._supervise, name=f"docker-logs-{container_name}", daemon=True,
        )
        self._thread.start()

    def _attach(self) -> subprocess.Popen | None:
        try:
            out_fd = open(self.log_path, "ab", buffering=0)
        except OSError as exc:
            log.warning("vllm_docker: could not open %s for streaming: %s",
                        self.log_path, exc)
            return None
        argv = ["docker", "logs", "-f", "-t"]
        if self._since:
            argv += ["--since", self._since]
        argv.append(self._name)
        try:
            proc = subprocess.Popen(
                # -t prefixes each line with the daemon-side RFC3339 timestamp
                # so the file is searchable without going through loguru.
                argv,
                stdout=out_fd, stderr=out_fd,
            )
        except OSError as exc:
            log.warning("vllm_docker: could not attach docker logs: %s", exc)
            return None
        finally:
            out_fd.close()  # on success the child holds its own dup'd fd
        return proc

    def _supervise(self) -> None:
        while not self._stop_evt.is_set():
            proc = self._attach()
            if proc is None:
                return
            self._proc = proc
            if self._stop_evt.is_set():
                self._terminate(proc)
                return
            if not self._announced:
                self._announced = True
                log.info("container logs → %s", self.log_path)
            proc.wait()
            self._proc = None
            # Back-date the cursor: lines the dead follower never delivered
            # would land before "now" and be skipped forever. A re-attach may
            # duplicate up to 30 s of output; losing diagnostics is worse.
            rewind = datetime.now(timezone.utc) - timedelta(seconds=30)
            if self._not_before is not None:
                rewind = max(rewind, self._not_before)
            self._since = rewind.isoformat()
            # docker logs -f also exits when the container stops; pause so a
            # stopped-but-expected container doesn't spin the attach loop.
            self._stop_evt.wait(1.0)

    @staticmethod
    def _terminate(proc: subprocess.Popen) -> None:
        if proc.poll() is not None:
            return
        proc.terminate()
        try:
            proc.wait(timeout=1)
        except subprocess.TimeoutExpired:
            proc.kill()
            try:
                proc.wait(timeout=1)
            except subprocess.TimeoutExpired:
                pass

    def stop(self) -> None:
        self._stop_evt.set()
        proc = self._proc
        if proc is not None:
            self._terminate(proc)
        self._thread.join(timeout=2)
        if self._thread.is_alive():
            log.warning("Docker log follower for %s did not exit", self._name)


def _append_post_mortem(
    container_name: str,
    log_path: Path | None,
    *,
    since: str | None = None,
    n: int = 200,
) -> None:
    """Append `docker logs --tail` to the container log file as a fallback.

    Covers the small race where the streamer attaches just after the
    container starts producing output, or where the container exited
    before the streamer's process opened its connection to the daemon.
    Best-effort — silent on any I/O error.
    """
    target = log_path or _container_log_path(container_name)
    try:
        argv = ["docker", "logs"]
        if since:
            argv += ["--since", since]
        argv += ["--tail", str(n), container_name]
        result = subprocess.run(
            argv,
            capture_output=True, check=False, timeout=2,
        )
    except (OSError, subprocess.TimeoutExpired):
        return
    blob = (result.stdout or b"") + (result.stderr or b"")
    if not blob.strip():
        return
    try:
        with open(target, "ab") as f:
            scope = f" --since={since}" if since else ""
            f.write(
                f"\n---- post-mortem `docker logs{scope} --tail={n}` ----\n".encode()
            )
            f.write(blob if blob.endswith(b"\n") else blob + b"\n")
            f.write(b"---- end post-mortem ----\n")
    except OSError:
        return


# ── run flow ────────────────────────────────────────────────────────────────


def run(
    *,
    image: str,
    container_name: str,
    log_prefix: str,
    vllm_argv: list[str],
    host: str,
    port: int,
    model_cache: Path,
    hf_token: str | None,
    cuda_visible_devices: str | None,
    extra_env: dict[str, str] | None,
    extra_pip: list[str] | None,
    ready_file: Path | None,
    spark_uma: bool = False,
) -> None:
    argv = build_create_argv(
        image=image,
        container_name=container_name,
        model_cache=model_cache,
        hf_token=hf_token,
        cuda_visible_devices=cuda_visible_devices,
        extra_env=extra_env,
        extra_pip=extra_pip,
        vllm_argv=vllm_argv,
    )
    health_url = _lifecycle.health_url(host, port)
    with _lifecycle.shutdown_signals() as shutdown:
        _lifecycle.require_free_port(host, port)
        if not _docker_available():
            raise SystemExit(2)
        shutdown.check()
        _maybe_ngc_login(image)
        shutdown.check()
        print(
            f"[{log_prefix}] Launching vLLM (docker)  image={image}  "
            f"container={container_name}  http://{host}:{port}/v1",
            flush=True,
        )
        _ensure_local_image(image, shutdown)
        # Image pulls may take minutes. Check the listener again before create.
        _lifecycle.require_free_port(host, port)
        shutdown.check()
        env = os.environ | {"HF_TOKEN": hf_token} if hf_token else None
        container_id = _create_container(argv, container_name, env)
        try:
            _serve_container(
                container_id=container_id,
                container_name=container_name,
                image=image,
                log_prefix=log_prefix,
                port=port,
                health_url=health_url,
                ready_file=ready_file,
                diagnostic_argv=vllm_argv,
                spark_uma=spark_uma,
                shutdown=shutdown,
            )
        finally:
            _remove_owned_container(container_id)


def _ensure_local_image(image: str, shutdown: _lifecycle._ShutdownRequest) -> None:
    result = _docker_command(["image", "inspect", image])
    shutdown.check()
    if result.returncode == 0:
        return
    # Pulling can be slow but creates no service container. Keep it
    # interruptible and let create acquire the container in one short call.
    process = subprocess.Popen(["docker", "pull", image])
    try:
        while process.poll() is None:
            shutdown.wait(0.2)
        shutdown.check()
        if process.returncode:
            raise RuntimeError(f"could not pull Docker image {image} (rc={process.returncode})")
    finally:
        _LogStreamer._terminate(process)


def _serve_container(
    *,
    container_id: str,
    container_name: str,
    image: str,
    log_prefix: str,
    port: int,
    health_url: str,
    ready_file: Path | None,
    diagnostic_argv: list[str],
    spark_uma: bool,
    shutdown: _lifecycle._ShutdownRequest,
) -> None:
    def confirmed_exit() -> bool:
        # A daemon transport failure says nothing about the backend's health.
        try:
            state = _container_state(container_id, "Running")
            if state is None:
                return container_id not in _list_containers(f"id={container_id}")
            return state == "false"
        except (OSError, subprocess.TimeoutExpired, RuntimeError) as exc:
            log.warning("Cannot verify container %s: %s", container_id, exc)
            return False

    log_path = _container_log_path(container_name)
    attempts = 2 if spark_uma else 1
    for attempt in range(attempts):
        shutdown.check()
        try:
            log_offset = log_path.stat().st_size
        except FileNotFoundError:
            log_offset = 0
        started_at = datetime.now(timezone.utc).isoformat()
        _start_container(container_id)
        shutdown.check()
        streamer = _LogStreamer(container_id, since=started_at, log_name=container_name)
        try:
            _lifecycle.wait_until_healthy(health_url, is_alive=lambda: not confirmed_exit(), shutdown=shutdown)
            shutdown.check()
            print(
                f"[{log_prefix}] Ready  →  http://localhost:{port}/v1  (docker: {container_name})",
                flush=True,
            )
            with _lifecycle.ready_marker(ready_file):
                missed_probes = 0
                while True:
                    shutdown.check()
                    if confirmed_exit():
                        break
                    if _lifecycle.health_ok(health_url, timeout=2):
                        missed_probes = 0
                    else:
                        missed_probes += 1
                        if missed_probes >= 2 or confirmed_exit():
                            break
                    shutdown.wait(5)
                shutdown.check()
                log.error("container %s became unavailable at %s; see %s",
                          container_name, health_url, log_path)
                raise SystemExit(1)
        except _lifecycle.BackendExited:
            # Stop collecting logs before recording the final startup output.
            pass
        finally:
            streamer.stop()

        shutdown.check()
        _append_post_mortem(container_id, log_path, since=started_at)
        if (
            attempt + 1 < attempts
            and _container_state(container_id, "OOMKilled") == "false"
            and _diagnostics.is_cuda_memory_allocation_failure(log_path, start_offset=log_offset)
        ):
            print(
                f"[{log_prefix}] DGX Spark UMA allocation failed during "
                "CUDA startup; waiting for memory reclamation, then retrying once…",
                flush=True,
            )
            shutdown.wait(_SPARK_UMA_RETRY_DELAY_S)
            if _container_state(container_id, "Running") == "false":
                continue
            log.error(
                "DGX Spark cold-start retry could not restart stopped container %s",
                container_name,
            )
        diagnosis = _diagnostics.classify_vllm_failure(
            log_path,
            diagnostic_argv,
            spark_uma=spark_uma,
            start_offset=log_offset,
            retry_exhausted=attempt > 0,
        )
        if diagnosis:
            log.error("%s", diagnosis)
        log.error(
            "container %s (image %s) failed before readiness at %s; see %s",
            container_name,
            image,
            health_url,
            log_path,
        )
        raise SystemExit(1)
