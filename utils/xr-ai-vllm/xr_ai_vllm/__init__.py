# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
xr-ai-vllm — pluggable vLLM backend for xr-ai inference services.

Lets each vLLM-backed service host vllm via either:

* `pip`    — pip-installed `vllm` CLI in the wrapper's venv.
* `docker` — `vllm serve …` (default NGC container).

Packaged service defaults use Docker. Set `vllm_backend: pip` to use the local CLI.
Both backends accept the same model, port and vLLM flags.

Stdlib-only by contract — no vllm or other heavy deps imported here, so the
docker path stays light even when pip vllm is not installed.

Typical usage from a service wrapper::

    from xr_ai_vllm import serve, DEFAULT_IMAGE

    serve(
        backend=cfg["vllm_backend"],
        image=cfg.get("vllm_image", DEFAULT_IMAGE),
        container_name="xr-ai-vllm-vlm-server",
        log_prefix="vlm_server",
        model=model,
        extra_serve_args=[
            "--served-model-name", served_name,
            "--max-num-seqs", str(max_seqs),
            ...
        ],
        host=host, port=port,
        model_cache=model_cache,
        hf_token=os.environ.get("HF_TOKEN"),
        cuda_visible_devices=cfg.get("cuda_visible_devices"),
        ready_file=ns.ready_file,
    )
"""
from __future__ import annotations

from pathlib import Path

from . import _docker, _hf_snapshot, _pip
from ._config import (
    gpu_compute_major,
    gpu_is_dgx_spark,
    load_config,
    parse_config_bool,
    resolve_model_cache,
    setup_hf_env,
)

DEFAULT_IMAGE = "nvcr.io/nvidia/vllm:26.11-py3"
"""Default NGC vLLM image used when a service does not override ``vllm_image``.

Individual services may pin a newer image when required by their model.
"""


def serve(
    *,
    backend: str,
    image: str = DEFAULT_IMAGE,
    container_name: str,
    log_prefix: str,
    model: str,
    extra_serve_args: list[str],
    host: str,
    port: int,
    model_cache: Path,
    hf_token: str | None = None,
    cuda_visible_devices: str | None = None,
    extra_env: dict[str, str] | None = None,
    extra_pip: list[str] | None = None,
    ready_file: Path | None = None,
    spark_uma: bool = False,
) -> None:
    """Launch vLLM via *backend* (`"pip"` or `"docker"`).

    *extra_serve_args* are the flags appended after `vllm serve <model>` —
    everything past the model id (e.g. ``--served-model-name``,
    ``--max-num-seqs``, ``--reasoning-parser``, …). They are passed verbatim,
    so caller-side flag construction is unchanged from the per-service
    wrappers' previous inline argv.

    The service stays in the foreground and owns the process or container
    until shutdown. In Docker mode, *container_name* identifies the requested
    container. A conflicting name or unavailable serving port fails startup.

    Docker mode resolves *model* from the mounted *model_cache* inside the
    container and serves the cached snapshot directory under
    ``--served-model-name`` without contacting the Hub. Only when the snapshot
    is absent does it verify a Xet-capable Hub, repairing a
    missing or incompatible ``hf-xet`` wheel, and download the snapshot before
    CUDA starts. With ``HF_HUB_OFFLINE=1`` a missing snapshot fails startup
    instead. *extra_pip* is an additional
    docker-only list of pip-installable package specs for model architectures
    whose wheels the image doesn't bundle. Silently ignored in pip mode (deps
    belong in the wrapper's pyproject.toml there).

    *spark_uma* enables the DGX Spark cold-start safeguard in docker mode:
    one bounded restart of a container attempt launched by this wrapper after
    a non-container-OOM CUDA driver-allocation failure. Pip mode ignores this
    Docker lifecycle option, preserving the one-field backend switch used by
    the service YAML files.
    """
    vllm_argv: list[str] = [
        "vllm", "serve", model,
        "--host", host,
        "--port", str(port),
    ]
    vllm_argv += list(extra_serve_args)

    if backend == "pip":
        from huggingface_hub import constants

        # In offline mode vLLM can load a filtered cache even if unrelated
        # files are missing from the Hub repository snapshot.
        if not constants.HF_HUB_OFFLINE:
            revision = _docker._flag_value(extra_serve_args, "--revision")
            snapshot = _hf_snapshot.resolve_local(model, revision)
            if snapshot is None:
                _hf_snapshot._require_download(model)
            elif str(snapshot) != model:
                vllm_argv[2] = str(snapshot)
                if not _docker._flag_value(extra_serve_args, "--served-model-name"):
                    vllm_argv.extend(["--served-model-name", model])
        _pip.run(
            log_prefix=log_prefix,
            vllm_argv=vllm_argv,
            host=host,
            port=port,
            ready_file=ready_file,
        )
    elif backend == "docker":
        _docker.run(
            image=image,
            container_name=container_name,
            log_prefix=log_prefix,
            vllm_argv=vllm_argv,
            host=host,
            port=port,
            model_cache=model_cache,
            hf_token=hf_token,
            cuda_visible_devices=cuda_visible_devices,
            extra_env=extra_env,
            extra_pip=extra_pip,
            ready_file=ready_file,
            spark_uma=spark_uma,
        )
    else:
        raise ValueError(
            f"unknown vllm_backend: {backend!r} (expected 'pip' or 'docker')"
        )


__all__ = [
    "serve",
    "DEFAULT_IMAGE",
    "resolve_model_cache",
    "load_config",
    "setup_hf_env",
    "gpu_compute_major",
    "gpu_is_dgx_spark",
    "parse_config_bool",
]
