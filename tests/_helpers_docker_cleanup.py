# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Session-scoped container cleanup for ``gpu`` tests.

Docker container names are global to the machine, so a name-prefix purge also
kills servers that a different foreground launcher is running. Ownership
is therefore decided by a label, not by name: the test session exports
``XR_AI_TEST_SESSION`` and ``xr_ai_vllm`` stamps ``xr-ai-test-session=<id>`` on
every container it creates under that env. Only containers carrying this
session's id are removed; anything else is left strictly alone.
"""
from __future__ import annotations

import subprocess
import time
from collections.abc import Iterator
from contextlib import contextmanager

import pytest
from xr_ai_vllm._docker import _CONTAINER_ID_RE, _DAEMON_RECHECK_INTERVAL_S, TEST_SESSION_LABEL

_INVENTORY_TIMEOUT_S = 10
_REMOVAL_TIMEOUT_S = 20
_MODEL_SERVER_NAME_FILTERS = ("name=^xr-ai-vllm-", "name=^xr-ai-nim-")


class _DockerInventoryError(RuntimeError):
    """Docker could not establish the ownership needed for safe testing."""


def _docker(*args: str, timeout: float) -> str:
    try:
        proc = subprocess.run(
            ["docker", *args], capture_output=True, text=True, timeout=timeout,
            check=True,
        )
    except (OSError, subprocess.TimeoutExpired, subprocess.CalledProcessError) as exc:
        detail = str(exc)
        if isinstance(exc, subprocess.CalledProcessError) and exc.stderr:
            detail += f" ({exc.stderr.strip()})"
        raise _DockerInventoryError(f"Docker ownership inventory/cleanup unavailable: {detail}") from exc
    return proc.stdout


def purge_session_containers(session_id: str) -> None:
    """Force-remove only immutable IDs labelled with this nonempty session."""
    if not session_id:
        raise ValueError("container cleanup requires a nonempty session ID")
    query = ("ps", "-aq", "--no-trunc", "--filter", f"label={TEST_SESSION_LABEL}={session_id}")
    deadline = time.monotonic() + _INVENTORY_TIMEOUT_S + _REMOVAL_TIMEOUT_S
    ids = _docker(*query, timeout=_INVENTORY_TIMEOUT_S).split()
    if not ids:
        return
    if any(not _CONTAINER_ID_RE.fullmatch(cid) for cid in ids):
        raise _DockerInventoryError("Invalid container ID in Docker session inventory")
    try:
        _docker("rm", "-f", *ids, timeout=_REMOVAL_TIMEOUT_S)
    except _DockerInventoryError:
        # A service may already be removing the same container. Verify the
        # whole session disappeared without repeating the removal request.
        deadline = min(deadline, time.monotonic() + _INVENTORY_TIMEOUT_S)
        while (remaining := deadline - time.monotonic()) > 0:
            if not _docker(*query, timeout=remaining).strip():
                return
            if deadline - time.monotonic() <= _DAEMON_RECHECK_INTERVAL_S:
                break
            time.sleep(_DAEMON_RECHECK_INTERVAL_S)
        raise


def foreign_model_servers(session_id: str) -> list[str]:
    """Foreign model containers, including stopped ones that reserve a Docker name."""
    fmt = '{{.Names}}\t{{.Label "' + TEST_SESSION_LABEL + '"}}'
    names: list[str] = []
    for name_filter in _MODEL_SERVER_NAME_FILTERS:
        out = _docker("ps", "-a", "--filter", name_filter, "--format", fmt, timeout=_INVENTORY_TIMEOUT_S)
        for line in out.splitlines():
            name, _, label = line.partition("\t")
            if name and label.strip() != session_id and name not in names:
                names.append(name)
    return names


@contextmanager
def scoped_gpu_test_containers(session_id: str) -> Iterator[None]:
    """Around one ``gpu`` test: purge this session's containers before and
    after; skip (never kill) if ownership is unknown or a foreign server exists."""
    try:
        foreign = foreign_model_servers(session_id)
        purge_session_containers(session_id)
    except _DockerInventoryError as exc:
        pytest.skip(str(exc))
    if foreign:
        pytest.skip(
            "foreign model-server container(s), not removing: "
            + ", ".join(foreign)
            + ". Inspect `docker ps -a --filter label=xr-ai-test-session` and "
            "confirm a labelled container belongs to a dead test run before "
            "manually removing its exact ID with `docker rm -f <container-id>`."
        )
    try:
        yield
    finally:
        purge_session_containers(session_id)
