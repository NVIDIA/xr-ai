# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Read sample-owned service launch settings."""

from __future__ import annotations

import logging
import tomllib
from dataclasses import replace
from pathlib import Path

from ._stack import Parallel, Process

log = logging.getLogger(__name__)
_SERVICE_NAMES = {"livekit", "web-frontend"}


def configure_sample_services(processes: list[Process | Parallel], base: Path) -> list[Process | Parallel]:
    """Apply services.toml to top-level Process entries named livekit or web-frontend."""
    path = base / "services.toml"
    try:
        with path.open("rb") as stream:
            overrides = tomllib.load(stream)
    except FileNotFoundError:
        return processes
    except (OSError, ValueError) as exc:
        raise SystemExit(f"{path}: {exc}") from None

    log.info("Applying %s.", path)
    declared = {
        process.name: process for process in processes
        if isinstance(process, Process) and process.name in _SERVICE_NAMES
    }
    configured = {}
    for name, options in overrides.items():
        if name not in declared:
            raise SystemExit(f"{path}: unknown service {name!r}. Use [livekit] or [web-frontend].")
        if not isinstance(options, dict) or options.keys() - {"config", "launch_mode"}:
            raise SystemExit(f"{path}: {name} must be a table with optional config and launch_mode")
        process = declared[name]
        mode = options.get("launch_mode", process.launch_mode)
        if "launch_mode" in options and mode not in ("own", "reuse"):
            raise SystemExit(f"{path}: {name}.launch_mode must be own or reuse")
        config = process.config
        if "config" in options:
            if mode == "reuse":
                raise SystemExit(f"{path}: {name}.config has no effect when launch_mode is reuse")
            value = options["config"]
            if not isinstance(value, str) or not value.strip():
                raise SystemExit(f"{path}: {name}.config must be a YAML path")
            config = (base / Path(value).expanduser()).resolve()
            if not config.is_file():
                raise SystemExit(f"{path}: {name}.config {value!r} resolves to {config}, which is not a file")
        configured[name] = replace(process, config=config, launch_mode=mode)
    return [configured.get(item.name, item) if isinstance(item, Process) else item for item in processes]
