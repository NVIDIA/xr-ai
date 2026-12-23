# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Command-line entry point for the OpenXR tracking service."""

import argparse
import asyncio
import signal
import sys
from dataclasses import dataclass
from pathlib import Path

import yaml
from loguru import logger
from xr_ai_launcher import load_cloudxr_env
from xr_ai_logging import setup_logging
from xr_ai_tools.rpc import RPCServer

from .service import OpenXRService

_DEFAULT_CONFIG = Path(__file__).with_name("openxr_service.yaml")
if not _DEFAULT_CONFIG.is_file():  # Editable install.
    _DEFAULT_CONFIG = _DEFAULT_CONFIG.parent.parent / _DEFAULT_CONFIG.name


@dataclass(frozen=True)
class Config:
    endpoint: str
    cloudxr_env_file: Path | None
    allow_sim_pose: bool


def _strict_bool(value: object, field: str) -> bool:
    # bool("false") is True; this flag arms a global tracking override on an
    # open port, so only a real YAML boolean may enable it.
    if not isinstance(value, bool):
        raise SystemExit(f"{field} must be a YAML boolean (true/false), got {value!r}")
    return value


def _load_config(path: Path) -> Config:
    raw = yaml.safe_load(path.read_text()) or {}
    env_value = raw.get("cloudxr_env_file")
    env_file = Path(env_value).expanduser() if env_value else None
    if env_file is not None and not env_file.is_absolute():
        env_file = (path.resolve().parent / env_file).resolve()
    return Config(
        endpoint=str(raw.get("endpoint", "tcp://0.0.0.0:8330")),
        cloudxr_env_file=env_file,
        allow_sim_pose=_strict_bool(raw.get("allow_sim_pose", False), "allow_sim_pose"),
    )


async def _serve(config: Config, ready_file: Path | None) -> None:
    if config.cloudxr_env_file is not None:
        if config.cloudxr_env_file.exists():
            load_cloudxr_env(config.cloudxr_env_file)
        else:
            logger.error("OpenXR environment file not found: {}", config.cloudxr_env_file)

    from .session import HardwarePoseSource

    source = HardwarePoseSource()
    server = RPCServer(config.endpoint, OpenXRService(source, allow_sim_pose=config.allow_sim_pose).dispatch)
    logger.info("openxr-service rpc={}", config.endpoint)
    try:
        await server.serve(ready=ready_file.touch if ready_file else None)
    finally:
        await asyncio.to_thread(source.close)


async def _run(config: Config, ready_file: Path | None) -> None:
    loop = asyncio.get_running_loop()
    main_task = asyncio.current_task()
    stopping = False
    installed_signals = []

    def stop() -> None:
        nonlocal stopping
        if not stopping:
            stopping = True
            main_task.cancel()

    try:
        for sig in (signal.SIGINT, signal.SIGTERM):
            loop.add_signal_handler(sig, stop)
            installed_signals.append(sig)
        await _serve(config, ready_file)
    except asyncio.CancelledError:
        if not stopping:
            raise
    finally:
        for sig in installed_signals:
            loop.remove_signal_handler(sig)


def run() -> None:
    parser = argparse.ArgumentParser(description="Run the OpenXR tracking RPC service", allow_abbrev=False)
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--ready-file", type=Path, default=None)
    args = parser.parse_args()

    setup_logging("openxr-service")
    config_path = args.config or _DEFAULT_CONFIG
    if not config_path.exists():
        sys.exit(f"openxr-service: config file not found: {config_path}")
    asyncio.run(_run(_load_config(config_path), args.ready_file))


if __name__ == "__main__":
    run()
