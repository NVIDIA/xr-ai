# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Private configuration mechanics shared by the model service entry points."""

from __future__ import annotations

import argparse
from collections.abc import Callable
from importlib.resources import files
from importlib.resources.abc import Traversable
from pathlib import Path

import yaml


def _read_mapping(path: Path | Traversable) -> dict:
    try:
        value = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, yaml.YAMLError) as exc:
        raise ValueError(f"could not read config {path}: {exc}") from exc
    if not isinstance(value, dict) or any(not isinstance(key, str) for key in value):
        raise ValueError(f"config {path} must contain a YAML mapping with string keys")
    return value


def load_overlay(
    module_file: str,
    override: Path | None,
    *,
    package_name: str | None = None,
    merge: Callable[[dict, dict], dict] = dict.__or__,
) -> tuple[dict, Path]:
    """Load a service's packaged YAML and apply a shallow user overlay."""
    package = Path(module_file).resolve().parent
    resource_dir = files(package_name) if package_name else package
    defaults = _read_mapping(resource_dir.joinpath("default.yaml"))
    values = _read_mapping(override) if override is not None else {}
    unknown = values.keys() - defaults.keys()
    if unknown:
        raise ValueError(f"config {override} contains unknown settings: {', '.join(sorted(unknown))}")

    config = merge(defaults, values) if override is not None else defaults
    # A null in the packaged YAML declares a setting with a runtime default.
    # A copy of that file must behave the same as omitting the optional key.
    config = {key: value for key, value in config.items() if value is not None or defaults[key] is not None}
    require_strings(config, "host", "model_cache")
    _validate_port(config)
    if override is not None:
        # Preserve standalone config fallback paths from the supplied directory.
        config["model_cache"] = values.get("model_cache", "../../models")
        directory = override.parent.resolve()
    else:
        directory = package
        config["model_cache"] = (
            str((package / config["model_cache"]).resolve())
            if (package.parent / "pyproject.toml").is_file()
            else str(Path.home() / ".cache/xr-ai/models")
        )
    return config, directory


def require_strings(config: dict, *keys: str) -> None:
    """Reject empty or non-string values without normalizing their contents."""
    for key in keys:
        if key in config and (not isinstance(config[key], str) or not config[key].strip()):
            raise ValueError(f"{key} must be a non-empty string")


def _validate_port(config: dict) -> None:
    if "port" in config:
        port = config["port"]
        if isinstance(port, str) and port.isascii() and port.isdecimal():
            port = int(port)
        if type(port) is not int or not 1 <= port <= 65535:
            raise ValueError("port must be an integer from 1 through 65535")


def parse_cli(
    module_file: str,
    *,
    description: str | None = None,
    package_name: str | None = None,
    merge: Callable[[dict, dict], dict] = dict.__or__,
    validate: Callable[[dict], None] | None = None,
    config_help: str = "YAML settings to override the packaged defaults.",
) -> tuple[dict, Path, Path | None]:
    """Parse the shared service CLI and load its configuration."""
    parser = argparse.ArgumentParser(description=description, allow_abbrev=False)
    parser.add_argument("--config", type=Path, help=config_help)
    parser.add_argument("--ready-file", type=Path)
    args = parser.parse_args()
    try:
        config, directory = load_overlay(
            module_file, args.config, package_name=package_name, merge=merge,
        )
        if validate is not None:
            validate(config)
    except ValueError as exc:
        parser.error(str(exc))
    return config, directory, args.ready_file
