# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Private configuration mechanics shared by model service entry points."""

from __future__ import annotations

import argparse
from collections.abc import Callable
from importlib.resources import files
from importlib.resources.abc import Traversable
from pathlib import Path

import yaml


def cli_parser(description: str | None, *, managed: bool = False) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description, allow_abbrev=False)
    parser.add_argument("--config", type=Path, help="YAML settings to override the packaged defaults.")
    parser.add_argument("--ready-file", type=Path)
    if managed:
        parser.add_argument("--_serve", action="store_true", help=argparse.SUPPRESS)
    return parser


def _read_mapping(path: Traversable) -> dict:
    try:
        value = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, yaml.YAMLError) as exc:
        raise ValueError(f"could not read config {path}: {exc}") from exc
    if not isinstance(value, dict) or any(not isinstance(key, str) for key in value):
        raise ValueError(f"config {path} must contain a YAML mapping with string keys")
    return value


def load_overlay(
    package: str,
    override: Path | None,
    *,
    merge: Callable[[dict, dict], dict] = dict.__or__,
) -> tuple[dict, Path]:
    resource = files(package).joinpath("default.yaml")
    defaults = _read_mapping(resource)
    directory = Path(str(resource)).parent.resolve()
    values = _read_mapping(override) if override is not None else {}
    unknown = values.keys() - defaults.keys()
    if unknown:
        raise ValueError(f"config {override} contains unknown settings: {', '.join(sorted(unknown))}")

    config = merge(defaults, values) if override is not None else defaults
    # A null in the packaged mapping declares an optional key with no
    # fixed default. Leave it unset even in a copy of the packaged YAML.
    config = {
        key: value for key, value in config.items()
        if value is not None or defaults[key] is not None
    }

    # An inherited cache path belongs to the packaged YAML. A wheel uses a
    # writable per-user cache instead of writing near site-packages.
    if "model_cache" not in values:
        if (directory.parent / "pyproject.toml").is_file():
            config["model_cache"] = str((directory / config["model_cache"]).resolve())
        else:
            config["model_cache"] = str(Path.home() / ".cache/xr-ai/models")
    if override is not None:
        directory = override.parent.resolve()
    return config, directory


def require_strings(config: dict, *keys: str) -> None:
    for key in keys:
        if not isinstance(config[key], str) or not config[key].strip():
            raise ValueError(f"{key} must be a non-empty string")


def parse_port(value: object) -> int:
    if isinstance(value, str) and value.isascii() and value.isdecimal():
        value = int(value)
    if type(value) is not int or not 1 <= value <= 65535:
        raise ValueError("port must be an integer from 1 through 65535")
    return value
