# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Split a sample GPU profile into temporary per-service overrides."""

from __future__ import annotations

import re
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING

import yaml
from yaml.nodes import MappingNode, ScalarNode

if TYPE_CHECKING:
    from xr_ai_launcher import Process


_SAFE_NAME = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]*")


class _ProfileLoader(yaml.SafeLoader):
    def get_single_node(self):
        node = super().get_single_node()
        if not isinstance(node, MappingNode):
            raise ValueError("expected a mapping of service names to overrides")
        names = set()
        for key, _ in node.value:
            if not isinstance(key, ScalarNode) or key.tag != "tag:yaml.org,2002:str":
                raise ValueError("service names must be strings")
            if key.value in names:
                raise ValueError(f"duplicate service {key.value!r}")
            names.add(key.value)
        return node


@contextmanager
def temporary_service_configs(
    directory: Path,
    profile: str,
    declared: Sequence[Process],
) -> Iterator[list[Process]]:
    """Build service override files for the duration of a model stack."""
    available = {
        path.stem: path
        for path in directory.glob("*.yaml")
        if not path.name.startswith(".") and not path.is_symlink() and path.is_file()
    }
    if profile not in available:
        raise ValueError(f"unknown GPU profile {profile!r}; available: {', '.join(sorted(available))}")
    source = available[profile]
    names = [process.name for process in declared]
    if any(not isinstance(name, str) or not _SAFE_NAME.fullmatch(name) for name in names):
        raise ValueError("model profile service names must be safe filenames")
    executables = {
        Path(command[0] if isinstance(command, tuple) else command)
        for command in (process.command for process in declared)
    }
    if len(executables) != len(declared) or len(set(names)) != len(names):
        raise ValueError("duplicate model service commands or names")
    try:
        overrides = yaml.load(source.read_text(encoding="utf-8"), Loader=_ProfileLoader)
    except (OSError, ValueError, yaml.YAMLError) as exc:
        raise ValueError(f"{source}: could not read model profile: {exc}") from exc

    unknown = overrides.keys() - set(names)
    if unknown:
        raise ValueError(f"{source}: unknown model services: {', '.join(sorted(unknown))}")
    for name, settings in overrides.items():
        if not isinstance(settings, dict):
            raise ValueError(f"{source}: {name} overrides must be a mapping")
        if "model_cache" in settings:
            cache = settings["model_cache"]
            if not isinstance(cache, str) or not cache.strip():
                raise ValueError(f"{source}: {name}.model_cache must be a non-empty path")
            settings["model_cache"] = str((source.parent / Path(cache).expanduser()).resolve())

    with TemporaryDirectory(prefix="xr-ai-model-profile-") as directory_name:
        prepared = []
        for process in declared:
            config = None
            if settings := overrides.get(process.name):
                config = Path(directory_name) / f"{process.name}.yaml"
                config.write_text(yaml.safe_dump(settings, sort_keys=False), encoding="utf-8")
            prepared.append(replace(process, config=config))
        yield prepared
