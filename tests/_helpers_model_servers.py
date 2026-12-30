# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Discover the bundled sample model-server profiles."""
import asyncio
from contextlib import asynccontextmanager
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from types import ModuleType

import pytest
import yaml


def load_model_launcher(base: Path) -> ModuleType:
    """Load a sample's model-server source script."""
    name = f"{base.parent.name.replace('-', '_')}_model_servers"
    spec = spec_from_file_location(name, base / "main.py")
    assert spec and spec.loader
    launcher = module_from_spec(spec)
    spec.loader.exec_module(launcher)
    return launcher


def profile_root(base: Path) -> Path:
    """Locate the profiles beside a sample's model-server source script."""
    return base / "yaml"


def profile_names(base: Path) -> list[str]:
    """List the profile names in a sample's model-server project."""
    root = profile_root(base)
    names = sorted(path.stem for path in root.glob("*.yaml") if path.is_file() and not path.name.startswith("."))
    assert names, f"No GPU profiles found in {root}"
    return names


def model_service_defaults(name: str) -> dict:
    """Read packaged service defaults for the deployment assertions."""
    repo = Path(__file__).resolve().parents[1]
    source, = (repo / "services").glob(f"*/{name}/default.yaml")
    return yaml.safe_load(source.read_text(encoding="utf-8"))


def foreground_stack_stub(inspect_processes):
    """Inspect live configs, then cancel the foreground task."""
    @asynccontextmanager
    async def stack(processes):
        inspect_processes(processes)
        task = asyncio.current_task()
        assert task is not None
        task.cancel()
        yield

    return stack


def run_model_inspection(launcher: ModuleType, argv: list[str]) -> None:
    """Run a launcher with a stack stub that cancels after inspection."""
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(launcher.main(argv))


def inspect_model_launch(base: Path, profile: str, monkeypatch, inspect_processes) -> None:
    """Run the sample's CLI, observing declarations while temporary configs exist."""
    launcher = load_model_launcher(base)
    monkeypatch.setattr(launcher, "setup_logging", lambda *_a, **_kw: None)
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.setattr(
        "xr_ai_launcher._credentials._read_hf_token_file",
        lambda: pytest.fail("model launchers must leave credential resolution to the service"),
    )
    monkeypatch.setattr(launcher, "detect_gpu_config", lambda: pytest.fail("explicit GPU profile ignored"))
    monkeypatch.setattr(launcher, "run_stack", foreground_stack_stub(inspect_processes))
    run_model_inspection(launcher, ["--gpu-profile", profile])
