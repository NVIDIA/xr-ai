# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise model service configuration through the published CLI functions."""

from __future__ import annotations

import importlib
import sys
from dataclasses import asdict
from pathlib import Path
from unittest.mock import AsyncMock

import pytest
import yaml

_ROOT = Path(__file__).resolve().parents[1]
_SERVICES = [
    ("clef-server", "clef_server", "run", "_serve"),
    ("magpie-tts", "magpie_tts_server", "run", "_run"),
    ("pocket-tts", "pocket_tts_server", "run", "_run"),
    ("speaker-stt", "speaker_stt", "_run", "_serve"),
    ("stt-server", "stt_server", "run", "_run"),
]


@pytest.fixture(params=_SERVICES, ids=[item[1] for item in _SERVICES])
def cli(request, monkeypatch):
    project, package, entry_name, backend_name = request.param
    monkeypatch.syspath_prepend(str(_ROOT / "services" / project))
    server = importlib.import_module(f"{package}.__main__")
    monkeypatch.setattr(server, "setup_logging", lambda *_a, **_kw: None)
    backend = AsyncMock()
    monkeypatch.setattr(server, backend_name, backend)
    return package, getattr(server, entry_name), backend, Path(server.__file__).with_name("default.yaml")


@pytest.mark.parametrize("values", [None, "default", {}, {"port": 9876}, {"port": 9876, "model_cache": "weights"}])
def test_speech_overlays_defaults_and_resolves_cache(cli, values, tmp_path, monkeypatch):
    package, run, backend, default = cli
    ready = tmp_path / "ready"
    argv = [package, "--ready-file", str(ready)]
    if values == "default":
        argv.extend(["--config", str(default)])
        values = None
    elif values is not None:
        profile_dir = tmp_path / "profiles"
        profile_dir.mkdir()
        profile = profile_dir / "custom.yaml"
        profile.write_text(yaml.safe_dump(values))
        argv.extend(["--config", str(profile)])
    monkeypatch.setattr(sys, "argv", argv)

    run()

    backend.assert_awaited_once()
    config = backend.await_args.args[0]
    if package == "clef_server":
        config = asdict(config)
    if package in {"speaker_stt", "clef_server"}:
        assert backend.await_args.args[1] == ready
        cache = Path(config["model_cache"])
    else:
        assert backend.await_args.kwargs["ready_file"] == ready
        cache = backend.await_args.args[1] / config["model_cache"]
    expected_cache = (
        profile_dir / values.get("model_cache", "../../models") if values is not None else _ROOT / "models"
    )
    assert cache.resolve() == expected_cache.resolve()
    expected = yaml.safe_load(default.read_text()) | (values or {})
    if values is not None and package == "pocket_tts_server" and "device" not in values:
        expected["device"] = "auto"
    if values is not None and package == "magpie_tts_server" and "model_revision" not in values:
        expected.pop("model_revision", None)
    assert {key: value for key, value in config.items() if key != "model_cache"} == {
        key: value for key, value in expected.items() if key != "model_cache" and value is not None
    }


@pytest.mark.parametrize(("argv", "status"), [
    (["--help"], 0),
    (["--confg", "custom.yaml"], 2),
    (["--conf", "custom.yaml"], 2),
    (["--config", "missing.yaml"], 2),
])
def test_speech_cli_handles_help_and_invalid_arguments(cli, argv, status, tmp_path, monkeypatch):
    package, run, backend, _ = cli
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", [package, *argv])
    with pytest.raises(SystemExit) as exc:
        run()
    assert exc.value.code == status
    backend.assert_not_called()


@pytest.mark.parametrize("contents", ["[", "[]", "null", "port: false", "unknown_field: 1", "model_cache: []"])
def test_speech_cli_rejects_invalid_yaml_before_serving(cli, contents, tmp_path, monkeypatch):
    package, run, backend, _ = cli
    override = tmp_path / "invalid.yaml"
    override.write_text(contents)
    monkeypatch.setattr(sys, "argv", [package, "--config", str(override)])
    with pytest.raises(SystemExit, match="2"):
        run()
    backend.assert_not_called()


def test_speech_validates_its_model_and_device_before_setup(cli, tmp_path, monkeypatch, capsys):
    package, run, backend, _ = cli
    server = importlib.import_module(f"{package}.__main__")
    monkeypatch.setattr(server, "setup_logging", lambda *_a, **_kw: pytest.fail("started setup"))
    fields = {
        "clef_server": ("model_name",),
        "magpie_tts_server": ("model",),
        "pocket_tts_server": ("voice", "language"),
        "speaker_stt": ("asr_model", "diar_model"),
        "stt_server": ("model",),
    }
    override = tmp_path / "invalid.yaml"
    monkeypatch.setattr(sys, "argv", [package, "--config", str(override)])
    for field in (*fields[package], "device"):
        override.write_text(yaml.safe_dump({field: "  "}))
        with pytest.raises(SystemExit, match="2"):
            run()
        assert f"{field} must be a non-empty string" in capsys.readouterr().err
    backend.assert_not_called()
