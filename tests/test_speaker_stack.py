# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Sample-local speaker defaults, and explicit batch selection."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from _helpers_model_servers import inspect_model_launch, model_service_defaults
from xr_ai_models import load_models_config
from xr_ai_voicegate import load_voice_gate_config

_ROOT = Path(__file__).resolve().parents[1]


def _effective_config(process):
    overrides = yaml.safe_load(process.config.read_text()) if process.config is not None else {}
    return model_service_defaults(process.name) | overrides


@pytest.mark.parametrize("sample", [
    "simple-vlm-example", "conversation-example", "lab-instrument-monitoring", "tea-making-sample", "xr-render-demo",
])
def test_sample_stack_matches_required_worker_speech(sample, monkeypatch):
    base = _ROOT / "agent-samples" / sample
    project = base / "model-servers"
    cfg = {}

    def inspect(processes):
        speaker = next(p for p in processes if p.name == "speaker_stt")
        assert speaker.launch_mode == "own"
        assert speaker.command.name == "speaker_stt"
        assert "stt_server" not in {p.name for p in processes}
        cfg.update(_effective_config(speaker))

    inspect_model_launch(project, "dual_48G_ada", monkeypatch, inspect)
    assert cfg["host"] == "127.0.0.1"
    assert cfg["port"] == 8102
    model_file = "models.local.json" if sample == "tea-making-sample" else "models.json"
    assert "stt" not in load_models_config(base / "yaml" / model_file).entries
    for gate_file in (base / "yaml").glob("voice_gate*.yaml"):
        gate = load_voice_gate_config(gate_file)
        assert gate._speaker.backend == "required"
        assert gate._speaker.base_url == f"http://{cfg['host']}:{cfg['port']}"


def test_batch_selection_remains_independent(monkeypatch):
    project = _ROOT / "agent-samples" / "procedure-capture-guide" / "model-servers"
    def inspect(processes):
        assert "speaker_stt" not in {process.name for process in processes}
        batch = next(process for process in processes if process.name == "stt_server")
        assert batch.command.name == "stt_server" and batch.launch_mode == "own"
        assert _effective_config(batch)["port"] == 8103

    inspect_model_launch(project, "dual_48G_ada", monkeypatch, inspect)
