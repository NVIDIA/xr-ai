# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Consumer composition retains only explicit warmups and capability probes."""
import importlib
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
import yaml
from xr_ai_voicegate import VoiceGateConfig


@pytest.mark.parametrize("sample, package, entry_point, expected_probes", [
    ("simple-vlm-example", "simple_vlm_example", "answer_visual_questions", {"vlm"}),
    ("lab-instrument-monitoring", "lab_instrument_monitoring", "monitor_instruments", set()),
    ("tea-making-sample", "tea_making_sample", "run_tea_workflow", {"rag"}),
    ("tea-making-sample", "tea_making_sample", "run_tea_workflow", {"rag", "clef"}),
    ("xr-render-demo", "xr_render_demo", "run_xr_demo", {"llm"}),
])
async def test_sample_does_not_register_model_health_probes(
    sample, package, entry_point, expected_probes, monkeypatch, tmp_path,
):
    root = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(root / "agent-samples" / sample))
    monkeypatch.syspath_prepend(str(root / "agent-samples/xr-render-demo/scene"))
    app = importlib.import_module(f"{package}.app")
    service = SimpleNamespace(
        health=AsyncMock(side_effect=AssertionError("unexpected model health probe")),
        chat=AsyncMock(),
    )
    for factory in ("make_llm", "make_vlm", "make_stt", "make_tts"):
        if hasattr(app, factory):
            monkeypatch.setattr(app, factory, lambda *_args: service)
    monkeypatch.setattr(app, "setup_logging", Mock())
    monkeypatch.setattr(app, "load_models_config", Mock(return_value=object()))
    monkeypatch.setattr(app, "load_voice_gate_config", Mock(return_value=VoiceGateConfig()))
    monkeypatch.setattr(app, "HubVoiceTransport", Mock())
    config = SimpleNamespace(
        models_config=tmp_path / "models.json", voice_gate_yaml=tmp_path / "gate.yaml",
        workflow_config=root / "agent-samples/tea-making-sample/yaml/workflow.yaml",
        silence_duration=0.5, min_speech=0.2, silero_threshold=0.5, idle_timeout_secs=None,
        rag_endpoint="unused", scene_endpoint="unused", openxr_endpoint="unused",
        text_memory_dir=tmp_path, video_history_enabled=False,
    )
    rag = SimpleNamespace(health=AsyncMock(return_value=True))
    clef = SimpleNamespace(health=AsyncMock(return_value=True), close=AsyncMock())
    if sample == "tea-making-sample":
        from xr_ai_models import load_models_config

        decision_config = importlib.import_module(f"{package}.observation_decisions")
        profile = load_models_config(root / "agent-samples/tea-making-sample/yaml/models.local.json")
        if "clef" not in expected_probes:
            profile.entries.pop("decision")
            workflow = yaml.safe_load(config.workflow_config.read_text())
            identify = next(step for step in workflow["steps"] if step["id"] == "identify")
            identify.pop("next")
            workflow["steps"] = [identify]
            config.workflow_config = tmp_path / "workflow.yaml"
            config.workflow_config.write_text(yaml.safe_dump(workflow))
        monkeypatch.setattr(app, "load_models_config", Mock(return_value=profile))
        monkeypatch.setattr(decision_config, "make_decision", Mock(return_value=clef))
        monkeypatch.setattr(app, "RAGTools", Mock(return_value=rag))
    if sample == "simple-vlm-example":
        monkeypatch.setattr(app, "_warm_vlm", AsyncMock(return_value=True))
    if sample == "xr-render-demo":
        for constructor in (
            "SceneTools", "TrackingTools", "TextMemoryTools", "ImageRegistry",
            "CurrentFrameTool", "SceneSupervisor", "RenderAgent",
        ):
            monkeypatch.setattr(app, constructor, Mock())
        monkeypatch.setattr(app, "close_clients", AsyncMock())

    class WiringComplete(Exception):
        pass

    options = {}

    def capture_voice(**kwargs):
        options.update(kwargs)
        raise WiringComplete

    monkeypatch.setattr(app, "VoiceAgent", SimpleNamespace(from_models=capture_voice))
    with pytest.raises(WiringComplete):
        await getattr(app, entry_point)(config)
    probes = options.get("probes", {})
    assert set(probes) == expected_probes
    for probe in probes.values():
        assert await probe() is True
    service.health.assert_not_awaited()
    if sample == "xr-render-demo":
        service.chat.assert_awaited_once()
        assert service.chat.call_args.kwargs["tools"][0].name == "warmup_noop"
        service.chat.side_effect = RuntimeError("still loading")
        assert await probes["llm"]() is False
    if sample == "tea-making-sample":
        rag.health.assert_awaited_once()
        if "clef" in expected_probes:
            decision_config.make_decision.assert_called_once()
            clef.health.assert_awaited_once()
            clef.close.assert_awaited_once()
        else:
            decision_config.make_decision.assert_not_called()
            clef.close.assert_not_awaited()


@pytest.mark.parametrize("step_id", [None, "fill_water", "check_kettle"])
async def test_tea_startup_requires_clef_for_water_and_immersion(step_id, monkeypatch, tmp_path):
    from xr_ai_models import load_models_config

    sample = Path(__file__).resolve().parents[1] / "agent-samples/tea-making-sample"
    monkeypatch.syspath_prepend(str(sample))
    app = importlib.import_module("tea_making_sample.app")
    workflow_path = sample / "yaml/workflow.yaml"
    if step_id is not None:
        recipe = yaml.safe_load(workflow_path.read_text())
        next(step for step in recipe["steps"] if step["id"] == "fill_water")["id"] = step_id
        next(step for step in recipe["steps"] if step["id"] == "identify")["next"] = step_id
        workflow_path = tmp_path / "copied.yaml"
        workflow_path.write_text(yaml.safe_dump(recipe))
    models = load_models_config(sample / "yaml/models.local.json")
    models.entries.pop("decision")
    monkeypatch.setattr(app, "load_models_config", Mock(return_value=models))
    monkeypatch.setattr(app, "setup_logging", Mock())
    config = SimpleNamespace(workflow_config=workflow_path, models_config=tmp_path / "models.json")
    with pytest.raises(ValueError, match=f"{step_id or 'fill_water'}.*start_steeping.*requires? .*Clef.*decision"):
        await app.run_tea_workflow(config)


async def test_tea_temperature_startup_requires_declared_vlm_schema_support(monkeypatch):
    from xr_ai_models import load_models_config

    sample = Path(__file__).resolve().parents[1] / "agent-samples/tea-making-sample"
    monkeypatch.syspath_prepend(str(sample))
    app = importlib.import_module("tea_making_sample.app")
    models = load_models_config(sample / "yaml/models.local.json")
    models.vlm("vlm").adapter.capabilities.pop("json_schema")
    workflow = app.load_workflow(sample / "yaml/workflow.yaml")
    with pytest.raises(ValueError, match="vlm.*json_schema"):
        await app._run_session(None, models, workflow, None, None)


async def test_temperature_only_tea_workflow_requires_a_decision_backend(monkeypatch, tmp_path):
    from xr_ai_models import load_models_config

    sample = Path(__file__).resolve().parents[1] / "agent-samples/tea-making-sample"
    monkeypatch.syspath_prepend(str(sample))
    app = importlib.import_module("tea_making_sample.app")
    recipe = yaml.safe_load((sample / "yaml/workflow.yaml").read_text())
    heat = next(step for step in recipe["steps"] if step["id"] == "heat_water")
    heat.pop("next")
    recipe["task"]["start_step"] = heat["id"]
    recipe["steps"] = [heat]
    path = tmp_path / "heat.yaml"
    path.write_text(yaml.safe_dump(recipe))
    models = load_models_config(sample / "yaml/models.local.json")
    models.entries.pop("decision")
    with pytest.raises(ValueError, match="heat_water.*Clef.*decision"):
        app._make_observation_decisions(app.load_workflow(path), models)


@pytest.mark.parametrize("sample, package, entry_point, preset", [
    (sample, package, entry_point, preset.name)
    for sample, package, entry_point in (
        ("simple-vlm-example", "simple_vlm_example", "answer_visual_questions"),
        ("lab-instrument-monitoring", "lab_instrument_monitoring", "monitor_instruments"),
        ("tea-making-sample", "tea_making_sample", "run_tea_workflow"),
        ("xr-render-demo", "xr_render_demo", "run_xr_demo"),
    )
    for preset in sorted(
        (Path(__file__).resolve().parents[1] / "agent-samples" / sample / "yaml").glob("voice_gate*.yaml")
    )
])
@pytest.mark.parametrize("optional_batch_entry", [False, True])
async def test_shipped_speaker_mode_never_constructs_batch_client(
    sample, package, entry_point, preset, optional_batch_entry, monkeypatch, tmp_path,
):
    from xr_ai_models import load_models_config
    from xr_ai_voice import VoiceAgent, _runtime

    root = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(root / "agent-samples" / sample))
    monkeypatch.syspath_prepend(str(root / "agent-samples/xr-render-demo/scene"))
    app = importlib.import_module(f"{package}.app")
    model_file = "models.local.json" if sample == "tea-making-sample" else "models.json"
    profile = load_models_config(root / "agent-samples" / sample / "yaml" / model_file)
    assert "stt" not in profile.entries
    if optional_batch_entry:
        profile.entries["stt"] = load_models_config(root / "deployment/nim/models.yaml").entries["stt"]
    monkeypatch.setattr(app, "load_models_config", lambda *_args: profile)
    monkeypatch.setattr(app, "setup_logging", Mock())
    monkeypatch.setattr(_runtime, "make_stt", lambda *_args: pytest.fail("unused batch client constructed"))
    service = SimpleNamespace(chat=AsyncMock(), close=AsyncMock())
    for factory in ("make_llm", "make_vlm", "make_tts"):
        if hasattr(app, factory):
            monkeypatch.setattr(app, factory, lambda *_args: service)
    monkeypatch.setattr(app, "HubVoiceTransport", Mock())
    if sample == "tea-making-sample":
        monkeypatch.setattr(app, "RAGTools", Mock())
    if sample == "xr-render-demo":
        for constructor in ("SceneTools", "TrackingTools", "TextMemoryTools", "ImageRegistry",
                            "CurrentFrameTool", "SceneSupervisor", "RenderAgent"):
            monkeypatch.setattr(app, constructor, Mock())
        monkeypatch.setattr(app, "close_clients", AsyncMock())

    class WiringComplete(Exception):
        pass

    class CaptureVoice(VoiceAgent):
        def __init__(self, **kwargs):
            assert kwargs["stt"] is None
            assert kwargs["voice_gate"]._speaker.backend == "required"
            raise WiringComplete

    monkeypatch.setattr(app, "VoiceAgent", CaptureVoice)
    config = SimpleNamespace(
        models_config=tmp_path / model_file,
        workflow_config=root / "agent-samples/tea-making-sample/yaml/workflow.yaml",
        voice_gate_yaml=root / "agent-samples" / sample / "yaml" / preset,
        silence_duration=0.5, min_speech=0.2, silero_threshold=0.5, idle_timeout_secs=None,
        rag_endpoint="unused", scene_endpoint="unused", openxr_endpoint="unused",
        text_memory_dir=tmp_path, video_history_enabled=False,
    )
    with pytest.raises(WiringComplete):
        await getattr(app, entry_point)(config)
