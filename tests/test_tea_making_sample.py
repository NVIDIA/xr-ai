# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Focused contracts for the native tea-making sample."""

from __future__ import annotations

import asyncio
import importlib.util
import json
import math
import sys
from collections import deque
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import nemo_relay
import pytest
import yaml
from _stub_openai import StubOpenAI
from xr_ai_hub import FrameUnavailable
from xr_ai_interaction import ParticipantJoined, ParticipantLeft, ResponseOutput, UserQuery
from xr_ai_models import (
    ChatMessage,
    ChatResponse,
    DecisionAnswer,
    DecisionResponse,
    ToolCall,
    load_models_config,
    make_vlm,
)
from xr_ai_models import _factory as model_factory
from xr_ai_runtime import Agent, AgentRuntime, RuntimeContext, subscribe
from xr_ai_tools import Tool, ToolSet
from xr_ai_tools.current_frame import CurrentFrameRequest, ImageFrame
from xr_ai_tools.image import ImageReference, ImageRegistry
from xr_ai_tools.tool_calling import ToolCallRecord, ToolLoopResult
from xr_ai_tools.types import EmptyRequest
from xr_ai_tools.vision import ImageQueryChunk, ImageQueryRequest, ImageQueryResult
from xr_ai_voice import VOICE_OUTPUT_TOPIC
from xr_ai_web_events import WEB_EVENT_TOPIC, WebEvent, WebEventsAgent

_ROOT = Path(__file__).resolve().parents[1]
_SAMPLE = _ROOT / "agent-samples" / "tea-making-sample"
_WORKER = _SAMPLE / "worker"
sys.path.insert(0, str(_WORKER))

import tea_making_worker.foreground as foreground_module  # noqa: E402  # pyright: ignore[reportMissingImports]
from tea_making_worker.app import (  # noqa: E402  # pyright: ignore[reportMissingImports]
    _CLIENT_TEXT_TOPIC,
    _relay_event_log,
)
from tea_making_worker.background_context import (  # noqa: E402  # pyright: ignore[reportMissingImports]
    BackgroundContextAgent,
)
from tea_making_worker.change_watch import ChangeWatchAgent  # noqa: E402  # pyright: ignore[reportMissingImports]
from tea_making_worker.config import load_config  # noqa: E402  # pyright: ignore[reportMissingImports]
from tea_making_worker.events import (  # noqa: E402  # pyright: ignore[reportMissingImports]
    BACKGROUND_FACT_TOPIC,
    CHANGE_WATCH_RECORD_TOPIC,
    FOREGROUND_RECORD_TOPIC,
    GUIDANCE_NOTICE_TOPIC,
    GUIDANCE_RECORD_TOPIC,
    PARTICIPANT_CLEANUP_COMPLETE_TOPIC,
    PARTICIPANT_JOINED_TOPIC,
    PARTICIPANT_LEFT_TOPIC,
    TRANSCRIPT_RECORD_TOPIC,
    VIDEO_LOG_RECORD_TOPIC,
    BackgroundFact,
    ChangeWatchRecord,
    ForegroundRecord,
    GuidanceNotice,
    GuidanceRecord,
    ParticipantCleanupComplete,
    TranscriptRecord,
    VideoLogRecord,
)
from tea_making_worker.file_output import FileOutputAgent  # noqa: E402  # pyright: ignore[reportMissingImports]
from tea_making_worker.foreground import ForegroundAgent  # noqa: E402  # pyright: ignore[reportMissingImports]
from tea_making_worker.images import ParticipantImageAgent  # noqa: E402  # pyright: ignore[reportMissingImports]
from tea_making_worker.observation_decisions import (  # noqa: E402  # pyright: ignore[reportMissingImports]
    _sample_decision_questions,
)
from tea_making_worker.spec import load_workflow  # noqa: E402  # pyright: ignore[reportMissingImports]
from tea_making_worker.transcript import TranscriptAgent  # noqa: E402  # pyright: ignore[reportMissingImports]
from tea_making_worker.video_log import (  # noqa: E402  # pyright: ignore[reportMissingImports]
    VideoLogAgent,
    _is_no_change,
)
from tea_making_worker.web_events import TeaWebEventsAgent  # noqa: E402  # pyright: ignore[reportMissingImports]
from tea_making_worker.workflow import GuidanceAgent  # noqa: E402
from tea_making_worker.workflow_state import WorkflowStore  # noqa: E402  # pyright: ignore[reportMissingImports]
from tea_making_worker.workflow_tools import (  # noqa: E402  # pyright: ignore[reportMissingImports]
    AdvanceRequest,
    CurrentViewRequest,
    TemperatureThresholdRequest,
    TemperatureVerifyRequest,
    _TeaImageQueryTool,
    participant_current_view_tool,
    temperature_threshold_tool,
)


def _load_main():
    path = _SAMPLE / "main.py"
    spec = importlib.util.spec_from_file_location("tea_making_sample_main", path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_omni_supplies_both_language_and_vision() -> None:
    models = json.loads((_SAMPLE / "yaml/models.local.json").read_text())["models"]

    assert models["llm"]["endpoint"]["base_url"] == "http://localhost:8108"
    assert models["vlm"]["endpoint"]["base_url"] == "http://localhost:8108"
    assert models["vlm"]["adapter"]["capabilities"]["vision"] is True
    assert models["vlm"]["adapter"]["reasoning_field"] == "reasoning_content"
    assert all("deployment" not in model for model in models.values())
    assert "cosmos" not in json.dumps(models).lower()


def test_materialized_config_stays_inside_runtime_dir(tmp_path: Path) -> None:
    sample_main = _load_main()
    runtime_dir = tmp_path / "runtime"
    runtime_dir.mkdir()

    assert sample_main._materialize_worker_config(runtime_dir) == runtime_dir / "tea_making_worker.yaml"

    escaped = tmp_path / "escaped"
    escaped.mkdir()
    (escaped / "tea_making_worker.yaml").symlink_to(tmp_path / "elsewhere.yaml")
    with pytest.raises(ValueError, match="is outside"):
        sample_main._materialize_worker_config(escaped)


def test_launcher_declares_only_sample_owned_processes(tmp_path: Path) -> None:
    sample_main = _load_main()
    worker_config = sample_main._materialize_worker_config(
        tmp_path,
    )
    processes = sample_main._build_processes(worker_config)
    names = [process.name for process in processes]

    assert names == ["livekit", "hub", "rag", "worker", "web-frontend"]


def test_launcher_only_exposes_web_events_override() -> None:
    sample_main = _load_main()

    default = sample_main._parse_args([])
    exposed = sample_main._parse_args(["--expose-web-events"])

    assert default.expose_web_events is False
    assert exposed.expose_web_events is True
    assert _CLIENT_TEXT_TOPIC == "agent.response"


def test_web_event_config_defaults_and_validation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = load_config(_SAMPLE / "yaml/tea_making_worker.yaml")

    assert config.web_events_host == "127.0.0.1"
    assert config.web_events_port == 8092
    assert config.web_events_max_events == 5_000

    invalid = tmp_path / "invalid-web-events.yaml"
    invalid.write_text("web_events_host: ''\n")
    with pytest.raises(ValueError, match="web_events_host"):
        load_config(invalid)
    invalid.write_text("web_events_port: 70000\n")
    with pytest.raises(ValueError, match="web_events_port"):
        load_config(invalid)
    invalid.write_text("web_events_max_events: 0\n")
    with pytest.raises(ValueError, match="web_events_max_events"):
        load_config(invalid)

    sample_main = _load_main()
    exposed_config = sample_main._materialize_worker_config(
        tmp_path,
        expose_web_events=True,
    )
    assert load_config(exposed_config).web_events_host == "0.0.0.0"
    assert (
        load_config(exposed_config).voice_gate_yaml
        == _SAMPLE / "yaml/voice_gate.yaml"
    )

    custom_gate = tmp_path / "custom-voice.yaml"
    custom_gate.write_text("mode: hybrid\nmagic_phrases: [hey assistant]\n", encoding="utf-8")
    custom_source = tmp_path / "custom-worker.yaml"
    custom_source.write_text(
        (_SAMPLE / "yaml/tea_making_worker.yaml")
        .read_text()
        .replace("voice_gate.yaml", "custom-voice.yaml"),
        encoding="utf-8",
    )
    monkeypatch.setattr(sample_main, "_WORKER_CONFIG", custom_source)
    custom_config = sample_main._materialize_worker_config(tmp_path)
    assert load_config(custom_config).voice_gate_yaml == custom_gate


@pytest.mark.asyncio
async def test_typed_events_are_projected_to_web_topics() -> None:
    captured: list[tuple[WebEvent, str | None]] = []

    class Capture(Agent):
        def __init__(self) -> None:
            super().__init__()

        @subscribe(WEB_EVENT_TOPIC)
        async def event(self, event: WebEvent, ctx: RuntimeContext) -> None:
            captured.append((event, ctx.metadata.participant_id))

    runtime = AgentRuntime()
    runtime.register("web-event-adapter", TeaWebEventsAgent())
    runtime.register("capture", Capture())
    participant_id = "participant-web"
    publications = (
        (
            FOREGROUND_RECORD_TOPIC,
            ForegroundRecord(timestamp_us=1, query="What now?", response="Pour."),
        ),
        (
            GUIDANCE_RECORD_TOPIC,
            GuidanceRecord(
                timestamp_us=2,
                event="step.enter",
                message="Fill the kettle.",
            ),
        ),
        (
            GUIDANCE_NOTICE_TOPIC,
            GuidanceNotice(timestamp_us=3, text="The water is ready."),
        ),
        (
            BACKGROUND_FACT_TOPIC,
            BackgroundFact(
                timestamp_us=4,
                application="transcript",
                text="User mentioned Earl Grey.",
            ),
        ),
        (
            BACKGROUND_FACT_TOPIC,
            BackgroundFact(
                timestamp_us=5,
                application="change_watch",
                text="A hand was raised.",
            ),
        ),
        (
            BACKGROUND_FACT_TOPIC,
            BackgroundFact(
                timestamp_us=6,
                application="video_log",
                text="A person entered the room.",
            ),
        ),
        (
            CHANGE_WATCH_RECORD_TOPIC,
            ChangeWatchRecord(timestamp_us=7, record_type="started"),
        ),
        (
            CHANGE_WATCH_RECORD_TOPIC,
            ChangeWatchRecord(
                timestamp_us=8,
                record_type="observation",
                caption="A hand remains raised.",
            ),
        ),
        (
            TRANSCRIPT_RECORD_TOPIC,
            TranscriptRecord(
                timestamp_us=9,
                record_type="utterance",
                text="Start steeping.",
            ),
        ),
        (
            VIDEO_LOG_RECORD_TOPIC,
            VideoLogRecord(timestamp_us=10, record_type="observation", caption="A cup."),
        ),
        (PARTICIPANT_JOINED_TOPIC, ParticipantJoined()),
        (PARTICIPANT_LEFT_TOPIC, ParticipantLeft()),
    )

    async with runtime:
        for topic, event in publications:
            await runtime.publish(topic, event, participant_id=participant_id)

    assert [event.topic for event, _participant in captured] == [
        "foreground",
        "guidance.events",
        "guidance.notices",
        "background.change-watch",
        "background.video-log",
        "background.change-watch",
        "background.transcript",
        "participant.lifecycle",
        "participant.lifecycle",
    ]
    assert captured[3][0].payload == {"text": "A hand was raised."}
    assert captured[4][0].payload == {"text": "A person entered the room."}
    assert {participant for _event, participant in captured} == {participant_id}
    assert captured[-2][0].payload == {"event": "joined"}
    assert captured[-1][0].payload == {"event": "left"}


@pytest.mark.asyncio
async def test_change_watch_rejects_prose_as_invalid_model_output() -> None:
    chat = AsyncMock(
        return_value=ChatResponse("The hand is raised.", None, None, "stop", {})
    )

    agent = object.__new__(ChangeWatchAgent)
    agent._llm = SimpleNamespace(chat=chat)  # type: ignore[attr-defined]
    agent._event_prompt = "Compare and commit."  # type: ignore[attr-defined]

    with pytest.raises(ValueError):
        await agent._decide(
            SimpleNamespace(instruction="raised hands", captions=["Hands are down."]),
            "A hand is raised.",
        )

    assert chat.await_count == 1


@pytest.mark.asyncio
async def test_change_watch_accepts_typed_commit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def execute(_name, arguments, handler, *_args, **_kwargs):
        return await handler(arguments)

    monkeypatch.setattr("xr_ai_tools.tools.typed.tool_execute", execute)
    chat = AsyncMock(
        return_value=ChatResponse(
            "",
            None,
            [
                ToolCall(
                    id="change-commit",
                    name="change_watch__commit",
                    arguments=json.dumps(
                        {"important": True, "summary": "A hand was raised."}
                    ),
                )
            ],
            "tool_calls",
            {},
        )
    )

    agent = object.__new__(ChangeWatchAgent)
    agent._llm = SimpleNamespace(chat=chat)  # type: ignore[attr-defined]
    agent._event_prompt = "Compare and commit."  # type: ignore[attr-defined]

    decision = await agent._decide(
        SimpleNamespace(instruction="raised hands", captions=["Hands are down."]),
        "A hand is raised.",
    )

    assert decision is not None
    assert decision.important is True
    assert decision.summary == "A hand was raised."
    assert chat.await_count == 1


@pytest.mark.asyncio
async def test_video_log_rejects_prose_as_invalid_model_output() -> None:
    chat = AsyncMock(
        return_value=ChatResponse("A person entered.", None, None, "stop", {})
    )

    agent = object.__new__(VideoLogAgent)
    agent._llm = SimpleNamespace(chat=chat)  # type: ignore[attr-defined]
    agent._delta_prompt = "Compare and commit."  # type: ignore[attr-defined]
    agent._history_size = 5  # type: ignore[attr-defined]

    with pytest.raises(ValueError):
        await agent._generate_delta(
            SimpleNamespace(captions=["The room is empty."]),
            "A person is in the room.",
        )

    assert chat.await_count == 1


@pytest.mark.asyncio
async def test_video_log_accepts_typed_commit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def execute(_name, arguments, handler, *_args, **_kwargs):
        return await handler(arguments)

    monkeypatch.setattr("xr_ai_tools.tools.typed.tool_execute", execute)
    chat = AsyncMock(
        return_value=ChatResponse(
            "",
            None,
            [
                ToolCall(
                    id="video-commit",
                    name="video_log__commit",
                    arguments=json.dumps({"delta": "A person entered."}),
                )
            ],
            "tool_calls",
            {},
        )
    )

    agent = object.__new__(VideoLogAgent)
    agent._llm = SimpleNamespace(chat=chat)  # type: ignore[attr-defined]
    agent._delta_prompt = "Compare and commit."  # type: ignore[attr-defined]
    agent._history_size = 5  # type: ignore[attr-defined]

    delta = await agent._generate_delta(
        SimpleNamespace(captions=["The room is empty."]),
        "A person is in the room.",
    )

    assert delta is not None
    assert delta.delta == "A person entered."
    assert chat.await_count == 1


@pytest.mark.parametrize(
    "delta",
    (
        "No meaningful visual change.",
        "No meaningful visual changes; the scene remains stable.",
        "There was no meaningful visual change.",
    ),
)
def test_video_log_recognizes_no_change_variants(delta: str) -> None:
    assert _is_no_change(delta)
    assert not _is_no_change("A person entered the room.")
    assert not _is_no_change(
        "No meaningful visual change, but a person entered the room."
    )


@pytest.mark.asyncio
async def test_change_watch_records_classifier_failure_with_caption() -> None:
    participant_id = "participant-change-error"
    agent = object.__new__(ChangeWatchAgent)
    agent._states = {
        participant_id: SimpleNamespace(
            instruction="raised hands",
            captions=deque(["Hands are down."]),
            lock=asyncio.Lock(),
        )
    }
    agent._caption_prompt = "Describe the focused visual state."
    agent._images = SimpleNamespace(
        get_current_frame=SimpleNamespace(
            execute=AsyncMock(
                return_value=SimpleNamespace(image=ImageReference(uri="frame.jpg"))
            )
        )
    )
    agent._query_image = SimpleNamespace(
        execute=AsyncMock(
            return_value=ImageQueryResult(text="A hand is raised.", available=True)
        )
    )
    agent._decide = AsyncMock(side_effect=ValueError("invalid classifier output"))
    agent._publish_error = AsyncMock()

    await agent._observe(participant_id)

    error = agent._publish_error.await_args
    assert error.args[0] == participant_id
    assert error.args[1] is agent._states[participant_id]
    assert error.args[3] == "invalid classifier output"
    assert error.kwargs == {"caption": "A hand is raised."}


@pytest.mark.asyncio
async def test_video_log_records_classifier_failure_with_caption() -> None:
    participant_id = "participant-video-error"
    agent = object.__new__(VideoLogAgent)
    agent._states = {
        participant_id: SimpleNamespace(
            captions=deque(["The room is empty."]),
            lock=asyncio.Lock(),
        )
    }
    agent._caption_prompt = "Describe the current scene."
    agent._images = SimpleNamespace(
        get_current_frame=SimpleNamespace(
            execute=AsyncMock(
                return_value=SimpleNamespace(image=ImageReference(uri="frame.jpg"))
            )
        )
    )
    agent._query_image = SimpleNamespace(
        execute=AsyncMock(
            return_value=ImageQueryResult(
                text="A person entered the room.",
                available=True,
            )
        )
    )
    agent._generate_delta = AsyncMock(
        side_effect=ValueError("invalid classifier output")
    )
    agent._publish_error = AsyncMock()

    await agent._observe(participant_id)

    error = agent._publish_error.await_args
    assert error.args[0] == participant_id
    assert error.args[2] == "invalid classifier output"
    assert error.kwargs == {"caption": "A person entered the room."}


@pytest.mark.asyncio
async def test_video_log_first_frame_is_a_baseline_observation() -> None:
    participant_id = "participant-video-baseline"
    state = SimpleNamespace(captions=deque(), lock=asyncio.Lock())
    agent = object.__new__(VideoLogAgent)
    agent._states = {participant_id: state}
    agent._caption_prompt = "Describe the current scene."
    agent._images = SimpleNamespace(
        get_current_frame=SimpleNamespace(
            execute=AsyncMock(
                return_value=SimpleNamespace(image=ImageReference(uri="frame.jpg"))
            )
        )
    )
    agent._query_image = SimpleNamespace(
        execute=AsyncMock(
            return_value=ImageQueryResult(text="The room is empty.", available=True)
        )
    )
    agent._generate_delta = AsyncMock()
    agent._publish_record = AsyncMock()

    await agent._observe(participant_id)

    record = agent._publish_record.await_args.args[1]
    assert record.record_type == "observation"
    assert record.caption == "The room is empty."
    assert record.delta == ""
    assert list(state.captions) == ["The room is empty."]
    agent._generate_delta.assert_not_awaited()


@pytest.mark.asyncio
async def test_web_viewer_surrounds_runtime_lifecycle() -> None:
    runtime = AgentRuntime()
    viewer = runtime.register(
        "web-events",
        WebEventsAgent(host="127.0.0.1", port=0, max_events=8),
    )
    runtime.register("web-event-adapter", TeaWebEventsAgent())

    assert not viewer.running
    async with viewer:
        assert viewer.running
        async with runtime:
            await runtime.publish(
                PARTICIPANT_JOINED_TOPIC,
                ParticipantJoined(),
                participant_id="participant-live",
            )
        assert viewer.running
    assert not viewer.running


def test_published_guide_covers_architecture_and_adaptation() -> None:
    guide = (_ROOT / "docs/source/reference/tea-making-sample.md").read_text()

    assert "## Architecture" in guide
    assert "## Source map" in guide
    assert "## Connecting a backend" in guide
    assert "## Live inspection and durable output" in guide
    assert "## Adapting the sample" in guide
    assert "## Lifecycle invariants" in guide
    assert "GuidanceAgent" in guide
    assert "BackgroundContextAgent" in guide
    assert "TeaWebEventsAgent" in guide


def test_workflow_requires_explicit_advancement() -> None:
    workflow = load_workflow(_SAMPLE / "yaml/workflow.yaml")
    store = WorkflowStore(workflow)
    session = store.get("participant-1")

    store.start(session)
    assert session.step_id == "identify"
    assert session.active
    assert "not complete" in store.advance(session, skip=False).lower()
    assert session.step_id == "identify"

    store.advance(session, skip=True)
    assert session.step_id == "fill_water"
    assert session.state["tea_ready"] is True
    assert session.active


def test_workflow_rejects_incomplete_completion_and_transitions_atomically() -> None:
    workflow = load_workflow(_SAMPLE / "yaml/workflow.yaml")
    store = WorkflowStore(workflow)
    session = store.get("participant-invalid")
    store.start(session)
    store.observe(session, "accepted")

    rejected = store.commit(session, {"tea_ready": True}, "")

    assert rejected.accepted is False
    assert "tea_name" in rejected.message
    assert "tea_ready" not in session.state

    session.state["tea_ready"] = True
    store.advance(session, skip=False)
    assert session.step_id == "fill_water"
    revision = session.revision
    with pytest.raises(ValueError, match="target_temperature_c"):
        store.advance(session, skip=True)
    assert session.step_id == "fill_water"
    assert session.state["water_filled"] is False
    assert session.revision == revision


def test_skipping_completed_step_preserves_verified_state() -> None:
    workflow = load_workflow(_SAMPLE / "yaml/workflow.yaml")
    store = WorkflowStore(workflow)
    session = store.get("participant-verified")
    store.start(session)
    store.observe(session, "accepted")
    accepted = store.commit(
        session,
        {
            "tea_name": "Twinings Earl Grey",
            "target_temperature_c": 100,
            "steep_duration_s": 180,
            "guidance_source": "package",
            "tea_ready": True,
        },
        "",
    )
    assert accepted.complete is True

    message = store.advance(session, skip=True)

    assert session.step_id == "fill_water"
    assert session.state["tea_name"] == "Twinings Earl Grey"
    assert session.state["target_temperature_c"] == 100
    assert session.state["guidance_source"] == "package"
    assert "generic" not in message.lower()


def test_skipping_steeping_detection_also_skips_the_timer() -> None:
    workflow = load_workflow(_SAMPLE / "yaml/workflow.yaml")
    store = WorkflowStore(workflow)
    session = store.get("participant-skip")
    store.start(session)
    store.advance(session, skip=True)
    store.advance(session, skip=True)
    store.advance(session, skip=True)
    assert session.step_id == "start_steeping"

    message = store.advance(session, skip=True)

    assert session.active is False
    assert session.step_id is None
    assert "guidance complete" in message.lower()
    assert "steeping_started_at_us" not in session.state


def test_workflow_enforces_consecutive_model_judgments() -> None:
    workflow = load_workflow(_SAMPLE / "yaml/workflow.yaml")
    store = WorkflowStore(workflow)
    session = store.get("participant-2")
    store.start(session)
    store.advance(session, skip=True)
    store.advance(session, skip=True)

    store.observe(session, "accepted")
    rejected = store.commit(session, {"heating_started": True}, "")
    assert not rejected.accepted
    assert session.state["heating_started"] is False

    store.observe(session, "accepted")
    accepted = store.commit(session, {"heating_started": True}, "")
    assert accepted.accepted
    assert accepted.complete
    assert session.state["heating_started"] is True
    assert session.step_id == "heat_water"


@pytest.mark.asyncio
async def test_temperature_threshold_is_independent_of_tea_target() -> None:
    workflow = load_workflow(_SAMPLE / "yaml/workflow.yaml")
    tool = temperature_threshold_tool()

    at_threshold = await tool.execute(
        TemperatureThresholdRequest(
            reading=50,
            unit="celsius",
            threshold_c=50,
        )
    )
    above_threshold = await tool.execute(
        TemperatureThresholdRequest(
            reading=55,
            unit="celsius",
            threshold_c=50,
        )
    )

    assert at_threshold.above is False
    assert above_threshold.above is True
    assert "temperature__verify" in workflow.step("heat_water").voice.tools


@pytest.mark.asyncio
@pytest.mark.parametrize("use_defaults", (True, False))
async def test_heat_readiness_uses_fresh_displayed_readings_and_the_active_target(use_defaults: bool) -> None:
    workflow = load_workflow(_SAMPLE / "yaml/workflow.yaml")
    decision_questions = _sample_decision_questions(workflow)
    assert {"fill_water", "start_steeping"} <= decision_questions.keys()
    assert "heat_water" not in decision_questions
    decisions = SimpleNamespace(decide=AsyncMock(side_effect=[
        _temperature_unit_decision(choice)
        for choice in ("celsius", "absent", "unusable", "fahrenheit", "celsius", "fahrenheit", "fahrenheit", "celsius")
    ]))
    llm = SimpleNamespace(chat=AsyncMock(side_effect=AssertionError("heat must not ask a model to commit")))
    frame_source = SimpleNamespace(execute=AsyncMock())
    vision = SimpleNamespace(_read_temperature=AsyncMock())
    guidance = GuidanceAgent(
        workflow=workflow,
        llm=llm,  # type: ignore[arg-type]
        current_frame=frame_source,  # type: ignore[arg-type]
        image_query=vision,  # type: ignore[arg-type]
        rag=SimpleNamespace(),  # type: ignore[arg-type]
        decisions=decisions,  # type: ignore[arg-type]
    )
    session = guidance.store.get("participant-temp")
    guidance.store.start(session)
    if not use_defaults:
        guidance.store.observe(session, "accepted")
        assert guidance.store.commit(
            session,
            {
                "tea_name": "Example Green Tea",
                "target_temperature_c": 93.2,
                "steep_duration_s": 120,
                "guidance_source": "package",
                "tea_ready": True,
            },
            "",
        ).complete
    guidance.store.advance(session, skip=use_defaults)
    guidance.store.advance(session, skip=True)
    assert session.step_id == "heat_water"
    target = 93 if use_defaults else 93.2
    target_f = 199.4 if use_defaults else 199.76
    assert session.state["target_temperature_c"] == target
    tools = guidance.active_tools(session.participant_id)
    assert tools is not None
    advance = tools.get("workflow__advance")
    verify = tools.get("temperature__verify")
    assert advance is not None and verify is not None

    assert (await verify.execute(TemperatureVerifyRequest(reading=100, unit="celsius"))).ready
    assert session.evidence_hits == 0
    assert "not complete" in (await advance.execute(AdvanceRequest())).message

    observations = [
        (1, 98, "C", 1),
        (1, 98, "C", 1),  # Same source frame cannot confirm twice.
        (2, 212, None, 1),
        (3, 212, "°", 1),
        (4, 212, "W", 1),
        (5, None, "F", 1),
        (6, "212", "F", 1),
        (7, 100, "F", 0),  # 100°F is below either brewing target.
        (8, target, "C", 1),
        (9, math.nextafter(target_f, -math.inf), "F", 0),
        (10, target_f, "℉", 1),
        (11, target, "℃", 2),
    ]
    for position, value, unit, expected_hits in observations:
        await _temperature_tick(guidance, session, position, _temperature_caption(value, unit))
        assert session.evidence_hits == expected_hits
        assert guidance.store.step_complete(session) == (expected_hits == 2)
        assert session.step_id == "heat_water"

    assert frame_source.execute.await_args.args[0].participant_id == session.participant_id
    assert "Read the kettle or thermometer display" in vision._read_temperature.await_args.args[0].query
    assert "displayed temperature meets the brewing target" in guidance.store.drain_notices(session)[-1]
    llm.chat.assert_not_awaited()
    assert [call.args[0] for call in decisions.decide.await_args_list] == [
        {"visible_unit_text": text} for text in ("C", "°", "W", "F", "C", "F", "℉", "℃")
    ]
    assert all(set(call.args[1]) == {"unit"} for call in decisions.decide.await_args_list)
    await advance.execute(AdvanceRequest())
    assert session.step_id == "start_steeping"


def _temperature_unit_decision(choice: str) -> DecisionResponse:
    return DecisionResponse({"unit": DecisionAnswer(choice, 1.0, {choice: 1.0})}, "clef", {}, {})


@pytest.mark.parametrize(
    ("response", "error", "message"),
    [
        (None, httpx.ConnectError("provider internals"), "VLM server unavailable"),
        (ChatResponse('{"value": 90, "unit": "C"}', None, None, "length", {}), None, "truncated"),
        (ChatResponse("", None, None, "stop", {}), None, "did not produce an answer"),
    ],
)
async def test_temperature_vlm_failure_records_unavailable_trigger(response, error, message) -> None:
    images = ImageRegistry()
    reference = images.put(b"jpeg bytes", owner="active")
    frame = ImageFrame(
        image=reference, width=1, height=1, timestamp_us=1, sequence=1, participant_id="active", track_id="test",
    )
    vlm = SimpleNamespace(ask_image=AsyncMock(return_value=response, side_effect=error))
    decisions = SimpleNamespace(decide=AsyncMock())
    guidance = GuidanceAgent(
        workflow=load_workflow(_SAMPLE / "yaml/workflow.yaml"),
        llm=SimpleNamespace(),
        current_frame=SimpleNamespace(execute=AsyncMock(return_value=frame)),
        image_query=_TeaImageQueryTool(images=images, vlm=vlm, system_prompt=""),
        rag=SimpleNamespace(),
        decisions=decisions,
    )
    _activate_test_step(guidance, "heat_water")
    session = guidance.store.get("active")
    await guidance._tick(session)
    vlm.ask_image.assert_awaited_once()
    decisions.decide.assert_not_awaited()
    assert session.evidence_hits == 0
    events = guidance.store.drain_events(session)
    assert events[-1].event == "trigger.unavailable"
    assert message in events[-1].message
    assert "provider internals" not in events[-1].message


async def test_temperature_image_query_propagates_cancellation() -> None:
    images = ImageRegistry()
    image = images.put(b"display", owner="active")
    started = asyncio.Event()
    finished = asyncio.Event()

    async def ask_image(*_args, **_kwargs):
        try:
            started.set()
            await asyncio.Future()
        finally:
            finished.set()

    tool = _TeaImageQueryTool(
        images=images, vlm=SimpleNamespace(ask_image=ask_image), system_prompt="",
    )
    request = ImageQueryRequest(image=image, query="Read its value.")
    pending = asyncio.create_task(tool._read_temperature(request))
    await started.wait()
    pending.cancel()
    with pytest.raises(asyncio.CancelledError):
        await pending
    assert finished.is_set()


def _temperature_caption(value, unit):
    return ImageQueryResult(text=json.dumps({"value": value, "unit": unit}))


@pytest.mark.parametrize("nim", [False, True])
async def test_temperature_image_query_sends_schema_on_the_wire(nim, monkeypatch) -> None:
    models = load_models_config(_ROOT / "deployment/nim/models.yaml" if nim else _SAMPLE / "yaml/models.local.json")
    if nim:
        # The documented tea-specific opt-in keeps all other preset capabilities.
        models.vlm("vlm").adapter.capabilities["json_schema"] = True
    stub = StubOpenAI()
    stub.set_chat_message(content='{"value": 93, "unit": "C"}')
    constructor = model_factory.OpenAICompatVLM
    images = ImageRegistry()
    image = images.put(b"\x89PNG\r\n\x1a\n", owner="participant")
    async with stub.client() as http:
        monkeypatch.setattr(model_factory, "OpenAICompatVLM", lambda **kwargs: constructor(client=http, **kwargs))
        async with make_vlm(models, "vlm") as vlm:
            tool = _TeaImageQueryTool(
                images=images,
                vlm=vlm,
                system_prompt="Read the visible display.",
            )
            result = await tool._read_temperature(ImageQueryRequest(image=image, query="Read its value."))
    assert result.available and json.loads(result.text) == {"value": 93, "unit": "C"}
    request = stub.last_json()
    assert request["model"] == ("nvidia/cosmos3-nano-reasoner" if nim else "llm")
    assert request["messages"][-1]["content"][0]["image_url"]["url"].startswith("data:image/png;base64,")
    response_format = request["response_format"]
    assert response_format["type"] == "json_schema"
    schema = response_format["json_schema"]["schema"]
    assert schema["required"] == ["value", "unit"]
    assert schema["additionalProperties"] is False
    assert schema["properties"]["unit"]["anyOf"] == [{"type": "string"}, {"type": "null"}]


async def _temperature_tick(guidance, session, sequence, caption):
    guidance._current_frame.execute.return_value = ImageFrame(
        image=ImageReference(uri=f"frame-{sequence}.jpg"),
        width=2,
        height=2,
        timestamp_us=sequence * 1_000,
        sequence=sequence,
        participant_id=session.participant_id,
        track_id="camera",
    )
    is_temperature = guidance.store.active_step(session).agent.mode == "temperature"
    query = guidance._image_query._read_temperature if is_temperature else guidance._image_query.execute
    query.return_value = caption
    session.next_tick = 0
    await guidance._tick(session)


async def _temperature_foreground_turn(foreground, text, turn_id):
    ctx = SimpleNamespace(
        metadata=SimpleNamespace(participant_id="active", message_id=turn_id),
        publish=AsyncMock(),
    )
    await foreground.answer(UserQuery(text=text, timestamp_us=50), ctx)
    await foreground._tasks["active"]
    return next(
        call.args[1].response
        for call in ctx.publish.await_args_list
        if call.args[0] is FOREGROUND_RECORD_TOPIC
    )


@pytest.mark.asyncio
async def test_declared_instrument_unit_enables_two_fresh_readings_and_keeps_native_gate() -> None:
    foreground = _foreground_for_route_test("shared", step_id="heat_water")
    foreground._llm.chat = AsyncMock(return_value=ChatResponse("I can help.", None, [], "stop", {}))
    guidance = foreground._guidance
    guidance._current_frame = SimpleNamespace(execute=AsyncMock())
    decisions = AsyncMock(side_effect=[
        _temperature_unit_decision(choice)
        for choice in ("celsius", "unusable", "absent", "celsius", "celsius")
    ])
    guidance._decisions = SimpleNamespace(decide=decisions)
    session = guidance.store.get("active")
    await _temperature_tick(guidance, session, 1, _temperature_caption(212, None))
    decisions.assert_not_awaited()
    assert session.evidence_hits == 0
    for index, wording in enumerate((
        "Is my kettle display in Fahrenheit?",
        "The recipe says 200 degrees Fahrenheit.",
        "I want the kettle set to 200 degrees Fahrenheit.",
        "My kettle is set to 200 degrees Fahrenheit.",
        "Can you answer in Fahrenheit?",
        "Someone said 'my kettle is in Fahrenheit'.",
        "My kettle is not in Fahrenheit.",
        "My kettle is in Fahrenheit, not Fahrenheit.",
        "Fahrenheit",
        "My kettle is in Kelvin.",
    )):
        assert await _temperature_foreground_turn(foreground, wording, f"unrelated-{index}") == "I can help."
        assert session._instrument_unit is None
    query = "My kettle display is in Fahrenheit."
    assert "use Fahrenheit" in await _temperature_foreground_turn(foreground, query, "declared-f")
    await _temperature_foreground_turn(foreground, "Is it hot enough?", "follow-up")
    messages = foreground._llm.chat.await_args.args[0]
    assert json.loads(messages[-1].content)["state"]["instrument_unit"] == "fahrenheit"
    assert session._instrument_unit.turn_id == "declared-f"
    assert session._instrument_unit.text == query
    decisions.assert_not_awaited()

    for index, caption, hits in (
        (2, _temperature_caption(212, "C"), 0),
        (3, _temperature_caption(212, "W"), 0),
        (4, _temperature_caption(210, "°"), 1),
        (4, _temperature_caption(210, "°"), 1),
        (5, _temperature_caption(None, None), 1),
        (6, _temperature_caption(210, None), 2),
    ):
        await _temperature_tick(guidance, session, index, caption)
        assert session.evidence_hits == hits
        assert guidance.store.step_complete(session) == (hits == 2)
    assert decisions.await_count == 3
    assert session.step_id == "heat_water"
    advance = guidance.active_tools("active").get("workflow__advance")
    await _temperature_foreground_turn(foreground, "My kettle displays Celsius, not Fahrenheit.", "revised")
    assert session.evidence_hits == 0
    assert "not complete" in (await advance.execute(AdvanceRequest())).message
    assert not any("meets the brewing target" in notice for notice in guidance.store.drain_notices(session))
    for position in (7, 8):
        await _temperature_tick(guidance, session, position, _temperature_caption(93, "C"))
    assert decisions.await_count == 5
    await advance.execute(AdvanceRequest())
    assert session.step_id == "start_steeping"
    assert session._instrument_unit is None


async def test_late_temperature_unit_decision_cannot_credit_a_corrected_declaration() -> None:
    foreground = _foreground_for_route_test("shared", step_id="heat_water")
    guidance = foreground._guidance
    guidance._current_frame = SimpleNamespace(execute=AsyncMock())
    session = guidance.store.get("active")
    assert "use Fahrenheit" in await _temperature_foreground_turn(
        foreground, "My kettle displays Fahrenheit.", "first"
    )
    started, release = asyncio.Event(), asyncio.Event()

    async def classify(*_args, **_kwargs):
        started.set()
        await release.wait()
        return _temperature_unit_decision("absent")

    guidance._decisions = SimpleNamespace(decide=AsyncMock(side_effect=classify))
    pending = asyncio.create_task(_temperature_tick(guidance, session, 1, _temperature_caption(210, "°")))
    await asyncio.wait_for(started.wait(), timeout=2)
    try:
        response = await asyncio.wait_for(
            _temperature_foreground_turn(foreground, "My kettle displays Celsius.", "correction"),
            timeout=2,
        )
        assert "use Celsius" in response
    finally:
        release.set()
        await pending
    assert session.evidence_hits == 0
    assert session.state["heating_started"] is False
    await _temperature_tick(guidance, session, 2, _temperature_caption(210, None))
    assert session.evidence_hits == 1
    guidance._decisions.decide.assert_awaited_once()


async def test_failed_temperature_unit_decision_does_not_use_the_declaration() -> None:
    foreground = _foreground_for_route_test("shared", step_id="heat_water")
    guidance = foreground._guidance
    guidance._current_frame = SimpleNamespace(execute=AsyncMock())
    session = guidance.store.get("active")
    assert "use Fahrenheit" in await _temperature_foreground_turn(
        foreground, "My kettle displays Fahrenheit.", "first"
    )
    guidance._decisions = SimpleNamespace(decide=AsyncMock(side_effect=RuntimeError("Clef unavailable")))
    with pytest.raises(RuntimeError, match="Clef unavailable"):
        await _temperature_tick(guidance, session, 1, _temperature_caption(210, "W"))
    assert session.evidence_hits == 0
    assert session.state["heating_started"] is False


@pytest.mark.asyncio
@pytest.mark.parametrize("change", ("correction", "skip", "reset"))
async def test_pending_temperature_transcription_cannot_survive_context_change(change) -> None:
    foreground = _foreground_for_route_test("shared", step_id="heat_water")
    foreground._llm.chat = AsyncMock(return_value=ChatResponse("I can help.", None, [], "stop", {}))
    guidance = foreground._guidance
    guidance._current_frame = SimpleNamespace(execute=AsyncMock())
    session = guidance.store.get("active")
    await _temperature_foreground_turn(foreground, "My thermometer is in Fahrenheit.", "first")
    await _temperature_tick(guidance, session, 1, _temperature_caption(212, None))
    assert session.evidence_hits == 1

    started, release = asyncio.Event(), asyncio.Event()

    async def transcribe(*_args, **_kwargs):
        started.set()
        await release.wait()
        return _temperature_caption(212, None)

    guidance._image_query._read_temperature.side_effect = transcribe
    pending = asyncio.create_task(
        _temperature_tick(guidance, session, 2, _temperature_caption(212, None))
    )
    await asyncio.wait_for(started.wait(), timeout=2)
    tools = guidance.active_tools("active")
    if change == "correction":
        wording = "Correction, my thermometer display is Celsius, not Fahrenheit."
        assert "use Celsius" in await _temperature_foreground_turn(foreground, wording, "correction")
    elif change == "skip":
        await tools.get("workflow__advance").execute(AdvanceRequest(skip=True))
    else:
        await tools.get("workflow__reset").execute(EmptyRequest())
    release.set()
    await pending
    assert session.evidence_hits == 0
    assert session.state["heating_started"] is False
    if change == "correction":
        guidance._image_query._read_temperature.side_effect = None
        await _temperature_tick(guidance, session, 3, _temperature_caption(100, None))
        assert session.evidence_hits == 1
        await _temperature_foreground_turn(foreground, "My thermometer reads Celsius.", "same")
        assert session.evidence_hits == 1
    else:
        assert session._instrument_unit is None


@pytest.mark.asyncio
async def test_renamed_heat_step_uses_native_verifier_and_configured_view_question(tmp_path: Path) -> None:
    raw = yaml.safe_load((_SAMPLE / "yaml/workflow.yaml").read_text())
    heat = next(step for step in raw["steps"] if step["id"] == "heat_water")
    heat["id"] = "reach_brew_target"
    for step in raw["steps"]:
        if step.get("next") == "heat_water":
            step["next"] = heat["id"]
    identify = next(step for step in raw["steps"] if step["id"] == "identify")
    identify["id"] = "heat_water"
    identify["complete_when"]["heating_started"] = False
    raw["task"]["start_step"] = identify["id"]
    question = "Transcribe the display as a JSON object with value and unit."
    heat["trigger"]["arguments"]["question"] = question
    heat["complete_when"]["water_filled"] = True
    path = tmp_path / "workflow.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    foreground = _foreground_for_route_test("shared", step_id=identify["id"], workflow_path=path)
    foreground._llm.chat = AsyncMock(return_value=ChatResponse("I can help.", None, [], "stop", {}))
    guidance = foreground._guidance
    guidance._current_frame = SimpleNamespace(execute=AsyncMock())
    guidance._image_query.execute = AsyncMock()
    guidance._llm.chat = AsyncMock(return_value=_commit_response({}, evidence="unknown"))
    decide = AsyncMock(side_effect=AssertionError("heat must not call Clef"))
    guidance._decisions = SimpleNamespace(decide=decide)
    session = guidance.store.get("active")
    utterance = "The kettle displays Celsius."
    assert await _temperature_foreground_turn(foreground, utterance, "identify-unit") == "I can help."
    assert session._instrument_unit is None
    await _temperature_tick(guidance, session, 1, ImageQueryResult(text="Unclear package"))
    guidance._llm.chat.assert_awaited_once()
    guidance._llm.chat.reset_mock()
    _activate_test_step(guidance, heat["id"])
    assert "use Celsius" in await _temperature_foreground_turn(foreground, utterance, "heat-unit")
    valid = _temperature_caption(93, None)
    session.state["water_filled"] = False
    await _temperature_tick(guidance, session, 1, valid)
    assert session.evidence_hits == 0
    assert session.state["heating_started"] is False
    assert session.state["water_filled"] is False
    session.state["water_filled"] = True
    await _temperature_tick(guidance, session, 2, valid)
    assert session.evidence_hits == 1
    for position, malformed in enumerate((
        "The display reads 100°C.",
        '```json\n{"value": 100, "unit": "°C"}\n```',
        '{"value": 100, "unit": "C", "role": "current"}',
        '{"value": "100", "unit": "C"}',
    ), 3):
        await _temperature_tick(guidance, session, position, ImageQueryResult(text=malformed))
        assert session.evidence_hits == 1
        assert not guidance.store.step_complete(session)
    await _temperature_tick(guidance, session, 7, valid)
    assert guidance.store.step_complete(session)
    assert guidance._image_query._read_temperature.await_args.args[0].query == question
    guidance._llm.chat.assert_not_awaited()
    decide.assert_not_awaited()
    advance = guidance.active_tools("active").get("workflow__advance")
    await advance.execute(AdvanceRequest())
    assert session._instrument_unit is None
    assert session.step_id == "start_steeping"


@pytest.mark.parametrize(
    ("overrides", "error"),
    [
        ({"complete_when": {"heating_started": False}}, "heating_started"),
        ({"writes": []}, "heating_started"),
        ({"trigger": {"function": "clock__timer", "interval_s": 2}}, "current_view"),
    ],
)
def test_heat_step_rejects_incompatible_configuration(tmp_path: Path, overrides, error) -> None:
    raw = yaml.safe_load((_SAMPLE / "yaml/workflow.yaml").read_text())
    heat = next(step for step in raw["steps"] if step["id"] == "heat_water")
    heat.update(overrides)
    path = tmp_path / "workflow.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(ValueError, match=error):
        load_workflow(path)


@pytest.mark.asyncio
async def test_temperature_mode_honors_configured_evidence_count(tmp_path: Path) -> None:
    raw = yaml.safe_load((_SAMPLE / "yaml/workflow.yaml").read_text())
    heat = next(step for step in raw["steps"] if step["id"] == "heat_water")
    heat["evidence"]["consecutive"] = 1
    path = tmp_path / "workflow.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    guidance = GuidanceAgent(
        workflow=load_workflow(path),
        llm=SimpleNamespace(),
        current_frame=SimpleNamespace(execute=AsyncMock()),
        image_query=SimpleNamespace(_read_temperature=AsyncMock()),
        rag=SimpleNamespace(),
    )
    guidance._decisions = SimpleNamespace(decide=AsyncMock(return_value=_temperature_unit_decision("celsius")))
    _activate_test_step(guidance, "heat_water")
    session = guidance.store.get("active")
    await _temperature_tick(guidance, session, 1, _temperature_caption(93, "C"))
    assert guidance.store.step_complete(session)


@pytest.mark.asyncio
async def test_heat_skip_leaves_temperature_unverified() -> None:
    guidance = GuidanceAgent(
        workflow=load_workflow(_SAMPLE / "yaml/workflow.yaml"),
        llm=SimpleNamespace(),  # type: ignore[arg-type]
        current_frame=SimpleNamespace(),  # type: ignore[arg-type]
        image_query=SimpleNamespace(),  # type: ignore[arg-type]
        rag=SimpleNamespace(),  # type: ignore[arg-type]
    )
    session = guidance.store.get("participant-skip-temperature")
    guidance.store.start(session)
    guidance.store.advance(session, skip=True)
    guidance.store.advance(session, skip=True)
    tools = guidance.active_tools(session.participant_id)
    assert tools is not None
    advance = tools.get("workflow__advance")
    assert advance is not None

    result = await advance.execute(AdvanceRequest(skip=True))

    assert session.step_id == "start_steeping"
    assert not session.state["heating_started"]
    assert "I skipped the temperature check" in result.message


def _commit_response(
    updates: dict[str, bool | int | float | str],
    *,
    evidence: str | None = "rejected",
) -> ChatResponse:
    arguments = {"updates": updates, "message": ""}
    if evidence is not None:
        arguments["evidence"] = evidence
    return ChatResponse(
        "",
        None,
        [
            ToolCall(
                id="commit-1",
                name="workflow__commit",
                arguments=json.dumps(arguments),
            )
        ],
        "tool_calls",
        {},
    )


def _guidance_for_observation(llm: object, decisions=None, *, workflow=None) -> GuidanceAgent:
    return GuidanceAgent(
        workflow=workflow if workflow is not None else load_workflow(_SAMPLE / "yaml/workflow.yaml"),
        llm=llm,  # type: ignore[arg-type]
        current_frame=SimpleNamespace(),  # type: ignore[arg-type]
        image_query=SimpleNamespace(),  # type: ignore[arg-type]
        rag=SimpleNamespace(),  # type: ignore[arg-type]
        decisions=decisions,
    )


def _decision_response(choice: str) -> DecisionResponse:
    return DecisionResponse({"completion": DecisionAnswer(choice, 1.0, {choice: 1.0})}, "clef", {}, {})


async def _observe_caption(
    guidance: GuidanceAgent,
    participant_id: str,
    caption: str,
) -> None:
    session = guidance.store.get(participant_id)
    assert session.step_id is not None
    step = guidance.workflow.step(session.step_id)
    await guidance._observe(
        session,
        step,
        caption,
        dict(session.state),
        session.revision,
    )


@pytest.mark.asyncio
async def test_water_trigger_forwards_caption_and_counts_clef_decisions() -> None:
    cases = (
        ("The bare bottom of the open saucepan is dry.", "negative", 0, False),
        ("A visible liquid line runs along the inside of the saucepan.", "positive", 1, False),
        ("A depiction shows a kettle half filled with clear liquid.", "unknown", 1, False),
        ("The physical kettle is directly visible, but its lid is closed.", "unknown", 1, False),
        ("Clear water ripples in the open saucepan in front of the user.", "positive", 2, True),
    )
    current_frame = SimpleNamespace(
        execute=AsyncMock(return_value=SimpleNamespace(image=ImageReference(uri="frame.jpg"))),
    )
    vision = SimpleNamespace(
        execute=AsyncMock(side_effect=[ImageQueryResult(text=caption) for caption, *_ in cases]),
    )
    judge = SimpleNamespace(chat=AsyncMock())
    decisions = SimpleNamespace(
        decide=AsyncMock(side_effect=[_decision_response(choice) for _, choice, _, _ in cases]),
    )
    workflow = load_workflow(_SAMPLE / "yaml/workflow.yaml")
    questions = _sample_decision_questions(workflow)
    guidance = GuidanceAgent(
        workflow=workflow,
        llm=judge,
        current_frame=current_frame,
        image_query=vision,
        rag=SimpleNamespace(),
        decisions=decisions,
    )
    session = guidance.store.get("participant-water-judgment")
    guidance.store.start(session)
    guidance.store.advance(session, skip=True)
    step = workflow.step("fill_water")

    for (caption, _, hits, complete) in cases:
        observation = await guidance._trigger(session.participant_id, step, dict(session.state))
        assert observation.available
        assert observation.value == caption
        assert vision.execute.await_args.args[0].query == step.trigger.arguments["question"]
        await _observe_caption(guidance, session.participant_id, observation.value)
        assert decisions.decide.await_args.args == (
            {"observation": caption}, {"completion": questions["fill_water"]},
        )
        assert questions["fill_water"].instructions == step.agent.prompt
        assert session.evidence_hits == hits
        assert session.state["water_filled"] is complete
        assert session.step_id == "fill_water"

    guidance.store.advance(session, skip=False)
    assert session.step_id == "heat_water"
    assert decisions.decide.await_count == len(cases)
    judge.chat.assert_not_awaited()

@pytest.mark.asyncio
@pytest.mark.parametrize("missing_service", [False, True])
async def test_clef_failure_does_not_fall_back_to_writable_llm_tools(missing_service: bool) -> None:
    llm = SimpleNamespace(chat=AsyncMock())
    decisions = None if missing_service else SimpleNamespace(
        decide=AsyncMock(side_effect=RuntimeError("Clef unavailable")),
    )
    guidance = _guidance_for_observation(llm, decisions)
    session = guidance.store.get("water-clef-failure")
    guidance.store.start(session)
    guidance.store.advance(session, skip=True)
    guidance.store.observe(session, "accepted")
    expected = "no configured decision service" if missing_service else "Clef unavailable"
    with pytest.raises(RuntimeError, match=expected):
        await _observe_caption(guidance, session.participant_id, "Liquid inside a pot.")
    llm.chat.assert_not_awaited()
    assert session.evidence_hits == 1
    assert session.state["water_filled"] is False


@pytest.mark.asyncio
@pytest.mark.parametrize("step_id", ["fill_water", "check_kettle"])
async def test_clef_uses_the_copied_water_recipe_observation_requirement(tmp_path: Path, step_id: str) -> None:
    recipe = yaml.safe_load((_SAMPLE / "yaml/workflow.yaml").read_text())
    water = next(step for step in recipe["steps"] if step["id"] == "fill_water")
    water["id"] = step_id
    next(step for step in recipe["steps"] if step["id"] == "identify")["next"] = step_id
    requirement = "Require a visible measurement of at least 500 mL in the physical target vessel."
    water["agent"]["prompt"] = requirement
    copied_workflow = tmp_path / "copied.yaml"
    copied_workflow.write_text(yaml.safe_dump(recipe))
    workflow = load_workflow(copied_workflow)

    async def decide(state, questions, *, timeout):
        assert questions["completion"].instructions == requirement
        return _decision_response({
            "The kettle shows 100 mL.": "negative",
            "The kettle shows 500 mL.": "positive",
        }[state["observation"]])

    llm = SimpleNamespace(chat=AsyncMock())
    guidance = _guidance_for_observation(llm, SimpleNamespace(decide=decide), workflow=workflow)
    session = guidance.store.get("water-with-minimum")
    guidance.store.start(session)
    guidance.store.advance(session, skip=True)
    assert session.step_id == step_id
    for _ in range(2):
        await _observe_caption(guidance, session.participant_id, "The kettle shows 100 mL.")
    assert session.evidence_hits == 0
    assert session.state["water_filled"] is False

    for _ in range(2):
        await _observe_caption(guidance, session.participant_id, "The kettle shows 500 mL.")
    assert session.evidence_hits == 2
    assert session.state["water_filled"] is True
    llm.chat.assert_not_awaited()


@pytest.mark.parametrize("mode", [None, "unsupported", []])
def test_workflow_requires_an_explicit_observation_mode(tmp_path: Path, mode) -> None:
    recipe = yaml.safe_load((_SAMPLE / "yaml/workflow.yaml").read_text())
    water = next(step for step in recipe["steps"] if step["id"] == "fill_water")
    if mode is None:
        del water["agent"]["mode"]
    else:
        water["agent"]["mode"] = mode
    path = tmp_path / "workflow.yaml"
    path.write_text(yaml.safe_dump(recipe))
    with pytest.raises(ValueError, match=r"steps.fill_water.agent.mode must be one of"):
        load_workflow(path)


@pytest.mark.asyncio
@pytest.mark.parametrize("prerequisite", [None, False, True])
async def test_clef_completion_respects_read_only_prerequisite(tmp_path: Path, prerequisite) -> None:
    recipe = yaml.safe_load((_SAMPLE / "yaml/workflow.yaml").read_text())
    water = next(step for step in recipe["steps"] if step["id"] == "fill_water")
    recipe["state"]["vessel_selected"] = {"type": "boolean"}
    if prerequisite is not None:
        recipe["state"]["vessel_selected"]["initial"] = prerequisite
    water["reads"].append("vessel_selected")
    water["complete_when"]["vessel_selected"] = True
    path = tmp_path / "workflow.yaml"
    path.write_text(yaml.safe_dump(recipe))
    workflow = load_workflow(path)
    decisions = SimpleNamespace(decide=AsyncMock(return_value=_decision_response("positive")))
    guidance = _guidance_for_observation(SimpleNamespace(), decisions, workflow=workflow)
    session = guidance.store.get("water-prerequisite")
    guidance.store.start(session)
    guidance.store.advance(session, skip=True)

    await _observe_caption(guidance, session.participant_id, "Water is visible.")
    assert session.evidence_hits == (1 if prerequisite else 0)
    assert session.state["water_filled"] is False
    await _observe_caption(guidance, session.participant_id, "Water is visible.")
    assert session.evidence_hits == (2 if prerequisite else 0)
    assert session.state["water_filled"] is bool(prerequisite)
    assert session.state.get("vessel_selected") is prerequisite


@pytest.mark.asyncio
async def test_late_clef_decision_cannot_mutate_restarted_water_step() -> None:
    started = asyncio.Event()
    release = asyncio.Event()

    async def decide(*_args, **_kwargs):
        started.set()
        await release.wait()
        return _decision_response("positive")

    guidance = _guidance_for_observation(SimpleNamespace(), SimpleNamespace(decide=decide))
    session = guidance.store.get("water-clef-stale")
    guidance.store.start(session)
    guidance.store.advance(session, skip=True)
    guidance.store.observe(session, "accepted")

    async with asyncio.TaskGroup() as group:
        group.create_task(_observe_caption(guidance, session.participant_id, "Liquid inside a pot."))
        await started.wait()
        guidance.store.restart(session)
        guidance.store.advance(session, skip=True)
        release.set()

    assert session.step_id == "fill_water"
    assert session.evidence_hits == 0
    assert session.state["water_filled"] is False

@pytest.mark.asyncio
@pytest.mark.parametrize(("case_name", "arguments", "expected_hits", "filled", "error"), [
    ("water-direct-vessel-with-liquid", '{"updates":{"water_filled":true}}', 1, False, None),
    ("water-second-direct-observation-confirms", '{"updates":{"water_filled":true}}', 2, True, None),
    ("water-depicted-vessel-is-unknown", '{"evidence":"unknown"}', 0, False, None),
    ("water-depicted-vessel-is-unknown", '{"updates":{"water_filled":true},"evidence":"unknown"}', 1, False, "hits"),
    ("water-physical-vessel-with-obscured-contents", '{"evidence":"unknown"}', 1, False, None),
    ("water-visible-dry-interior", "{}", 0, False, None),
    ("water-direct-vessel-with-liquid", '{"updates":{"water_filled":1}}', 0, False, "must be boolean"),
])
async def test_water_observation_eval_scores_guarded_commit(
    case_name: str, arguments: str, expected_hits: int, filled: bool, error: str | None,
) -> None:
    spec = importlib.util.spec_from_file_location("tea_observation_eval", _SAMPLE / "eval/eval.py")
    assert spec is not None and spec.loader is not None
    evaluator = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(evaluator)
    cases = yaml.safe_load((_SAMPLE / "eval/cases.yaml").read_text())
    case = dict(next(row for row in cases if row["name"] == case_name), expected_tool="workflow__commit")
    if case["expected_decision"] == "positive":
        case["expected_updates"] = {"water_filled": True}
    else:
        case["expected_evidence"] = "rejected" if case["expected_decision"] == "negative" else "unknown"
    guidance = _guidance_for_observation(SimpleNamespace())
    session = evaluator._observation_session(guidance, case, "eval-water")
    step = guidance.workflow.step("fill_water")
    tools = ToolSet((guidance._observation_commit_tool(session, step, session.revision),))

    errors = await evaluator._score_tool_calls(
        case, [ToolCall(id="commit", name="workflow__commit", arguments=arguments)], tools, session,
    )

    if error is None:
        assert errors == []
    else:
        assert any(error in message for message in errors)
    assert session.evidence_hits == expected_hits
    assert session.state["water_filled"] is filled


@pytest.mark.parametrize("step_id", ["fill_water", "start_steeping"])
@pytest.mark.asyncio
async def test_clef_eval_scores_actual_native_state_and_choice(step_id: str) -> None:
    spec = importlib.util.spec_from_file_location("tea_observation_eval", _SAMPLE / "eval/eval.py")
    assert spec is not None and spec.loader is not None
    evaluator = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(evaluator)
    cases = yaml.safe_load((_SAMPLE / "eval/cases.yaml").read_text())
    observation_cases = [case for case in cases if case.get("kind") == "observation" and case["step"] == step_id]
    assert observation_cases
    decisions = SimpleNamespace(decide=AsyncMock(side_effect=[
        *[_decision_response(case["expected_decision"]) for case in observation_cases],
        _decision_response("positive"),
    ]))
    guidance = _guidance_for_observation(SimpleNamespace(), decisions)
    for case in observation_cases:
        choice, errors = await evaluator._score_decision_observation(guidance, case, case["name"])
        assert choice == case["expected_decision"]
        assert errors == []

    unknown = next(case for case in observation_cases if case["expected_decision"] == "unknown")
    _, errors = await evaluator._score_decision_observation(guidance, unknown, "wrong-clef-choice")
    assert any("decision was" in error for error in errors)
    assert any("evidence hits were" in error for error in errors)


@pytest.mark.asyncio
async def test_observation_eval_validates_extra_proposals_without_executing_them() -> None:
    spec = importlib.util.spec_from_file_location("tea_observation_eval", _SAMPLE / "eval/eval.py")
    assert spec is not None and spec.loader is not None
    evaluator = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(evaluator)
    case = {
        "name": "multiple calls",
        "step": "identify",
        "observation": "A label.",
        "expected_tool": "workflow__commit",
    }
    guidance = _guidance_for_observation(SimpleNamespace())
    _, tools = evaluator._observation_turn(guidance, case, "eval-multiple")
    session = guidance.store.get("eval-multiple")
    proposals = [
        ToolCall(id="commit", name="workflow__commit", arguments='{"updates":{"tea_name":"Green Tea"}}'),
        ToolCall(id="lookup", name="rag_lookup", arguments='{"query":""}'),
    ]

    errors = await evaluator._score_tool_calls(case, proposals, tools, session)

    assert any("invalid 'rag_lookup' arguments" in message for message in errors)
    assert "tea_name" not in session.state
    assert session.evidence_hits == 0


@pytest.mark.asyncio
async def test_malformed_commit_preserves_positive_judgment() -> None:
    llm = SimpleNamespace(chat=AsyncMock(side_effect=[
        _commit_response({"not_writable": True}),
        _commit_response({
            "tea_name": "Example Green Tea",
            "target_temperature_c": 80,
            "steep_duration_s": 120,
            "guidance_source": "package",
            "tea_ready": True,
        }),
    ]))
    guidance = _guidance_for_observation(llm)
    session = guidance.store.get("participant-malformed-commit")
    guidance.store.start(session)
    guidance.store.observe(session, "accepted")

    await _observe_caption(guidance, session.participant_id, "Malformed judgment.")
    assert session.evidence_hits == 1
    assert not guidance.store.step_complete(session)

    await _observe_caption(guidance, session.participant_id, "Example Green Tea. Brew at 80°C for 2 minutes.")
    assert guidance.store.step_complete(session)


@pytest.mark.parametrize("copy_recipe", [False, True])
@pytest.mark.asyncio
async def test_steeping_confirmation_uses_current_view_evidence(monkeypatch, tmp_path, copy_recipe) -> None:
    from tea_making_worker import workflow as workflow_module
    from tea_making_worker import workflow_tools

    immersed = "The photo shows a tea bag partly submerged in visibly amber water in the glass cup."
    unclear = "A bag and water are visible, but the rim hides whether they touch."
    separate = "A real bag is held above the water surface with a visible gap."
    cases = (
        (immersed, "positive", 1),
        (unclear, "unknown", 1),
        (separate, "negative", 0),
        (immersed, "positive", 1),
        (immersed, "positive", 2),
    )
    judgments = {caption: evidence for caption, evidence, _hits in cases}
    clock_reads = []
    start_us = 9_000_000

    def clock() -> int:
        clock_reads.append(start_us)
        return start_us

    workflow_path = _SAMPLE / "yaml/workflow.yaml"
    step_id = "start_steeping"
    if copy_recipe:
        recipe = yaml.safe_load(workflow_path.read_text())
        immersion = next(step for step in recipe["steps"] if step["id"] == step_id)
        heat = next(step for step in recipe["steps"] if step["next"] == step_id)
        step_id = "confirm_immersion"
        immersion["id"] = heat["next"] = step_id
        immersion["agent"]["prompt"] = "Judge the visible contact described in this observation."
        recipe["state"]["contact_verified"] = {"type": "boolean"}
        immersion["writes"].append("contact_verified")
        immersion["complete_when"]["contact_verified"] = True
        recipe["state"]["immersion_enabled"] = {"type": "boolean", "initial": False}
        immersion["reads"].append("immersion_enabled")
        immersion["complete_when"]["immersion_enabled"] = True
        workflow_path = tmp_path / "custom-recipe.yaml"
        workflow_path.write_text(yaml.safe_dump(recipe))
    workflow = load_workflow(workflow_path)
    instructions = workflow.step(step_id).agent.prompt

    async def decide(state, questions, **_kwargs):
        assert tuple(state) == ("observation",)
        assert questions["completion"].instructions == instructions
        return _immersion_decision(judgments[state["observation"]], questions)

    monkeypatch.setattr(workflow_module, "_timestamp_us", clock)
    image_query = AsyncMock(
        side_effect=[ImageQueryResult(text=caption) for caption, _evidence, _hits in cases]
    )
    llm_chat = AsyncMock(side_effect=AssertionError("immersion should not use the language tool loop"))
    guidance = GuidanceAgent(
        workflow=workflow,
        llm=SimpleNamespace(chat=llm_chat),
        current_frame=SimpleNamespace(
            execute=AsyncMock(return_value=SimpleNamespace(image=ImageReference(uri="frame.jpg")))
        ),
        image_query=SimpleNamespace(execute=image_query),
        rag=SimpleNamespace(),
        decisions=SimpleNamespace(decide=AsyncMock(side_effect=decide)),
    )
    _activate_test_step(guidance, step_id)
    session = guidance.store.get("active")

    if copy_recipe:
        await _observe_caption(guidance, session.participant_id, immersed)
        assert session.state["immersion_enabled"] is False
        assert session.evidence_hits == 0
        assert clock_reads == []
        session.state["immersion_enabled"] = True

    for _caption, _evidence, hits in cases:
        session.next_tick = 0.0
        await guidance._tick(session)
        assert session.evidence_hits == hits
        assert session.state["steeping_started"] is (hits == 2)
        assert clock_reads == ([start_us] if hits == 2 else [])
        assert session.step_id == step_id
        if hits < 2:
            assert "steeping_started_at_us" not in session.state
            guidance.store.advance(session, skip=False)
            assert session.step_id == step_id

    question = workflow.step(step_id).trigger.arguments["question"]
    assert image_query.await_count == len(cases)
    assert all(call.args[0].query == question for call in image_query.await_args_list)
    assert session.state["steeping_started_at_us"] == start_us
    if copy_recipe:
        assert session.state["contact_verified"] is True
    await guidance._tick(session)
    assert clock_reads == [start_us]
    llm_chat.assert_not_awaited()

    monkeypatch.setattr(workflow_tools, "time", SimpleNamespace(time_ns=lambda: (start_us + 5_000_000) * 1000))
    guidance.store.advance(session, skip=False)
    assert session.step_id == "steep_timer"
    assert session.state["steeping_started_at_us"] == start_us
    timer_step = workflow.step(session.step_id)
    timer = await guidance._trigger(session.participant_id, timer_step, session.state)
    assert timer.value["remaining_s"] == session.state["steep_duration_s"] - 5


def test_immersion_cannot_configure_a_fixed_native_timestamp(tmp_path: Path) -> None:
    recipe = yaml.safe_load((_SAMPLE / "yaml/workflow.yaml").read_text())
    step = next(step for step in recipe["steps"] if step["id"] == "start_steeping")
    step["complete_when"]["steeping_started_at_us"] = 1
    workflow_path = tmp_path / "invalid.yaml"
    workflow_path.write_text(yaml.safe_dump(recipe))
    with pytest.raises(ValueError, match="start_steeping.*steeping_started_at_us"):
        load_workflow(workflow_path)


def _immersion_decision(choice, questions) -> DecisionResponse:
    key, question = next(iter(questions.items()))
    return DecisionResponse(
        answers={key: DecisionAnswer(choice, 1.0, {label: float(label == choice) for label in question.criteria})},
        model="fixture",
        usage={},
        raw={},
    )


@pytest.mark.asyncio
async def test_skipping_immersion_discards_in_flight_positive_without_clock(monkeypatch) -> None:
    from tea_making_worker import workflow as workflow_module

    judging = asyncio.Event()
    release = asyncio.Event()

    async def decide(_state, questions, **_kwargs):
        judging.set()
        await release.wait()
        return _immersion_decision("positive", questions)

    def unexpected_clock() -> int:
        pytest.fail("Skipped immersion cannot read the clock")

    monkeypatch.setattr(workflow_module, "_timestamp_us", unexpected_clock)
    workflow = load_workflow(_SAMPLE / "yaml/workflow.yaml")
    guidance = GuidanceAgent(
        workflow=workflow,
        llm=SimpleNamespace(chat=AsyncMock(side_effect=AssertionError("unexpected language call"))),
        current_frame=SimpleNamespace(
            execute=AsyncMock(return_value=SimpleNamespace(image=ImageReference(uri="frame.jpg")))
        ),
        image_query=SimpleNamespace(execute=AsyncMock(return_value=ImageQueryResult(text="Positive fixture"))),
        rag=SimpleNamespace(),
        decisions=SimpleNamespace(decide=decide),
    )
    _activate_test_step(guidance, "start_steeping")
    session = guidance.store.get("active")
    guidance.store.observe(session, "accepted")

    task = asyncio.create_task(guidance._tick(session))
    try:
        await asyncio.wait_for(judging.wait(), timeout=1)
        guidance.store.advance(session, skip=True)
    finally:
        release.set()
        await task

    assert not session.active
    assert session.step_id is None
    assert "steeping_started_at_us" not in session.state


@pytest.mark.asyncio
async def test_immersion_commit_cannot_supply_its_own_timestamp(monkeypatch) -> None:
    from tea_making_worker import workflow as workflow_module
    from tea_making_worker.workflow_tools import CommitRequest

    monkeypatch.setattr(workflow_module, "_timestamp_us", lambda: 9_000_000)
    workflow = load_workflow(_SAMPLE / "yaml/workflow.yaml")
    guidance = GuidanceAgent(
        workflow=workflow,
        llm=SimpleNamespace(),
        current_frame=SimpleNamespace(),
        image_query=SimpleNamespace(),
        rag=SimpleNamespace(),
    )
    _activate_test_step(guidance, "start_steeping")
    session = guidance.store.get("active")
    step = guidance.workflow.step("start_steeping")
    guidance.store.observe(session, "accepted")
    commit = guidance._observation_commit_tool(session, step, session.revision)

    invalid = await commit.execute(CommitRequest(updates={"steeping_started": True, "steeping_started_at_us": 1}))
    assert not invalid.accepted
    assert session.evidence_hits == 1
    assert "steeping_started_at_us" not in session.state

    valid = await commit.execute(CommitRequest(updates={"steeping_started": True}))
    assert valid.complete
    assert session.evidence_hits == 2
    assert session.state["steeping_started_at_us"] == 9_000_000


@pytest.mark.asyncio
async def test_immersion_without_decision_service_retains_evidence() -> None:
    chat = AsyncMock(side_effect=AssertionError("immersion requires Clef"))
    guidance = _guidance_for_observation(SimpleNamespace(chat=chat))
    _activate_test_step(guidance, "start_steeping")
    session = guidance.store.get("active")
    guidance.store.observe(session, "accepted")

    with pytest.raises(RuntimeError, match="no configured decision service"):
        await _observe_caption(guidance, session.participant_id, "Positive fixture")

    chat.assert_not_awaited()
    assert session.evidence_hits == 1
    assert "steeping_started_at_us" not in session.state


def test_guidance_exposes_one_foreground_stack_at_a_time() -> None:
    workflow = load_workflow(_SAMPLE / "yaml/workflow.yaml")
    guidance = GuidanceAgent(
        workflow=workflow,
        llm=SimpleNamespace(),  # type: ignore[arg-type]
        current_frame=SimpleNamespace(),  # type: ignore[arg-type]
        image_query=SimpleNamespace(),  # type: ignore[arg-type]
        rag=SimpleNamespace(),  # type: ignore[arg-type]
    )

    root = {name for name, _tool in guidance.root_tools("participant-3").items()}
    assert root == {"workflow__start", "workflow__status"}
    session = guidance.store.get("participant-3")
    guidance.store.start(session)
    active = guidance.active_tools("participant-3")
    assert active is not None
    active_names = {name for name, _tool in active.items()}
    assert "workflow__start" not in active_names
    assert {
        "workflow__advance",
        "workflow__reset",
        "workflow__restart",
        "workflow__status",
        "current_view",
        "rag_lookup",
    } <= active_names
    assert guidance.active_context("participant-3") is not None

    guidance.store.advance(session, skip=True)
    fill_tools = guidance.active_tools("participant-3")
    assert fill_tools is not None
    fill_names = {name for name, _tool in fill_tools.items()}
    assert "current_view" in fill_names
    assert "rag_lookup" not in fill_names


def test_active_context_remains_sparse_for_legacy_callers() -> None:
    workflow = load_workflow(_SAMPLE / "yaml/workflow.yaml")
    guidance = GuidanceAgent(
        workflow=workflow,
        llm=SimpleNamespace(),  # type: ignore[arg-type]
        current_frame=SimpleNamespace(),  # type: ignore[arg-type]
        image_query=SimpleNamespace(),  # type: ignore[arg-type]
        rag=SimpleNamespace(),  # type: ignore[arg-type]
    )
    session = guidance.store.get("participant-guide-context")
    guidance.store.start(session)
    guidance.store.advance(session, skip=True)

    context = json.loads(guidance.active_context("participant-guide-context") or "{}")

    assert context["step"] == {"id": "fill_water", "title": "Fill the heating vessel"}
    assert context["workflow"] == "This workflow guides tea making."
    assert context["state"] == {
        "tea_name": "generic tea",
        "target_temperature_c": 93,
        "steep_duration_s": 180,
        "water_filled": False,
    }
    assert "public_guide" not in context


def test_active_route_leaves_workflow_control_semantics_to_model() -> None:
    foreground = _foreground_for_route_test("shared", step_id="identify")
    expected_controls = {
        "workflow__advance",
        "workflow__reset",
        "workflow__restart",
        "workflow__status",
    }
    for query in ("Reset the workflow.", "Do not reset the workflow."):
        turn = foreground._prepare_turn(
            "active",
            query=query,
            ctx=None,
            timestamp_us=None,
        )
        assert expected_controls <= {name for name, _tool in turn.tools.items()}
    assert "directly requests" in foreground_module._TEA_PROMPT
    assert "negated" in foreground_module._TEA_PROMPT


def test_foreground_current_view_uses_first_person_system_prompt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: list[str] = []
    image_query = foreground_module.StreamingImageQueryTool

    def capture_image_query(**kwargs):
        captured.append(kwargs["system_prompt"])
        return image_query(**kwargs)

    monkeypatch.setattr(
        foreground_module,
        "StreamingImageQueryTool",
        capture_image_query,
    )

    _foreground_for_route_test("shared", step_id="identify")

    assert captured == [foreground_module._CURRENT_VIEW_PROMPT]


def test_procedural_filter_preserves_mixed_and_live_requests() -> None:
    workflow = load_workflow(_SAMPLE / "yaml/workflow.yaml")
    guidance = GuidanceAgent(
        workflow=workflow,
        llm=SimpleNamespace(),  # type: ignore[arg-type]
        current_frame=SimpleNamespace(),  # type: ignore[arg-type]
        image_query=SimpleNamespace(),  # type: ignore[arg-type]
        rag=SimpleNamespace(),  # type: ignore[arg-type]
    )
    session = guidance.store.get("participant-mixed-query")
    guidance.store.start(session)
    guidance.store.advance(session, skip=True)
    tools = guidance.active_tools(session.participant_id)
    assert tools is not None

    mixed = foreground_module._guide_tools_for_query(
        tools,
        "What is the next step, and is the water hot enough?",
    )
    assert mixed.get("current_view") is not None

    live_details = foreground_module._guide_tools_for_query(
        tools,
        "Read the details on the kettle gauge.",
    )
    assert live_details.get("current_view") is not None

    procedural = foreground_module._guide_tools_for_query(
        tools,
        "What is the next step?",
    )
    assert {name for name, _tool in procedural.items()} == {
        "workflow__advance",
        "workflow__reset",
        "workflow__restart",
        "workflow__status",
    }


@pytest.mark.asyncio
async def test_completed_step_does_not_invoke_trigger_or_model() -> None:
    workflow = load_workflow(_SAMPLE / "yaml/workflow.yaml")
    calls = 0

    class Llm:
        async def chat(self, *_args, **_kwargs):
            nonlocal calls
            calls += 1
            raise AssertionError("completed steps must not call the model")

    guidance = GuidanceAgent(
        workflow=workflow,
        llm=Llm(),  # type: ignore[arg-type]
        current_frame=SimpleNamespace(),  # type: ignore[arg-type]
        image_query=SimpleNamespace(),  # type: ignore[arg-type]
        rag=SimpleNamespace(),  # type: ignore[arg-type]
    )
    session = guidance.store.get("participant-complete")
    guidance.store.start(session)
    guidance.store.observe(session, "accepted")
    result = guidance.store.commit(
        session,
        {
            "tea_name": "Twinings Earl Grey",
            "target_temperature_c": 100,
            "steep_duration_s": 180,
            "guidance_source": "package",
            "tea_ready": True,
        },
        "",
    )
    assert result.complete is True

    await guidance._tick(session)

    assert calls == 0


@pytest.mark.asyncio
async def test_slow_observation_does_not_block_reset() -> None:
    workflow = load_workflow(_SAMPLE / "yaml/workflow.yaml")
    started = asyncio.Event()
    release = asyncio.Event()

    class Llm:
        async def chat(self, *_args, **_kwargs):
            started.set()
            await release.wait()
            return ChatResponse(
                "",
                None,
                [
                    ToolCall(
                        id="commit-1",
                        name="workflow__commit",
                        arguments=json.dumps(
                            {
                                "updates": {
                                    "tea_name": "Twinings Earl Grey",
                                    "target_temperature_c": 100,
                                    "steep_duration_s": 180,
                                    "guidance_source": "package",
                                    "tea_ready": True,
                                },
                                "message": "",
                            }
                        ),
                    )
                ],
                "tool_calls",
                {},
            )

    guidance = GuidanceAgent(
        workflow=workflow,
        llm=Llm(),  # type: ignore[arg-type]
        current_frame=SimpleNamespace(),  # type: ignore[arg-type]
        image_query=SimpleNamespace(),  # type: ignore[arg-type]
        rag=SimpleNamespace(),  # type: ignore[arg-type]
    )
    session = guidance.store.get("participant-slow")
    guidance.store.start(session)

    async def visible_tea(*_args):
        return SimpleNamespace(available=True, value="Twinings Earl Grey label")

    guidance._trigger = visible_tea  # type: ignore[method-assign]
    tick = asyncio.create_task(guidance._tick(session))
    await asyncio.wait_for(started.wait(), timeout=1.0)
    async with asyncio.timeout(0.1):
        async with session.lock:
            guidance.store.reset(session)
    release.set()
    await asyncio.wait_for(tick, timeout=1.0)

    assert session.active is False
    assert session.step_id is None


@pytest.mark.asyncio
async def test_active_workflow_keeps_background_stop_and_status_tools() -> None:
    workflow = load_workflow(_SAMPLE / "yaml/workflow.yaml")
    observed_tools: set[str] = set()

    class Llm:
        async def chat(self, _messages, *, tools, **_kwargs):
            observed_tools.update(tool.name for tool in tools)
            return ChatResponse("I can manage those tasks.", None, None, "stop", {})

    llm = Llm()
    images = SimpleNamespace(
        images=ImageRegistry(),
        get_current_frame=SimpleNamespace(),
    )
    guidance = GuidanceAgent(
        workflow=workflow,
        llm=llm,  # type: ignore[arg-type]
        current_frame=images.get_current_frame,  # type: ignore[arg-type]
        image_query=SimpleNamespace(),  # type: ignore[arg-type]
        rag=SimpleNamespace(),  # type: ignore[arg-type]
    )
    guidance.store.start(guidance.store.get("participant-controls"))
    change_watch = ChangeWatchAgent(
        images=images,  # type: ignore[arg-type]
        vlm=SimpleNamespace(),  # type: ignore[arg-type]
        llm=llm,  # type: ignore[arg-type]
        caption_prompt="Caption.",
        event_prompt="Compare.",
        default_instruction="important changes",
        interval_s=2.0,
    )
    transcript = TranscriptAgent(
        llm=llm,  # type: ignore[arg-type]
        summary_prompt="Summarize.",
        summary_interval_s=120.0,
    )
    video_log = VideoLogAgent(
        images=images,  # type: ignore[arg-type]
        vlm=SimpleNamespace(),  # type: ignore[arg-type]
        llm=llm,  # type: ignore[arg-type]
        caption_prompt="Caption.",
        delta_prompt="Compare.",
        interval_s=2.0,
    )
    foreground = ForegroundAgent(
        llm=llm,  # type: ignore[arg-type]
        images=images,  # type: ignore[arg-type]
        vlm=SimpleNamespace(),  # type: ignore[arg-type]
        rag=SimpleNamespace(),  # type: ignore[arg-type]
        guidance=guidance,
        background_context=BackgroundContextAgent(),
        change_watch=change_watch,
        transcript=transcript,
        video_log=video_log,
        prompt="Route.",
    )

    await foreground._answer(
        "Is conversation recording running?",
        "participant-controls",
    )

    active_tools = guidance.active_tools("participant-controls")
    assert active_tools is not None
    current_view = active_tools.get("current_view")

    assert observed_tools == {
        "application_context__query",
        "transcript__start",
        "transcript__stop",
        "transcript__status",
    }
    assert current_view is not None and current_view.return_direct is False


@pytest.mark.asyncio
async def test_active_current_view_preserves_structured_question() -> None:
    workflow = load_workflow(_SAMPLE / "yaml/workflow.yaml")
    observed: list[str] = []

    class CurrentFrame:
        async def execute(self, _request):
            return SimpleNamespace(image=ImageReference(uri="frame.jpg"))

    class ImageQuery:
        async def execute(self, request):
            observed.append(request.query)
            return ImageQueryResult(text="The display reads 85 Celsius.")

    guidance = GuidanceAgent(
        workflow=workflow,
        llm=SimpleNamespace(),  # type: ignore[arg-type]
        current_frame=CurrentFrame(),  # type: ignore[arg-type]
        image_query=ImageQuery(),  # type: ignore[arg-type]
        rag=SimpleNamespace(),  # type: ignore[arg-type]
    )
    guidance.store.start(guidance.store.get("participant-question"))
    active_tools = guidance.active_tools("participant-question")
    assert active_tools is not None
    current_view = active_tools.get("current_view")
    assert current_view is not None

    result = await current_view.handler(
        CurrentViewRequest(question="Read only the kettle temperature and unit.")
    )

    assert result.text == "The display reads 85 Celsius."
    assert observed == ["Read only the kettle temperature and unit."]
    assert current_view.return_direct is False


@pytest.mark.asyncio
async def test_mixed_tool_turn_with_streamed_current_view_is_already_spoken(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    records = (
        ToolCallRecord(
            call=ToolCall(
                id="rag-1",
                name="rag_lookup",
                arguments='{"query":"Earl Grey"}',
            ),
            message=ChatMessage(
                role="tool",
                content="Reference result",
                tool_call_id="rag-1",
            ),
            return_direct=False,
        ),
        ToolCallRecord(
            call=ToolCall(
                id="view-1",
                name="current_view",
                arguments='{"question":"What do you see?"}',
            ),
            message=ChatMessage(
                role="tool",
                content="A kettle is visible.",
                tool_call_id="view-1",
            ),
            return_direct=True,
        ),
    )

    async def run_loop(*_args, **_kwargs):
        return ToolLoopResult(
            content="A kettle is visible.",
            messages=(),
            tool_calls=records,
            iterations=2,
            return_direct=True,
        )

    monkeypatch.setattr(foreground_module, "run_tool_loop", run_loop)
    foreground = object.__new__(ForegroundAgent)
    foreground._prepare_turn = lambda *_args, **_kwargs: SimpleNamespace(
        agent=SimpleNamespace(system_prompt="Route.", name="foreground_root"),
        user_message='{"request":"Use the reference, then tell me what you see."}',
        tools=ToolSet(()),
        route="root",
    )
    foreground._llm = SimpleNamespace()

    response, calls, spoken = await foreground._answer(
        "Use the reference, then tell me what you see.",
        "participant-mixed-view",
    )

    assert response == "A kettle is visible."
    assert calls == ["rag_lookup", "current_view"]
    assert spoken is True


@pytest.mark.parametrize("error_type", [FrameUnavailable, ValueError, TypeError, RuntimeError])
async def test_current_view_tool_recovers_only_camera_unavailability(error_type) -> None:
    error = error_type("camera failed")

    async def fail(_request: CurrentFrameRequest) -> ImageFrame:
        raise error

    frames = Tool("camera_failure", "Select a frame.", CurrentFrameRequest, ImageFrame, fail)
    query = SimpleNamespace(execute=AsyncMock())
    tool = participant_current_view_tool("alice", frames, query)  # type: ignore[arg-type]
    if error_type is FrameUnavailable:
        result = await tool.execute(CurrentViewRequest(question="Visible?"))
        assert not result.available and "camera failed" in result.text
    else:
        with pytest.raises(error_type) as raised:
            await tool.execute(CurrentViewRequest(question="Visible?"))
        assert raised.value is error
    query.execute.assert_not_awaited()


@pytest.mark.parametrize("error_type", [FrameUnavailable, ValueError, TypeError, RuntimeError])
async def test_foreground_current_view_recovers_only_camera_unavailability(error_type) -> None:
    error = error_type("camera failed")
    published = []

    async def fail(_request: CurrentFrameRequest) -> ImageFrame:
        raise error

    async def publish(_topic, message, *, participant_id):
        published.append(message)

    frames = Tool("camera_failure", "Select a frame.", CurrentFrameRequest, ImageFrame, fail)
    foreground = object.__new__(ForegroundAgent)
    foreground._images = SimpleNamespace(get_current_frame=frames)
    foreground._vlm_timeout_s = 15
    ctx = SimpleNamespace(metadata=SimpleNamespace(message_id="turn"), publish=publish)
    call = foreground._stream_current_view("Visible?", "alice", ctx, timestamp_us=1)
    if error_type is FrameUnavailable:
        result = await call
        assert not result.available and result.text == str(error)
        assert [output.text for output in published] == [str(error), ""]
        assert [output.final for output in published] == [False, True]
    else:
        with pytest.raises(error_type) as raised:
            await call
        assert raised.value is error
        assert not published


@pytest.mark.asyncio
async def test_streaming_current_view_uses_question_and_times_out() -> None:
    observed: list[str] = []
    published: list[ResponseOutput] = []

    class CurrentFrame:
        async def execute(self, _request):
            return SimpleNamespace(image=ImageReference(uri="frame.jpg"))

    class Vision:
        def stream(self, request):
            observed.append(request.query)

            async def chunks():
                await asyncio.sleep(1)
                yield ImageQueryChunk(text="late")

            return chunks()

    class Context:
        metadata = SimpleNamespace(message_id="view-timeout")

        async def publish(self, topic, message, *, participant_id=None):
            assert topic is VOICE_OUTPUT_TOPIC
            published.append(message)

    foreground = object.__new__(ForegroundAgent)
    foreground._images = SimpleNamespace(get_current_frame=CurrentFrame())
    foreground._vision = Vision()
    foreground._vlm_timeout_s = 0.01
    tool = foreground._current_view_tool(
        "participant-timeout",
        ctx=Context(),  # type: ignore[arg-type]
        timestamp_us=42,
    )

    result = await tool.handler(
        CurrentViewRequest(question="What number is on the display?")
    )

    assert result.available is False
    assert "vision timeout" in result.text
    assert observed == ["What number is on the display?"]
    assert published[0].text == result.text
    assert published[0].kind == "reply"
    assert published[0].request_id == "view-timeout"
    assert published[-1].text == ""
    assert published[-1].final is True


@pytest.mark.parametrize(
    ("chunks", "expected_text", "available"),
    [
        (["\n", "A kettle is visible."], "A kettle is visible.", True),
        (
            ["\n", "  "],
            "Unable to inspect the current frame because the vision model returned no "
            "description.",
            False,
        ),
    ],
)
@pytest.mark.asyncio
async def test_streaming_current_view_handles_leading_whitespace(
    chunks: list[str], expected_text: str, available: bool
) -> None:
    published: list[ResponseOutput] = []

    class CurrentFrame:
        async def execute(self, _request):
            return SimpleNamespace(image=ImageReference(uri="frame.jpg"))

    class Vision:
        def stream(self, _request):
            async def responses():
                for text in chunks:
                    yield ImageQueryChunk(text=text)

            return responses()

    class Context:
        metadata = SimpleNamespace(message_id="view-whitespace")

        async def publish(self, topic, message, *, participant_id=None):
            assert topic is VOICE_OUTPUT_TOPIC
            published.append(message)

    foreground = object.__new__(ForegroundAgent)
    foreground._images = SimpleNamespace(get_current_frame=CurrentFrame())
    foreground._vision = Vision()
    foreground._vlm_timeout_s = 1.0

    result = await foreground._stream_current_view(
        "What do you see?",
        "participant-whitespace",
        Context(),  # type: ignore[arg-type]
        timestamp_us=42,
    )

    assert result == ImageQueryResult(text=expected_text, available=available)
    assert [output.text for output in published] == [expected_text, ""]
    assert {output.request_id for output in published} == {"view-whitespace"}
    assert published[-1].final is True


@pytest.mark.asyncio
async def test_foreground_record_failure_does_not_suppress_speech() -> None:
    published: list[tuple[object, object]] = []

    class Context:
        metadata = SimpleNamespace(
            participant_id="participant-disk-full",
            message_id="query-1",
        )

        async def publish(self, topic, message, *, participant_id=None):
            if topic is FOREGROUND_RECORD_TOPIC:
                raise OSError("disk full")
            published.append((topic, message))

    foreground = object.__new__(ForegroundAgent)

    async def answer(*_args, **_kwargs):
        return "Your water is ready.", ["clock__timer"], False

    foreground._answer = answer
    await foreground._run_turn(
        UserQuery(text="Is it ready?", timestamp_us=50),
        Context(),  # type: ignore[arg-type]
    )

    assert [topic for topic, _message in published] == [VOICE_OUTPUT_TOPIC] * 2
    message = published[0][1]
    assert isinstance(message, ResponseOutput)
    assert message.kind == "reply"
    assert message.request_id == "query-1"
    assert message.text == "Your water is ready."
    assert published[1][1].final is True


@pytest.mark.asyncio
async def test_guidance_record_failure_does_not_suppress_notice() -> None:
    workflow = load_workflow(_SAMPLE / "yaml/workflow.yaml")
    guidance = GuidanceAgent(
        workflow=workflow,
        llm=SimpleNamespace(),  # type: ignore[arg-type]
        current_frame=SimpleNamespace(),  # type: ignore[arg-type]
        image_query=SimpleNamespace(),  # type: ignore[arg-type]
        rag=SimpleNamespace(),  # type: ignore[arg-type]
    )
    session = guidance.store.get("participant-guidance-disk-full")
    guidance.store.start(session)
    session.notices.append("The tea package is identified.")
    delivered: list[tuple[object, object]] = []

    class Runtime:
        running = True

        async def publish(self, topic, message, **_kwargs):
            delivered.append((topic, message))
            raise OSError("disk full")

    guidance._runtime = Runtime()  # type: ignore[assignment]

    await guidance._flush(session)

    assert delivered
    assert delivered[0][0] is GUIDANCE_NOTICE_TOPIC
    assert isinstance(delivered[0][1], GuidanceNotice)
    assert any(topic is GUIDANCE_RECORD_TOPIC for topic, _message in delivered)
    assert guidance.store.drain_notices(session) == ()
    assert guidance.store.drain_events(session) == ()


@pytest.mark.asyncio
async def test_images_release_after_every_producer_finishes_cleanup() -> None:
    released: list[str] = []
    images = object.__new__(ParticipantImageAgent)
    images._cleanup = {}
    images._leaving_generation = {}
    images.get_current_frame = SimpleNamespace(release=released.append)
    ctx = SimpleNamespace(
        metadata=SimpleNamespace(
            participant_id="participant-images",
            message_id="leave-1",
        )
    )
    await images.participant_left(
        ParticipantLeft(),
        ctx,  # type: ignore[arg-type]
    )
    producers = (
        "guidance",
        "foreground",
        "change_watch",
        "transcript",
        "video_log",
    )

    for producer in producers[:-1]:
        await images.participant_cleanup_complete(
            ParticipantCleanupComplete(generation="leave-1", producer=producer),
            ctx,  # type: ignore[arg-type]
        )
    assert released == []

    await images.participant_cleanup_complete(
        ParticipantCleanupComplete(generation="leave-1", producer=producers[-1]),
        ctx,  # type: ignore[arg-type]
    )

    assert released == ["participant-images"]
    assert images._cleanup == {}


@pytest.mark.asyncio
async def test_cleanup_quorum_does_not_mix_rejoin_generations() -> None:
    participant_id = "participant-rejoin"
    producers = (
        "guidance",
        "foreground",
        "change_watch",
        "transcript",
        "video_log",
    )

    def context(message_id: str):
        return SimpleNamespace(
            metadata=SimpleNamespace(
                participant_id=participant_id,
                message_id=message_id,
            )
        )

    files = object.__new__(FileOutputAgent)
    files._sessions_lock = asyncio.Lock()
    files._sessions = {participant_id: object()}
    files._cleanup = {}
    files._leaving_generation = {}
    files._closed = set()
    files._state = AsyncMock(return_value=files._sessions[participant_id])

    async def close_participant(
        closing_participant_id: str,
        *,
        expected_generation: str | None = None,
    ) -> None:
        if (
            expected_generation is not None
            and files._leaving_generation.get(closing_participant_id)
            != expected_generation
        ):
            return
        files._sessions.pop(closing_participant_id, None)
        files._cleanup.pop(closing_participant_id, None)
        files._leaving_generation.pop(closing_participant_id, None)

    files._close_participant = close_participant
    await files.participant_joined(
        ParticipantJoined(),
        context("join-1"),  # type: ignore[arg-type]
    )
    await files.participant_left(
        ParticipantLeft(),
        context("leave-1"),  # type: ignore[arg-type]
    )
    for producer in producers[:-1]:
        await files.participant_cleanup_complete(
            ParticipantCleanupComplete(generation="leave-1", producer=producer),
            context("cleanup-old"),  # type: ignore[arg-type]
        )

    await files.participant_joined(
        ParticipantJoined(),
        context("join-2"),  # type: ignore[arg-type]
    )
    await files.participant_cleanup_complete(
        ParticipantCleanupComplete(generation="leave-1", producer=producers[-1]),
        context("cleanup-stale"),  # type: ignore[arg-type]
    )
    await files.participant_left(
        ParticipantLeft(),
        context("leave-2"),  # type: ignore[arg-type]
    )
    for producer in producers[:-1]:
        await files.participant_cleanup_complete(
            ParticipantCleanupComplete(generation="leave-2", producer=producer),
            context("cleanup-new"),  # type: ignore[arg-type]
        )

    assert participant_id in files._sessions
    await files.participant_cleanup_complete(
        ParticipantCleanupComplete(generation="leave-1", producer=producers[-1]),
        context("cleanup-stale-again"),  # type: ignore[arg-type]
    )
    assert participant_id in files._sessions

    await files.participant_cleanup_complete(
        ParticipantCleanupComplete(generation="leave-2", producer=producers[-1]),
        context("cleanup-final"),  # type: ignore[arg-type]
    )
    assert participant_id not in files._sessions

    released: list[str] = []
    images = object.__new__(ParticipantImageAgent)
    images._cleanup = {}
    images._leaving_generation = {}
    images.get_current_frame = SimpleNamespace(release=released.append)
    await images.participant_joined(
        ParticipantJoined(),
        context("join-images"),  # type: ignore[arg-type]
    )
    await images.participant_cleanup_complete(
        ParticipantCleanupComplete(generation="leave-old", producer="guidance"),
        context("cleanup-images-old"),  # type: ignore[arg-type]
    )
    await images.participant_left(
        ParticipantLeft(),
        context("leave-images-new"),  # type: ignore[arg-type]
    )
    for producer in producers:
        generation = "leave-old" if producer == "video_log" else "leave-images-new"
        await images.participant_cleanup_complete(
            ParticipantCleanupComplete(generation=generation, producer=producer),
            context("cleanup-images"),  # type: ignore[arg-type]
        )
    assert released == []

    await images.participant_cleanup_complete(
        ParticipantCleanupComplete(
            generation="leave-images-new",
            producer="video_log",
        ),
        context("cleanup-images-final"),  # type: ignore[arg-type]
    )
    assert released == [participant_id]


@pytest.mark.asyncio
async def test_rejoin_wins_race_with_ready_cleanup() -> None:
    participant_id = "participant-rejoin-race"
    producers = (
        "guidance",
        "foreground",
        "change_watch",
        "transcript",
        "video_log",
    )

    def context(message_id: str):
        return SimpleNamespace(
            metadata=SimpleNamespace(
                participant_id=participant_id,
                message_id=message_id,
            )
        )

    files = object.__new__(FileOutputAgent)
    files._sessions_lock = asyncio.Lock()
    original_state = SimpleNamespace(active=True)
    files._sessions = {participant_id: original_state}
    files._cleanup = {}
    files._leaving_generation = {}
    files._closed = set()
    files._state = AsyncMock(return_value=original_state)
    await files.participant_joined(
        ParticipantJoined(),
        context("join-1"),  # type: ignore[arg-type]
    )
    await files.participant_left(
        ParticipantLeft(),
        context("leave-1"),  # type: ignore[arg-type]
    )
    for producer in producers[:-1]:
        await files.participant_cleanup_complete(
            ParticipantCleanupComplete(generation="leave-1", producer=producer),
            context("cleanup"),  # type: ignore[arg-type]
        )

    close_started = asyncio.Event()
    continue_close = asyncio.Event()
    close_participant = files._close_participant

    async def delayed_close(
        closing_participant_id: str,
        *,
        expected_generation: str | None = None,
    ) -> None:
        close_started.set()
        await continue_close.wait()
        await close_participant(
            closing_participant_id,
            expected_generation=expected_generation,
        )

    files._close_participant = delayed_close  # type: ignore[method-assign]
    final_cleanup = asyncio.create_task(
        files.participant_cleanup_complete(
            ParticipantCleanupComplete(
                generation="leave-1",
                producer=producers[-1],
            ),
            context("cleanup-final"),  # type: ignore[arg-type]
        )
    )
    await asyncio.wait_for(close_started.wait(), timeout=1.0)
    await files.participant_joined(
        ParticipantJoined(),
        context("join-2"),  # type: ignore[arg-type]
    )
    continue_close.set()
    await asyncio.wait_for(final_cleanup, timeout=1.0)

    assert files._sessions[participant_id] is original_state
    assert participant_id not in files._closed
    assert participant_id not in files._leaving_generation
    assert original_state.active


@pytest.mark.parametrize("case", ["initial", "complete_when", "state_on_skip"])
def test_workflow_rejects_mistyped_declared_state_values(
    tmp_path: Path,
    case: str,
) -> None:
    raw = yaml.safe_load((_SAMPLE / "yaml/workflow.yaml").read_text())
    if case == "initial":
        raw["state"]["water_filled"]["initial"] = "false"
    elif case == "complete_when":
        raw["steps"][1]["complete_when"]["water_filled"] = "true"
    else:
        raw["steps"][0]["state_on_skip"]["target_temperature_c"] = "93"
    path = tmp_path / "workflow.yaml"
    path.write_text(yaml.safe_dump(raw))

    with pytest.raises(ValueError, match="must be"):
        load_workflow(path)


@pytest.mark.parametrize(("value", "expected"), [("false", False), ("true", True)])
def test_workflow_parses_quoted_complete_on_skip_boolean(
    tmp_path: Path,
    value: str,
    expected: bool,
) -> None:
    raw = yaml.safe_load((_SAMPLE / "yaml/workflow.yaml").read_text())
    raw["steps"][0]["complete_on_skip"] = value
    path = tmp_path / "workflow.yaml"
    path.write_text(yaml.safe_dump(raw))

    workflow = load_workflow(path)

    assert workflow.steps[raw["steps"][0]["id"]].complete_on_skip is expected


def test_workflow_rejects_invalid_complete_on_skip_boolean(tmp_path: Path) -> None:
    raw = yaml.safe_load((_SAMPLE / "yaml/workflow.yaml").read_text())
    raw["steps"][0]["complete_on_skip"] = "sometimes"
    path = tmp_path / "workflow.yaml"
    path.write_text(yaml.safe_dump(raw))

    with pytest.raises(ValueError, match="complete_on_skip must be a boolean"):
        load_workflow(path)


@pytest.mark.asyncio
async def test_file_output_writes_session_bounded_jsonl(tmp_path: Path) -> None:
    files = FileOutputAgent(tmp_path, history_size=4)
    runtime = AgentRuntime()
    runtime.register("files", files)
    leave_generation: str | None = None

    class LeaveObserver(Agent):
        @subscribe(PARTICIPANT_LEFT_TOPIC)
        async def participant_left(
            self,
            _event: ParticipantLeft,
            ctx: RuntimeContext,
        ) -> None:
            nonlocal leave_generation
            leave_generation = ctx.metadata.message_id

    runtime.register("leave-observer", LeaveObserver())

    async with runtime:
        await runtime.publish(
            PARTICIPANT_JOINED_TOPIC,
            ParticipantJoined(),
            participant_id="glasses/user",
        )
        await runtime.publish(
            FOREGROUND_RECORD_TOPIC,
            ForegroundRecord(
                timestamp_us=10,
                query="help me make tea",
                response="Hold the package in view.",
                tools=["workflow__start"],
            ),
            participant_id="glasses/user",
        )
        await runtime.publish(
            PARTICIPANT_LEFT_TOPIC,
            ParticipantLeft(),
            participant_id="glasses/user",
        )
        assert leave_generation is not None
        for producer in (
            "foreground",
            "change_watch",
            "transcript",
            "video_log",
        ):
            await runtime.publish(
                PARTICIPANT_CLEANUP_COMPLETE_TOPIC,
                ParticipantCleanupComplete(
                    generation=leave_generation,
                    producer=producer,
                ),
                participant_id="glasses/user",
            )
        await runtime.publish(
            GUIDANCE_RECORD_TOPIC,
            GuidanceRecord(
                timestamp_us=11,
                event="participant.left",
                message="",
                state={},
            ),
            participant_id="glasses/user",
        )
        await runtime.publish(
            PARTICIPANT_CLEANUP_COMPLETE_TOPIC,
            ParticipantCleanupComplete(
                generation=leave_generation,
                producer="guidance",
            ),
            participant_id="glasses/user",
        )

    path = next(tmp_path.glob("glasses-user-*/foreground.jsonl"))
    records = [json.loads(line) for line in path.read_text().splitlines()]
    assert records[0]["type"] == "session"
    assert records[1]["tools"] == ["workflow__start"]
    assert records[-1]["type"] == "session_end"
    guidance = [
        json.loads(line)
        for line in next(tmp_path.glob("glasses-user-*/guidance.jsonl"))
        .read_text()
        .splitlines()
    ]
    assert guidance[-2]["event"] == "participant.left"
    assert guidance[-1]["type"] == "session_end"


@pytest.mark.asyncio
async def test_relay_event_log_buffers_and_excludes_stream_chunks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    callback = None

    def register(_name, registered_callback):
        nonlocal callback
        callback = registered_callback

    async def flush_async() -> None:
        return None

    monkeypatch.setattr(nemo_relay.subscribers, "register", register)
    monkeypatch.setattr(nemo_relay.subscribers, "flush_async", flush_async)
    monkeypatch.setattr(nemo_relay.subscribers, "deregister", lambda _name: None)

    class Event:
        def __init__(self, name: str) -> None:
            self.kind = "mark"
            self.name = name

        def to_json(self) -> str:
            return json.dumps({"name": self.name})

    async with _relay_event_log(tmp_path):
        assert callback is not None
        callback(Event("llm.chunk"))
        callback(Event("turn.summary"))

    events = [
        yaml.safe_load(line)
        for line in (tmp_path / "relay-events.jsonl").read_text().splitlines()
    ]
    names = [event["name"] for event in events]
    assert "llm.chunk" not in names
    assert "turn.summary" in names


def test_default_prompts_come_from_packaged_files(tmp_path: Path) -> None:
    config = load_config(_SAMPLE / "yaml/tea_making_worker.yaml")
    prompt_dir = _WORKER / "tea_making_worker/prompts"
    current_view_prompt = (prompt_dir / "current_view.txt").read_text().strip()
    assert (
        config.foreground_prompt
        == (prompt_dir / "foreground_prompt.txt").read_text().strip()
    )
    assert (
        config.video_delta_prompt
        == (prompt_dir / "video_delta_prompt.txt").read_text().strip()
    )
    assert "change_watch__commit exactly once" in config.change_watch_event_prompt
    assert "tool-only visual-change classifier" in config.change_watch_event_prompt
    assert "return no assistant text" in config.change_watch_event_prompt
    assert "Continued presence" in config.change_watch_event_prompt
    assert "video_log__commit exactly once" in config.video_delta_prompt
    assert "tool-only visual-delta classifier" in config.video_delta_prompt
    assert "return no assistant text" in config.video_delta_prompt
    assert "transcript__commit_summary exactly once" in config.transcript_summary_prompt
    assert "user's first-person view" in current_view_prompt
    assert "only visible evidence" in current_view_prompt
    assert "what am I looking at" not in current_view_prompt.lower()

    override = tmp_path / "worker.yaml"
    override.write_text("foreground_prompt: Explicit override\n")
    assert load_config(override).foreground_prompt == "Explicit override"

    matching_prompt = tmp_path / "matching-prompt.txt"
    matching_prompt.write_text((prompt_dir / "foreground_prompt.txt").read_text())
    override.write_text("foreground_prompt_file: matching-prompt.txt\n")
    matching_config = load_config(override)
    assert matching_config.foreground_prompt == config.foreground_prompt


def test_foreground_prompt_has_route_eval_cases() -> None:
    cases = yaml.safe_load((_SAMPLE / "eval/cases.yaml").read_text())
    common_prompt = (
        _WORKER / "tea_making_worker/prompts/foreground_prompt.txt"
    ).read_text()
    idle_prompt = (
        _WORKER / "tea_making_worker/prompts/foreground_idle.txt"
    ).read_text()
    workflow = load_workflow(_SAMPLE / "yaml/workflow.yaml")
    active_prompt = "\n".join(
        (
            foreground_module._TEA_PROMPT,
            foreground_module._VOICE_PROMPT,
            foreground_module._ACTIVE_POLICY,
            *(step.voice.prompt for step in workflow.steps.values()),
        )
    )
    legacy_refusal = "I can only help with the active tea guide right now."
    idle_model_prompt = f"{common_prompt}\n\n{idle_prompt}".lower()
    active_model_prompt = f"{common_prompt}\n\n{active_prompt}".lower()
    assert legacy_refusal not in common_prompt
    assert legacy_refusal not in idle_prompt
    for worked_example_term in ("holding", "color", "shirt", "clothing"):
        assert worked_example_term not in idle_model_prompt
        assert worked_example_term not in active_model_prompt
    assert "general-purpose assistant" in idle_prompt
    assert "answer tea-making questions" in active_prompt.lower()
    assert {"decline", "unrelated"} <= set(active_prompt.lower().split())

    root_cases = [
        case
        for case in cases
        if case.get("kind") != "observation"
        and case.get("route", "root") == "root"
    ]
    assert {case["expected_tool"] for case in root_cases} == {
        None,
        "application_context__query",
        "change_watch__start",
        "change_watch__stop",
        "current_view",
        "rag_lookup",
        "transcript__start",
        "video_log__start",
        "workflow__start",
    }
    active_cases = [case for case in cases if case.get("route") == "active"]
    assert {case["expected_tool"] for case in active_cases} == {
        None,
        "application_context__query",
        "change_watch__start",
        "change_watch__stop",
        "clock__timer",
        "current_view",
        "workflow__advance",
        "workflow__reset",
        "workflow__restart",
        "workflow__status",
    }
    unrelated_cases = [
        case for case in active_cases if case["name"].startswith("active-rejects-")
    ]
    assert len(unrelated_cases) >= 4
    assert all(case["expected_tool"] is None for case in unrelated_cases)
    assert all("expected_response" not in case for case in unrelated_cases)
    advance_cases = [
        case for case in active_cases if case["expected_tool"] == "workflow__advance"
    ]
    assert advance_cases
    assert all(isinstance(case.get("expected_skip"), bool) for case in advance_cases)
    observation_cases = [case for case in cases if case.get("kind") == "observation" and case["step"] == "identify"]
    assert len(observation_cases) >= 4
    assert all(case["expected_updates"] == {} for case in observation_cases)

    water_cases = [case for case in cases if case.get("kind") == "observation" and case["step"] == "fill_water"]
    assert water_cases
    for case in water_cases:
        assert isinstance(case["expected_effective_updates"], dict)
        expected_hits = case["expected_evidence_hits"]
        assert type(case["expected_complete"]) is bool
        if expected_hits <= case.get("prior_evidence_hits", 0):
            assert case["expected_decision"] in {"negative", "unknown"}
        else:
            assert case["expected_decision"] == "positive"

    positive_active_names = {
        case["name"]
        for case in active_cases
        if case.get("forbidden_response") == legacy_refusal
        or case["expected_tool"] in {
            "change_watch__start",
            "current_view",
            "workflow__status",
        }
    }
    assert {
        "active-answers-current-step-question",
        "active-routes-workflow-status",
        "active-routes-step-visual-question",
        "active-starts-background-watch",
    } <= positive_active_names

    idle_unrelated = next(
        case
        for case in root_cases
        if case["name"] == "idle-answers-unrelated-general-knowledge"
    )
    assert idle_unrelated["forbidden_response"] == legacy_refusal
    idle_visual = next(
        case
        for case in root_cases
        if case["name"] == "idle-routes-visible-shirt-color"
    )
    assert idle_visual["expected_tool"] == "current_view"
    assert idle_visual["forbidden_response"] == legacy_refusal
    first_person_view = next(
        case
        for case in root_cases
        if case["name"] == "idle-routes-first-person-view"
    )
    assert first_person_view["expected_tool"] == "current_view"
    active_visual = next(
        case
        for case in active_cases
        if case["name"] == "active-rejects-unrelated-visual-question"
    )
    assert active_visual["expected_tool"] is None
    assert "expected_response_pattern" in active_visual
    assert "expected_response" not in active_visual


def _activate_test_step(guidance: GuidanceAgent, step_id: str) -> None:
    session = guidance.store.get("active")
    guidance.store.start(session)
    while session.step_id != step_id:
        assert session.step_id is not None
        if session.step_id == "start_steeping" and step_id == "steep_timer":
            guidance.store.observe(session, "accepted")
            guidance.store.observe(session, "accepted")
            committed = guidance.store.commit(
                session,
                {"steeping_started_at_us": 1, "steeping_started": True},
                "",
            )
            assert committed.complete
            guidance.store.advance(session, skip=False)
        else:
            guidance.store.advance(session, skip=True)


def _foreground_for_route_test(
    prompt: str,
    *,
    step_id: str = "fill_water",
    workflow_path: Path | None = None,
) -> ForegroundAgent:
    workflow = load_workflow(workflow_path or _SAMPLE / "yaml/workflow.yaml")
    guidance = GuidanceAgent(
        workflow=workflow,
        llm=SimpleNamespace(),  # type: ignore[arg-type]
        current_frame=SimpleNamespace(),  # type: ignore[arg-type]
        image_query=SimpleNamespace(_read_temperature=AsyncMock()),
        rag=SimpleNamespace(),  # type: ignore[arg-type]
    )
    _activate_test_step(guidance, step_id)
    images = SimpleNamespace(images=ImageRegistry(), get_current_frame=SimpleNamespace())
    foreground = ForegroundAgent(
        llm=SimpleNamespace(),  # type: ignore[arg-type]
        images=images,  # type: ignore[arg-type]
        vlm=SimpleNamespace(),  # type: ignore[arg-type]
        rag=SimpleNamespace(),  # type: ignore[arg-type]
        guidance=guidance,
        background_context=SimpleNamespace(),  # type: ignore[arg-type]
        change_watch=SimpleNamespace(),  # type: ignore[arg-type]
        transcript=SimpleNamespace(),  # type: ignore[arg-type]
        video_log=SimpleNamespace(),  # type: ignore[arg-type]
        prompt=prompt,
    )
    foreground._root_tools = lambda *_args, **_kwargs: ToolSet(())
    return foreground


@pytest.mark.parametrize(
    ("step_id", "query", "expected_tools"),
    [
        ("identify", "Read the visible tea label.", {"current_view", "rag_lookup"}),
        ("fill_water", "Check whether water is visible.", {"current_view"}),
        (
            "heat_water",
            "Read the visible temperature.",
            {"current_view", "temperature__verify"},
        ),
        ("start_steeping", "Check whether the tea is immersed.", {"current_view"}),
        ("steep_timer", "Monitor the steeping timer.", {"clock__timer"}),
    ],
)
def test_every_focused_step_selects_its_declared_live_tools(
    step_id: str,
    query: str,
    expected_tools: set[str],
) -> None:
    config = load_config(_SAMPLE / "yaml/tea_making_worker.yaml")
    foreground = _foreground_for_route_test(
        config.foreground_prompt,
        step_id=step_id,
    )

    turn = foreground._prepare_turn(
        "active",
        query=query,
        ctx=None,
        timestamp_us=None,
    )

    assert turn.agent.name == f"foreground_tea_{step_id}"
    assert {name for name, _tool in turn.tools.items()} == expected_tools | {
        "workflow__advance",
        "workflow__reset",
        "workflow__restart",
        "workflow__status",
    }


def test_workflow_tool_typo_fails_when_guidance_is_built(tmp_path: Path) -> None:
    raw = yaml.safe_load((_SAMPLE / "yaml/workflow.yaml").read_text())
    raw["steps"][0]["voice"]["tools"].append("current_veiw")
    path = tmp_path / "workflow.yaml"
    path.write_text(yaml.safe_dump(raw))

    with pytest.raises(ValueError, match="current_veiw"):
        GuidanceAgent(
            workflow=load_workflow(path),
            llm=SimpleNamespace(),  # type: ignore[arg-type]
            current_frame=SimpleNamespace(),  # type: ignore[arg-type]
            image_query=SimpleNamespace(),  # type: ignore[arg-type]
            rag=SimpleNamespace(),  # type: ignore[arg-type]
        )


def test_foreground_route_appends_policy_through_constructor() -> None:
    config = load_config(_SAMPLE / "yaml/tea_making_worker.yaml")
    foreground = _foreground_for_route_test(config.foreground_prompt)

    idle_prompt, _, idle_route = foreground._prepare_route(
        "idle", query="Hello", ctx=None, timestamp_us=None
    )
    active_turn = foreground._prepare_turn(
        "active", query="What should I do?", ctx=None, timestamp_us=None
    )
    assert idle_route == "root"
    assert "general-purpose assistant" in idle_prompt
    assert active_turn.route == "tea"
    assert active_turn.agent.name == "foreground_tea_fill_water"
    assert "general-purpose assistant" not in active_turn.agent.system_prompt
    water_voice_prompt = foreground._guidance.workflow.step("fill_water").voice.prompt
    assert water_voice_prompt in active_turn.agent.system_prompt
    assert json.loads(active_turn.user_message) == {
        "request": "What should I do?",
        "state": {
            "tea_name": "generic tea",
            "target_temperature_c": 93,
            "steep_duration_s": 180,
            "water_filled": False,
        },
    }
    assert {name for name, _tool in active_turn.tools.items()} == {
        "workflow__advance",
        "workflow__reset",
        "workflow__restart",
        "workflow__status",
    }


def test_foreground_route_appends_policy_to_prompt_override(tmp_path: Path) -> None:
    override = tmp_path / "worker.yaml"
    override.write_text("foreground_prompt: Explicit override\n")
    config = load_config(override)
    foreground = _foreground_for_route_test(config.foreground_prompt)

    idle_prompt, _, idle_route = foreground._prepare_route(
        "idle", query="Hello", ctx=None, timestamp_us=None
    )
    active_turn = foreground._prepare_turn(
        "active", query="What should I do?", ctx=None, timestamp_us=None
    )
    assert idle_route == "root"
    assert idle_prompt.startswith("Explicit override\n\n")
    assert "general-purpose assistant" in idle_prompt
    assert active_turn.route == "tea"
    assert not active_turn.agent.system_prompt.startswith("Explicit override")
    assert active_turn.agent.name == "foreground_tea_fill_water"
