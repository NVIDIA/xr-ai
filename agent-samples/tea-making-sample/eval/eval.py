# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Live-model routing eval for idle and active tea-guide turns."""

from __future__ import annotations

import asyncio
import json
import re
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import yaml
from tea_making_worker.background_context import BackgroundContextAgent
from tea_making_worker.change_watch import ChangeWatchAgent
from tea_making_worker.config import load_config
from tea_making_worker.foreground import ForegroundAgent
from tea_making_worker.observation_decisions import _make_observation_decisions
from tea_making_worker.spec import Workflow, load_workflow
from tea_making_worker.transcript import TranscriptAgent
from tea_making_worker.video_log import VideoLogAgent
from tea_making_worker.workflow import GuidanceAgent, _state_contract, _TriggerResult
from tea_making_worker.workflow_state import WorkflowSession
from tea_making_worker.workflow_tools import CommitRequest
from xr_ai_models import (
    ChatMessage,
    DecisionService,
    LLMService,
    ToolCall,
    load_models_config,
    make_llm,
)
from xr_ai_tools import ToolSet
from xr_ai_tools.current_frame import ImageFrame
from xr_ai_tools.image import ImageReference, ImageRegistry
from xr_ai_tools.tool_calling import tool_definitions

_SAMPLE = Path(__file__).resolve().parents[1]
_MIN_PASS_RATE = 0.80


def _build_agents(
    llm: LLMService,
    workflow: Workflow,
    decisions: DecisionService | None = None,
) -> tuple[ForegroundAgent, GuidanceAgent]:
    config = load_config(_SAMPLE / "yaml" / "tea_making_worker.yaml")
    images = SimpleNamespace(
        images=ImageRegistry(),
        get_current_frame=SimpleNamespace(),
    )
    placeholder = SimpleNamespace()
    guidance = GuidanceAgent(
        workflow=workflow,
        llm=llm,
        current_frame=images.get_current_frame,
        image_query=placeholder,
        rag=placeholder,
        decisions=decisions,
    )
    change_watch = ChangeWatchAgent(
        images=images,
        vlm=placeholder,
        llm=llm,
        caption_prompt="Caption the current view.",
        event_prompt="Compare the views.",
        default_instruction="important changes",
        interval_s=2.0,
    )
    transcript = TranscriptAgent(
        llm=llm,
        summary_prompt="Summarize the transcript.",
    )
    video_log = VideoLogAgent(
        images=images,
        vlm=placeholder,
        llm=llm,
        caption_prompt="Caption the current view.",
        delta_prompt="Compare the views.",
        interval_s=2.0,
    )
    foreground = ForegroundAgent(
        llm=llm,
        images=images,
        vlm=placeholder,
        rag=placeholder,
        guidance=guidance,
        background_context=BackgroundContextAgent(),
        change_watch=change_watch,
        transcript=transcript,
        video_log=video_log,
        prompt=config.foreground_prompt,
    )
    return foreground, guidance


def _active_route(
    guidance: GuidanceAgent,
    case: dict[str, Any],
    participant_id: str,
) -> None:
    target_step = str(case["step"])
    session = guidance.store.get(participant_id)
    guidance.store.start(session)
    while session.step_id != target_step:
        if not session.active or session.step_id is None:
            raise ValueError(f"cannot reach active step {target_step!r}")
        if session.step_id == "start_steeping" and target_step == "steep_timer":
            guidance.store.observe(session, "accepted")
            guidance.store.observe(session, "accepted")
            result = guidance.store.commit(
                session,
                {"steeping_started_at_us": 1, "steeping_started": True},
                "",
            )
            if not result.accepted or not result.complete:
                raise ValueError("could not complete start_steeping for timer eval")
            guidance.store.advance(session, skip=False)
        else:
            guidance.store.advance(session, skip=True)
    state_updates = dict(case.get("state_updates", {}))
    if state_updates:
        for _observation in case.get("observations", []):
            guidance.store.observe(session, "accepted")
        result = guidance.store.commit(session, state_updates, "")
        if not result.accepted:
            raise ValueError(f"state updates for {case['name']!r} were rejected: {state_updates!r}")
    if guidance.active_context(participant_id) is None:
        raise ValueError(f"case {case['name']!r} did not produce an active route")


def _normalize_response(text: str) -> str:
    return " ".join(text.split())


def _observation_session(
    guidance: GuidanceAgent,
    case: dict[str, Any],
    participant_id: str,
) -> WorkflowSession:
    _active_route(guidance, case, participant_id)
    session = guidance.store.get(participant_id)
    for _ in range(case.get("prior_evidence_hits", 0)):
        guidance.store.observe(session, "accepted")
    return session


def _observation_turn(
    guidance: GuidanceAgent,
    case: dict[str, Any],
    participant_id: str,
) -> tuple[tuple[ChatMessage, ...], ToolSet]:
    session = _observation_session(guidance, case, participant_id)
    step = guidance.workflow.step(str(case["step"]))
    quick = guidance._named_tools(session, step.agent.tools)
    commit = guidance._observation_commit_tool(session, step, session.revision)
    tools = ToolSet({commit.name: commit, **dict(quick.items())})
    request = json.dumps(
        {
            "observation": case["observation"],
            "already_complete": False,
            "state": guidance.workflow.project(step, session.state),
        },
        ensure_ascii=False,
        separators=(",", ":"),
    )
    system = "\n".join(
        (
            guidance._observation_prompt,
            _state_contract(guidance.workflow, step),
            step.agent.prompt,
        )
    )
    return (
        ChatMessage(role="system", content=system),
        ChatMessage(role="user", content=request),
    ), tools


async def _score_tool_calls(
    case: dict[str, Any],
    calls: list[ToolCall],
    tools: ToolSet,
    session: WorkflowSession | None,
) -> list[str]:
    errors: list[str] = []
    observation = None
    for call in calls:
        tool = tools.get(call.name)
        if tool is None:
            errors.append(f"unknown tool {call.name!r}")
            continue
        try:
            request = tool.request_model.model_validate_json(call.arguments)
        except ValueError as exc:
            errors.append(f"invalid {call.name!r} arguments: {exc}")
            continue
        if call.name == "workflow__commit" and isinstance(request, CommitRequest):
            observation = request

    expected_skip = case.get("expected_skip")
    if expected_skip is not None and calls:
        try:
            arguments = json.loads(calls[0].arguments)
        except json.JSONDecodeError:
            pass
        else:
            if isinstance(arguments, dict) and arguments.get("skip") is not bool(expected_skip):
                errors.append(
                    f"advance skip was {arguments.get('skip')!r}, expected {bool(expected_skip)!r}"
                )

    if (
        session is not None
        and not errors
        and case["expected_tool"] == "workflow__commit"
        and [call.name for call in calls] == ["workflow__commit"]
        and observation is not None
    ):
        commit = tools.get("workflow__commit")
        assert commit is not None
        state_before = session.state.copy()
        hits_before = session.evidence_hits
        result = await commit.execute(observation)
        # The first valid hit records evidence without applying the filled patch.
        if not result.accepted and session.evidence_hits <= hits_before:
            errors.append(f"workflow rejected the observation: {result.message}")

        expected_updates = case.get("expected_updates")
        if expected_updates is not None and (
            observation.updates != expected_updates
            or any(type(value) is not type(expected_updates[key]) for key, value in observation.updates.items())
        ):
            errors.append(f"observation updates were {observation.updates!r}, expected {expected_updates!r}")
        expected_evidence = case.get("expected_evidence")
        if expected_evidence is not None and observation.evidence != expected_evidence:
            errors.append(f"observation evidence was {observation.evidence!r}, expected {expected_evidence!r}")
        errors.extend(_score_observation_state(case, session, state_before, result.complete))
    return errors


def _score_observation_state(
    case: dict[str, Any],
    session: WorkflowSession,
    state_before: dict[str, Any],
    complete: bool,
) -> list[str]:
    errors = []
    expected_effective = case.get("expected_effective_updates")
    if expected_effective is not None:
        changes = {
            key: value for key, value in session.state.items()
            if key not in state_before or value != state_before[key]
        }
        if changes != expected_effective:
            errors.append(f"applied state changes were {changes!r}, expected {expected_effective!r}")
    expected_hits = case.get("expected_evidence_hits")
    if expected_hits is not None and session.evidence_hits != expected_hits:
        errors.append(f"evidence hits were {session.evidence_hits}, expected {expected_hits}")
    expected_complete = case.get("expected_complete")
    if expected_complete is not None and complete is not expected_complete:
        errors.append(f"step completion was {complete}, expected {expected_complete}")
    return errors


async def _score_decision_observation(
    guidance: GuidanceAgent,
    case: dict[str, Any],
    participant_id: str,
) -> tuple[str, list[str]]:
    session = _observation_session(guidance, case, participant_id)
    step = guidance.workflow.step(str(case["step"]))
    state_before = session.state.copy()
    hits_before = session.evidence_hits
    choice, result = await guidance._observe_decision(session, step, case["observation"], session.revision)
    errors = _score_observation_state(case, session, state_before, result.complete)
    if choice != case["expected_decision"]:
        errors.append(f"decision was {choice!r}, expected {case['expected_decision']!r}")
    if not result.accepted and session.evidence_hits <= hits_before:
        errors.append(f"workflow rejected the decision: {result.message}")
    return choice, errors


async def _score_temperature_observation(
    guidance: GuidanceAgent, case: dict[str, Any], participant_id: str,
) -> list[str]:
    session = _observation_session(guidance, case, participant_id)
    step = guidance.workflow.step(case["step"])
    if declaration := case.get("declared_unit"):
        applied = await guidance._declare_instrument_unit(
            participant_id, f"{participant_id}-unit", f"My kettle displays {declaration}.",
        )
        if applied != declaration:
            return ["unit declaration rejected"]
    state_before = session.state.copy()
    for sequence, reading in enumerate(case["readings"], 1):
        frame = ImageFrame(
            image=ImageReference(uri=f"caption-{sequence}.jpg"),
            width=1,
            height=1,
            timestamp_us=sequence,
            sequence=sequence,
            participant_id=participant_id,
            track_id="eval",
        )
        await guidance._observe_temperature(
            session, step,
            _TriggerResult(available=True, value=json.dumps(reading), frame=frame),
            session.revision,
        )
    return _score_observation_state(case, session, state_before, guidance.store.step_complete(session))


async def main() -> None:
    cases = yaml.safe_load((_SAMPLE / "eval" / "cases.yaml").read_text(encoding="utf-8"))
    models_path = _SAMPLE / "yaml" / "models.local.json"
    models = load_models_config(models_path)
    workflow = load_workflow(_SAMPLE / "yaml" / "workflow.yaml")
    llm = make_llm(models, "llm")
    decisions = None
    passed_count = 0
    try:
        decisions = _make_observation_decisions(workflow, models)
        foreground, guidance = _build_agents(llm, workflow, decisions)
        for index, case in enumerate(cases):
            participant_id = f"tea-eval-{index}"
            observation_case = case.get("kind") == "observation"
            if observation_case and workflow.step(case["step"]).agent.mode == "clef":
                choice, errors = await _score_decision_observation(guidance, case, participant_id)
                label = "MISS" if errors else "PASS"
                print(f"{label} {case['name']}: decision={choice!r} errors={errors!r}")
                passed_count += not errors
                continue
            if observation_case and workflow.step(case["step"]).agent.mode == "temperature":
                errors = await _score_temperature_observation(guidance, case, participant_id)
                label = "MISS" if errors else "PASS"
                print(f"{label} {case['name']}: errors={errors!r}")
                passed_count += not errors
                continue
            if observation_case:
                messages, tools = _observation_turn(guidance, case, participant_id)
            else:
                if case.get("route", "root") == "active":
                    _active_route(
                        guidance,
                        case,
                        participant_id,
                    )
                turn = foreground._prepare_turn(
                    participant_id,
                    query=case["query"],
                    ctx=None,
                    timestamp_us=None,
                )
                expected_route = (
                    "tea" if case.get("route", "root") == "active" else "root"
                )
                if turn.route != expected_route:
                    raise ValueError(
                        f"case {case['name']!r} prepared route {turn.route!r}, expected {expected_route!r}"
                    )
                messages = (
                    ChatMessage(role="system", content=turn.agent.system_prompt),
                    ChatMessage(role="user", content=turn.user_message),
                )
                tools = turn.tools
            response = await llm.chat(
                messages,
                tools=tool_definitions(tools),
                max_tokens=512,
                temperature=0.0,
                enable_thinking=False,
            )
            calls = response.tool_calls or []
            content = response.content or ""
            actual_tools = [call.name for call in calls]
            expected_tool = case["expected_tool"]
            expected_tools = [] if expected_tool is None else [expected_tool]
            session = guidance.store.get(participant_id) if observation_case else None
            errors = await _score_tool_calls(case, calls, tools, session)
            normalized_content = _normalize_response(content)
            expected_response = case.get("expected_response")
            if expected_response is not None and normalized_content != _normalize_response(
                str(expected_response)
            ):
                errors.append(f"response did not equal {expected_response!r}")
            expected_response_pattern = case.get("expected_response_pattern")
            if expected_response_pattern is not None and re.search(
                str(expected_response_pattern), normalized_content
            ) is None:
                errors.append(
                    f"response did not match {expected_response_pattern!r}"
                )
            max_response_chars = case.get("max_response_chars")
            if max_response_chars is not None and len(normalized_content) > int(
                max_response_chars
            ):
                errors.append(
                    f"response exceeded {max_response_chars} characters: "
                    f"{len(normalized_content)}"
                )
            forbidden_response = case.get("forbidden_response")
            if forbidden_response is not None and _normalize_response(
                str(forbidden_response)
            ) in normalized_content:
                errors.append(f"response contained forbidden {forbidden_response!r}")
            passed = actual_tools == expected_tools and not errors
            label = "PASS" if passed else "MISS"
            print(f"{label} {case['name']}: tools={actual_tools!r} content={content!r}")
            if passed:
                passed_count += 1
    finally:
        if decisions is not None:
            await decisions.close()
        await llm.close()
    print(f"RESULT {passed_count}/{len(cases)} cases passed")
    pass_rate = passed_count / len(cases)
    if pass_rate < _MIN_PASS_RATE:
        raise SystemExit(
            f"overall pass rate {pass_rate:.1%} is below {_MIN_PASS_RATE:.0%}"
        )


if __name__ == "__main__":
    asyncio.run(main())
