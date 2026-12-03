# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run an explicit Python SOP; route general questions to SDK Conversation.

Read _procedure() for the five-step connection. Independent async flow functions
own recognition/timing and report full state; this agent stores the latest
labeled snapshots, owns controls/tasks/transitions, records evidence, and supplies
one SOP-context source to the separate conversation agent. No YAML step language
or separate workflow engine participates in execution.
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import time
from collections.abc import Awaitable, Callable, Coroutine
from dataclasses import dataclass, field
from datetime import UTC, datetime
from functools import partial
from typing import Any, Literal
from uuid import uuid4

import nemo_relay
from xr_ai_conversation import ContextManager, ConversationContextUpdate
from xr_ai_hub import FrameUnavailable
from xr_ai_interaction import ResponseOutputs
from xr_ai_models import DecisionAnswer, DecisionQuestion, DecisionService, LLMService
from xr_ai_routing import AgentTurn, DestinationResult, current_turn_context
from xr_ai_runtime import Agent, AgentRuntime, RuntimeClosedError
from xr_ai_tools.current_frame import CurrentFrameRequest, CurrentFrameTool
from xr_ai_tools.rag import RAGTools
from xr_ai_tools.vision import ImageQueryTool
from xr_ai_voice import VOICE_OUTPUT_TOPIC

from ..components import (
    VisionRAGRetrievalState,
    run_timer_flow,
    run_vision_rag_retrieval_flow,
    run_visual_verification_flow,
)
from ..components.sop_run_recording import _attempt, _event, _frame, _json
from ..components.visual_verification_flow import VisualVerificationState
from .tea_data_models import BrewingSettings, TeaIdentity, _temperature_assessment_issue, _TemperatureObservation
from .tea_events import GUIDANCE_NOTICE_TOPIC, GUIDANCE_RECORD_TOPIC, GuidanceNotice, GuidanceRecord
from .tea_sop_configuration import SOPConfig

SOP_CONTEXT_SOURCE = "tea-making.sop-context"
_STEP_IDS = ("identify", "fill_water", "heat_water", "start_steeping", "steep_timer")
_LOGGER = logging.getLogger(__name__)


@dataclass(slots=True)
class _FlowRecord:
    """One runner-owned execution; callbacks cannot acquire or transfer ownership."""

    run_id: str | None
    status: str = "running"
    state: Any = None
    _task: asyncio.Task[Any] | None = None
    _stop_requested: bool = False

    def request_stop(self) -> None:
        """Request cancellation at most once, even when multiple owners unwind."""
        if self._stop_requested:
            return
        self._stop_requested = True
        if self._task is not None and not self._task.done() and not self._task.cancelling():
            self._task.cancel()


@dataclass(slots=True)
class _Session:
    """Runner-owned participant state; flow internals arrive only through snapshots."""

    participant_id: str
    run_id: str | None = None
    status: Literal["idle", "running", "completed", "stopped", "failed"] = "idle"
    revision: int = 0
    step_index: int = -1
    connected: bool = True
    procedure: asyncio.Task[None] | None = None
    flows: dict[str, _FlowRecord] = field(default_factory=dict)
    advance_requested: asyncio.Event = field(default_factory=asyncio.Event)
    ready: bool = False
    skipping: bool = False
    last_run: dict[str, Any] | None = None
    issue: str = ""
    last_interaction: dict[str, Any] | None = None
    display_unit: str | None = None
    display_unit_source: dict[str, Any] | None = None
    temperature_context_revision: int = 0
    unit_gap_asked: tuple[str, int] | None = None
    native_reply_entry: tuple[int, asyncio.Future[str]] | None = None
    timer_start_source: str | None = None


@dataclass(frozen=True, slots=True)
class _InteractionSnapshot:
    """Native identity plus the small immutable view used to interpret a turn."""

    session: _Session
    run_id: str | None
    revision: int
    state: dict[str, Any]


@dataclass(frozen=True, slots=True)
class _InteractionProposal:
    """Model choices remain proposals; native effects require positive support."""

    operation: DecisionAnswer
    referent: DecisionAnswer | None = None
    instrument_unit: DecisionAnswer | None = None

    @staticmethod
    def supported(answer: DecisionAnswer) -> bool:
        """Keep the existing positive-versus-all-other-mass authorization rule."""
        probabilities = answer.probabilities
        return (
            answer.choice in probabilities
            and all(math.isfinite(value) and value >= 0 for value in probabilities.values())
            and probabilities[answer.choice]
            > math.fsum(value for label, value in probabilities.items() if label != answer.choice)
        )


class SOPAgent(Agent):
    """Control-only SOP runner and owner of flow state supplied to conversation.

    Args:
        config: Ordinary Python application arguments for the explicit tea procedure.
        llm: Settings extraction/generation service.
        decisions: Semantic control authorization and visual judgment service.
        frames: SDK current-frame tool; the application owns its image lifetime.
        image_query: Omni image tool shared by the independent flow calls.
        rag: Existing typed retrieval tools.
        context: SDK context manager shared with the separate Conversation destination.
        runtime: Started/stopped by application composition.
        identification_image_query: Optional identification-only structured reader.
        temperature_image_query: Optional temperature-only structured reader; other checks use image_query.
    """

    def __init__(
        self,
        *,
        config: SOPConfig,
        llm: LLMService,
        decisions: DecisionService,
        frames: CurrentFrameTool,
        image_query: ImageQueryTool,
        rag: RAGTools,
        context: ContextManager,
        runtime: AgentRuntime,
        identification_image_query: ImageQueryTool | None = None,
        temperature_image_query: ImageQueryTool | None = None,
    ) -> None:
        super().__init__()
        self.config = config
        self._llm = llm
        self._decisions = decisions
        self._frames = frames
        self._image_query = image_query
        self._identification_image_query = identification_image_query or image_query
        self._temperature_image_query = temperature_image_query or image_query
        self._rag = rag
        self._context = context
        self._runtime = runtime
        self._responses = ResponseOutputs(
            runtime,
            VOICE_OUTPUT_TOPIC,
            source="sop",
            closed_errors=(RuntimeClosedError,),
        )
        self._sessions: dict[str, _Session] = {}
        self._closing = False
        self._participant_locks: dict[str, asyncio.Lock] = {}

    async def participant_joined(self, participant_id: str) -> None:
        """Admit a new participant; late callbacks retain their old session identity."""
        async with self._participant_locks.setdefault(participant_id, asyncio.Lock()):
            if not self._closing and participant_id not in self._sessions:
                session = _Session(participant_id)
                self._sessions[participant_id] = session
                await self._publish_context(session)

    async def participant_left(self, participant_id: str) -> None:
        """Close admission before draining owned flow work and clearing context."""
        async with self._participant_locks.setdefault(participant_id, asyncio.Lock()):
            session = self._sessions.pop(participant_id, None)
            if session is None:
                return
            session.connected = False
            await self._stop_run(session)
            await self._context.clear(participant_id)

    def _interaction_snapshot(self, participant_id: str) -> _InteractionSnapshot | None:
        """Expose native goals/outcomes, without treating the cursor as user intent."""
        session = self._sessions.get(participant_id)
        if session is None or not session.connected or self._closing:
            return None
        settings = self._resolved_settings(session)
        steps = {
            step_id: {
                "goal": self.config.messages[step_id].format_map(settings),
                "outcome": record.status,
                "ready": step_id == self._step_id(session) and session.ready,
            }
            for step_id, record in session.flows.items()
            if step_id in _STEP_IDS
        }
        state = {"status": session.status, "current_step": self._step_id(session), "steps": steps}
        if self._step_id(session) == "heat_water":
            state["instrument_unit"] = {"value": session.display_unit, "source": session.display_unit_source}
        return _InteractionSnapshot(session, session.run_id, session.revision, state)

    async def _apply_interaction(
        self,
        snapshot: _InteractionSnapshot,
        turn: AgentTurn,
        proposal: _InteractionProposal | None,
        *,
        started: Callable[[], Awaitable[None]],
    ) -> str | None:
        """Claim the response before committing, then return native reply text."""
        session = snapshot.session
        async with self._participant_locks.setdefault(turn.participant_id, asyncio.Lock()):
            if proposal is None:
                if self._sessions.get(turn.participant_id) is session and session.connected and not self._closing:
                    session.last_interaction = {
                        "turn_id": turn.turn_id,
                        "operation": "undetermined",
                        "outcome": "not_interpreted_input_limit",
                        "native_effect": False,
                        "recorded_at_us": time.time_ns() // 1000,
                    }
                    await self._publish_context(session)
                return
            operation = proposal.operation.choice
            target = proposal.referent.choice if proposal.referent is not None else "not_requested"
            unit = proposal.instrument_unit
            scope_matches = self._interaction_is_current(
                snapshot, turn.participant_id, require_revision=operation not in {"start", "stop", "restart"}
            )
            action_supported = (
                proposal.referent is not None
                and proposal.supported(proposal.operation)
                and proposal.supported(proposal.referent)
            )
            step_effect = (
                operation in {"next", "skip"}
                and target == self._step_id(session)
                and target in session.flows
                and session.status == "running"
                and (
                    (session.ready and self.config.advancement == "manual")
                    or (operation == "skip" and not session.ready)
                )
            )
            workflow_effect = operation in {"start", "stop", "restart"} and target == "workflow"
            unit_effect = (
                unit is not None
                and proposal.supported(unit)
                and unit.choice in {"celsius", "fahrenheit"}
                and self._step_id(session) == "heat_water"
                and session.status == "running"
                and unit.choice != session.display_unit
            )
            if (scope_matches and action_supported and (step_effect or workflow_effect)) or (
                self._interaction_is_current(snapshot, turn.participant_id) and unit_effect
            ):
                # Await in the caller's cancellation scope. A newer turn may
                # cancel this claim or the workflow may advance while it waits.
                await started()
                if asyncio.current_task().cancelling():
                    raise asyncio.CancelledError
                committed = asyncio.create_task(
                    self._finish_interaction(snapshot, turn, proposal),
                    context=nemo_relay.fork_asyncio_context(),
                )
                try:
                    return await asyncio.shield(committed)
                except asyncio.CancelledError:
                    while not committed.done():
                        try:
                            await asyncio.shield(committed)
                        except asyncio.CancelledError:
                            continue
                    committed.result()
                    raise
            else:
                return await self._finish_interaction(snapshot, turn, proposal)

    def _interaction_is_current(
        self, snapshot: _InteractionSnapshot, participant_id: str, *, require_revision: bool = True
    ) -> bool:
        """Check exact session/run/revision ownership, including fact updates."""
        return (
            not self._closing
            and self._sessions.get(participant_id) is snapshot.session
            and snapshot.session.connected
            and snapshot.session.run_id == snapshot.run_id
            and (not require_revision or snapshot.session.revision == snapshot.revision)
        )

    async def _finish_interaction(
        self, snapshot: _InteractionSnapshot, turn: AgentTurn, proposal: _InteractionProposal
    ) -> str | None:
        """Revalidate at commit and publish what actually happened for Conversation."""
        session = snapshot.session
        action_supported = (
            proposal.referent is not None
            and proposal.supported(proposal.operation)
            and proposal.supported(proposal.referent)
        )
        operation = proposal.operation.choice if action_supported or proposal.operation.choice == "none" else "unclear"
        target = proposal.referent.choice if proposal.referent is not None else "not_requested"
        unit = proposal.instrument_unit
        instrument_unit = unit.choice if unit is not None and proposal.supported(unit) else None
        outcome = "no_workflow_change"
        announcement: tuple[int, asyncio.Future[str]] | None = None
        response_text = None
        current_scope = self._interaction_is_current(snapshot, turn.participant_id)
        request_scope = self._interaction_is_current(
            snapshot, turn.participant_id, require_revision=operation not in {"start", "stop", "restart"}
        )
        if operation in {"none", "unclear"} and instrument_unit not in {"celsius", "fahrenheit"}:
            # Informational turns have no stale action to repeat. Conversation
            # should see the latest state even if the workflow advanced/reset.
            request_scope = (
                self._sessions.get(turn.participant_id) is session and session.connected and not self._closing
            )
        completed_target = (
            operation in {"next", "skip"}
            and target != self._step_id(session)
            and target in session.flows
            and session.flows[target].status in {"completed", "skipped"}
            and self._interaction_is_current(snapshot, turn.participant_id, require_revision=False)
        )
        if completed_target:
            outcome = "referenced_step_already_finished"
        elif not request_scope:
            outcome = "request_became_stale"
        elif operation in {"next", "skip"}:
            if session.status != "running":
                outcome = "workflow_not_running"
            elif target in session.flows and target != self._step_id(session):
                outcome = "referenced_step_already_finished"
            elif target == self._step_id(session) and target in session.flows:
                if operation == "next" and not session.ready:
                    outcome = "current_step_not_confirmed"
                elif session.ready:
                    if self.config.advancement == "manual":
                        announcement = (session.step_index + 1, asyncio.get_running_loop().create_future())
                        await self._control(session, "next", native_reply_entry=announcement)
                        outcome = "advanced_confirmed_step"
                    else:
                        outcome = "referenced_step_already_finished"
                else:
                    next_index = session.step_index + 1
                    announcement = (next_index, asyncio.get_running_loop().create_future())
                    await self._control(session, operation, native_reply_entry=announcement)
                    outcome = "requested_step_skipped"
            else:
                outcome = "requested_step_not_established"
        elif operation in {"start", "stop", "restart"} and target == "workflow":
            previous_run = session.run_id
            already_running = operation == "start" and session.status == "running"
            if operation in {"start", "restart"} and not already_running:
                announcement = (0, asyncio.get_running_loop().create_future())
            response_text = await self._control(session, operation, native_reply_entry=announcement)
            if already_running and self._step_id(session) is not None:
                response_text += " " + self.config.messages[self._step_id(session)].format_map(
                    self._resolved_settings(session)
                )
            outcome = "already_running" if already_running else f"workflow_{operation}_applied"
            if session.run_id is not None and previous_run != session.run_id:
                outcome = f"workflow_{operation}_new_run"
        if (
            current_scope
            and instrument_unit in {"celsius", "fahrenheit"}
            and self._sessions.get(turn.participant_id) is session
            and session.connected
            and session.run_id == snapshot.run_id
            and self._step_id(session) == "heat_water"
            and session.status == "running"
            and instrument_unit != session.display_unit
        ):
            session.display_unit = instrument_unit
            session.display_unit_source = {"kind": "user_declared", "turn_id": turn.turn_id, "text": turn.query}
            session.temperature_context_revision += 1
            session.revision += 1
            outcome = "instrument_unit_updated"
            # Replace this check's input context, not the SOP step. Its
            # confirmation window restarts after old inference has drained.
            temperature_record = session.flows.get("heat_water")
            if temperature_record is not None:
                await self._stop_flow(temperature_record)
        if announcement is not None:
            # Entry publishes the actual new goal and supplies one authoritative
            # native reply. It is never regenerated by a language model.
            response_text = await announcement[1]
        session.last_interaction = {
            "turn_id": turn.turn_id,
            "operation": operation,
            "requested_target": target,
            "outcome": outcome,
            "recorded_at_us": time.time_ns() // 1000,
        }
        await self._publish_context(session)
        return response_text

    async def stop(self) -> None:
        """Close admission and drain every participant's owned procedure."""
        self._closing = True
        for participant_id in tuple(self._sessions):
            await self.participant_left(participant_id)

    async def _control(
        self, session: _Session, control: str, *, native_reply_entry: tuple[int, asyncio.Future[str]] | None = None
    ) -> str:
        """End/reset share one drained idle transition; restart then starts fresh."""
        # Keep the former private spelling as a boundary alias, never as a
        # second semantic choice or a separate cleanup implementation.
        if control == "reset":
            control = "stop"
        if control in {"start", "restart"}:
            if control == "start" and session.status == "running":
                return self.config.messages["already_running"]
            await self._control(session, "stop")
            session.run_id = uuid4().hex
            session.revision += 1
            session.status = "running"
            session.issue = ""
            session.native_reply_entry = native_reply_entry
            session.procedure = asyncio.create_task(
                self._supervise(session),
                name=f"sop:{session.participant_id}",
                context=nemo_relay.fork_asyncio_context(),
            )
            await self._publish_context(session)
            return self.config.messages["start"]
        if control == "stop":
            await self._stop_run(session)
            if session.run_id:
                session.last_run = self._run_summary(session)
            session.status = "idle"
            session.run_id = None
            session.revision += 1
            session.step_index = -1
            session.flows.clear()
            session.ready = False
            session.skipping = False
            session.advance_requested.clear()
            session.display_unit = None
            session.display_unit_source = None
            session.temperature_context_revision = 0
            session.unit_gap_asked = None
            session.timer_start_source = None
            if session.native_reply_entry is not None:
                if not session.native_reply_entry[1].done():
                    session.native_reply_entry[1].set_result(self.config.messages["not_running"])
                session.native_reply_entry = None
            await self._publish_context(session)
            return self.config.messages["stop"]
        if control in {"next", "skip"}:
            if session.status != "running":
                return self.config.messages["not_running"]
            if control == "next" and not session.ready:
                return self.config.messages["not_ready"]
            session.native_reply_entry = native_reply_entry
            if control == "skip":
                session.skipping = True
                # Signal this step before awaiting cancellation; the procedure
                # may already enter its next step while the child drains.
                session.advance_requested.set()
                active_step = self._step_id(session)
                step_record = session.flows.get(active_step)
                if step_record is not None:
                    await self._stop_flow(step_record)
            else:
                session.advance_requested.set()
            return self.config.messages[control]
        raise ValueError("unknown SOP control")

    async def _supervise(self, session: _Session) -> None:
        """Surface a procedure failure without abandoning its sibling tasks or latest state."""
        try:
            await self._procedure(session)
        except asyncio.CancelledError:
            raise
        except Exception as error:
            # isolation boundary: this participant's background procedure is the
            # unit of work; expose its failure rather than silently restarting it.
            _LOGGER.exception("SOP failed for participant %s", session.participant_id)
            session.status = "failed"
            session.issue = str(error)
            if self._sessions.get(session.participant_id) is session:
                await self._publish_context(session)
                # A pending control reply and autonomous speech must not both
                # announce the same failure.
                entry = session.native_reply_entry
                await self._announce_entry(
                    session,
                    entry[0] if entry is not None else session.step_index,
                    self.config.messages["failed"],
                )
        finally:
            if session.native_reply_entry is not None:
                if not session.native_reply_entry[1].done():
                    session.native_reply_entry[1].set_result(self.config.messages["not_running"])
                session.native_reply_entry = None
            await self._drain_flows(session)

    async def _procedure(self, session: _Session) -> None:
        """Read the actual tea procedure front to back: ordinary Python calls and results."""
        flow_arguments = {**self._observation_arguments(session), "observer": self._identification_image_query}
        await self._run_step(
            session,
            0,
            lambda on_state: run_vision_rag_retrieval_flow(
                **flow_arguments,
                llm=self._llm,
                retrieval=self._rag.retrieve,
                visual_model=TeaIdentity,
                result_model=BrewingSettings,
                can_generate=lambda identity: identity.tea_type is not None,
                visual_question=self.config.identification_question,
                extraction_instructions=self.config.extraction_instructions,
                fallback_instructions=self.config.fallback_instructions,
                retrieval_query=lambda identity: " ".join(
                    filter(None, (identity.tea_name, identity.tea_type, self.config.retrieval_query_suffix))
                ),
                max_retrieved_passages=self.config.max_retrieved_passages,
                retrieved_text_limit=self.config.retrieved_text_limit,
                on_state=on_state,
            ),
        )

        # Skip defaults are applied here, after preserving validated partial
        # values reported by identification. They are never flow-internal guesses.
        resolved_settings = self._resolved_settings(session)
        await self._run_step(session, 1, lambda on_state: self._verify(session, self.config.water, on_state))

        # Only this application builds tea-specific wording. The visual function
        # receives an ordinary completed question/DecisionQuestion.
        await self._run_step(
            session,
            2,
            lambda on_state: self._temperature_check(session, resolved_settings["temperature_c"], on_state),
        )
        steeping_confirmation = await self._run_step(
            session,
            3,
            lambda on_state: self._verify(session, self.config.tea_bag, on_state),
        )
        # Bypassing visual confirmation is a manual progression, not a request
        # to omit steeping. The independent timer starts now in both cases.
        session.timer_start_source = (
            "visual_confirmation" if steeping_confirmation is not None else "user_skipped_visual_check"
        )
        await self._run_step(
            session,
            4,
            lambda on_state: run_timer_flow(
                duration_seconds=resolved_settings["duration_seconds"],
                update_interval_seconds=self.config.timer_update_interval_seconds,
                on_state=on_state,
            ),
        )
        session.status = "completed"
        session.revision += 1
        await self._publish_context(session)
        timer_message = "timer_skipped" if session.flows["steep_timer"].status == "skipped" else "timer_complete"
        await self._announce_entry(
            session,
            len(_STEP_IDS),
            self.config.messages[timer_message].format_map({"next_instruction": self.config.messages["complete"]}),
        )

    def _temperature_check(self, session: _Session, target_celsius: float, on_state):
        """Construct this execution from explicit reading/unit provenance."""
        declared_unit = session.display_unit
        replacements = {
            "target_temperature_c": f"{target_celsius:g}",
            "target_temperature_f": f"{target_celsius * 9 / 5 + 32:g}",
            "instrument_unit": declared_unit or "not established",
            "comparison_minimum": (
                f"{target_celsius * 9 / 5 + 32:g} degrees Fahrenheit"
                if declared_unit == "fahrenheit"
                else f"{target_celsius:g} degrees Celsius"
                if declared_unit == "celsius"
                else (
                    f"{target_celsius:g} degrees Celsius or {target_celsius * 9 / 5 + 32:g} degrees Fahrenheit, "
                    "matching the normalized observed unit"
                )
            ),
        }
        instructions = self.config.temperature
        completion = DecisionQuestion(
            instructions.completion.instructions.format_map(replacements),
            {
                label: criterion.format_map(replacements)
                for label, criterion in instructions.completion.criteria.items()
            },
        )

        def can_assess(reading: _TemperatureObservation) -> bool:
            return _temperature_assessment_issue(reading, declared_unit) is None

        return run_visual_verification_flow(
            **{**self._observation_arguments(session), "observer": self._temperature_image_query},
            decisions=self._decisions,
            question=instructions.question,
            completion=completion,
            observation_model=_TemperatureObservation,
            can_assess=can_assess,
            required_positives=self.config.required_positives,
            window_size=self.config.confirmation_window_size,
            on_state=on_state,
        )

    def _verify(self, session, instructions, on_state):
        """Supply only this visual check's question, criteria and runtime inputs."""
        return run_visual_verification_flow(
            **self._observation_arguments(session),
            decisions=self._decisions,
            question=instructions.question,
            completion=instructions.completion,
            required_positives=self.config.required_positives,
            window_size=self.config.confirmation_window_size,
            on_state=on_state,
        )

    def _observation_arguments(self, session: _Session) -> dict[str, Any]:
        """Share ordinary call arguments without introducing a flow configuration interpreter."""
        return {
            "frame_source": partial(self._acquire_frame, session),
            "observer": self._image_query,
            "poll_interval_seconds": self.config.poll_interval_seconds,
            "timeout_seconds": self.config.inference_timeout_seconds,
            "history_limit": self.config.history_limit,
            "observation_text_limit": self.config.observation_text_limit,
            "history_max_age_seconds": self.config.history_max_age_seconds,
        }

    async def _acquire_frame(self, session: _Session):
        """Record acquisition at the runner boundary, keeping flows independent of capture."""
        try:
            frame = await self._frames.execute(CurrentFrameRequest(participant_id=session.participant_id))
        except FrameUnavailable:
            return None
        await _frame(frame)
        return frame

    def _launch_flow(
        self,
        session: _Session,
        flow_id: str,
        create_flow: Callable[[Callable[[Any], Awaitable[None]]], Coroutine[Any, Any, Any]],
        *,
        record: _FlowRecord | None = None,
        task_group: asyncio.TaskGroup | None = None,
    ) -> _FlowRecord:
        """Register an execution explicitly before its lazy factory can report state.

        Callers await the record through _join_flow. A TaskGroup can own that
        join while the runner retains sole cancellation ownership of the work.
        """
        if record is None:
            previous = session.flows.get(flow_id)
            if previous is not None and (
                (previous._task is not None and not previous._task.done())
                or (previous._task is None and previous.status == "running" and not previous._stop_requested)
            ):
                raise RuntimeError("flow is still running; drain it before replacement")
            record = _FlowRecord(session.run_id)
            session.flows[flow_id] = record
        elif session.flows.get(flow_id) is not record:
            raise RuntimeError("flow ownership changed before launch")

        async def execute():
            try:
                result = await create_flow(partial(self._flow_state, session, flow_id, record))
            except asyncio.CancelledError:
                record.status = "stopped"
                raise
            except Exception:
                record.status = "failed"
                raise
            if flow_id not in _STEP_IDS:
                record.status = "stopped" if record._stop_requested else "completed"
            return result

        def start_flow() -> None:
            execution = execute()
            try:
                record._task = asyncio.create_task(
                    execution,
                    name=f"sop:{session.participant_id}:{flow_id}",
                    context=nemo_relay.fork_asyncio_context(),
                )
            except BaseException:
                execution.close()
                record.status = "failed"
                raise

        async def run_scoped_flow():
            if record._stop_requested:
                raise asyncio.CancelledError
            start_flow()
            return await self._join_flow(record)

        if task_group is None:
            start_flow()
        else:
            scope = run_scoped_flow()
            try:
                task_group.create_task(scope, name=f"sop-join:{session.participant_id}:{flow_id}")
            except BaseException:
                scope.close()
                record.status = "failed"
                raise
        return record

    async def _join_flow(self, record: _FlowRecord) -> Any:
        """Propagate the result and drain the real child if this join is cancelled."""
        task = record._task
        assert task is not None
        try:
            return await asyncio.shield(task)
        except asyncio.CancelledError:
            if asyncio.current_task().cancelling():
                await self._stop_flow(record)
            raise

    async def _stop_flow(self, record: _FlowRecord) -> None:
        task = record._task
        if task is not None and not task.done():
            record.request_stop()
            await self._drain(task)

    async def _drain_flows(self, session: _Session) -> None:
        records = tuple(session.flows.values())
        for record in records:
            record.request_stop()
        drain = asyncio.gather(
            *(record._task for record in records if record._task is not None),
            return_exceptions=True,
        )
        try:
            await self._drain(drain)
        finally:
            for record in records:
                if record.status == "running":
                    record.status = "stopped"
                record._task = None

    async def _run_step(
        self,
        session: _Session,
        step_index: int,
        create_flow: Callable[[Callable[[Any], Awaitable[None]]], Coroutine[Any, Any, Any]],
    ):
        """Enter one step, lazily launch it, then apply readiness/skip policy."""
        step_id = _STEP_IDS[step_index]
        record = _FlowRecord(session.run_id)
        session.flows[step_id] = record
        session.step_index = step_index
        session.revision += 1
        session.ready = False
        session.skipping = False
        session.advance_requested.clear()
        try:
            await self._publish_context(session)
            settings = self._resolved_settings(session)
            instruction = self.config.messages[step_id].format_map(settings)
            if step_index == 1 and session.flows["identify"].status == "completed":
                # One update combines resolution and next guidance; consecutive
                # same-source updates can replace each other in the voice queue.
                instruction = self.config.messages["identification_complete"].format_map(
                    {
                        **settings,
                        "duration_minutes": settings["duration_seconds"] / 60,
                        "temperature_source": settings["sources"]["temperature"]["kind"],
                        "duration_source": settings["sources"]["steep_duration"]["kind"],
                        "next_instruction": instruction,
                    }
                )
            elif step_index == 1 and session.flows["identify"].status == "skipped":
                instruction = self.config.messages["identification_skipped"].format_map(
                    {"next_instruction": instruction}
                )
            elif step_index == 2:
                water_outcome = session.flows["fill_water"].status
                if water_outcome in {"completed", "skipped"}:
                    message = "water_verified" if water_outcome == "completed" else "water_skipped"
                    instruction = self.config.messages[message].format_map(
                        {
                            **settings,
                            "next_instruction": instruction,
                        }
                    )
            elif step_index == 3:
                temperature_outcome = session.flows["heat_water"].status
                if temperature_outcome == "skipped":
                    instruction = self.config.messages["temperature_skipped"].format_map(
                        {"next_instruction": instruction}
                    )
                elif temperature_outcome == "completed":
                    temperature_state = session.flows["heat_water"].state
                    if temperature_state is not None:
                        assessment = self._flow_context(session, "heat_water", temperature_state).get("assessment")
                        # Announce the judge's actual completion evidence. A
                        # skipped check must never become a verified reading.
                        if assessment is not None and assessment["judgment"] == "positive":
                            instruction = self.config.messages["temperature_verified"].format_map(
                                {
                                    "reading_value": assessment["reading_value"],
                                    "reading_unit": assessment["effective_unit"].capitalize(),
                                    "minimum_value": assessment["minimum_value"],
                                    "next_instruction": instruction,
                                }
                            )
            elif step_index == 4:
                message = (
                    "tea_contact_skipped"
                    if session.flows["start_steeping"].status == "skipped"
                    else "tea_contact_verified"
                )
                instruction = self.config.messages[message].format_map({"next_instruction": instruction})
            await self._announce_entry(session, step_index, instruction)
            async with _attempt(
                session.participant_id,
                "flow",
                step_id=step_id,
                snapshot=lambda: self.context_snapshot(session.participant_id),
            ):
                while True:
                    if (
                        self._sessions.get(session.participant_id) is not session
                        or not session.connected
                        or session.status != "running"
                        or session.run_id != record.run_id
                        or session.flows.get(step_id) is not record
                        or asyncio.current_task().cancelling()
                    ):
                        raise asyncio.CancelledError
                    if session.skipping:
                        result = None
                        break
                    parameter_revision = session.temperature_context_revision
                    self._launch_flow(session, step_id, create_flow, record=record)
                    try:
                        result = await self._join_flow(record)
                    except asyncio.CancelledError:
                        if asyncio.current_task().cancelling():
                            raise
                        if not session.skipping and (
                            step_id != "heat_water" or session.temperature_context_revision == parameter_revision
                        ):
                            raise
                    if session.skipping:
                        # Skip committed before the join, so no result establishes completion.
                        result = None
                        break
                    if step_id == "heat_water" and session.temperature_context_revision != parameter_revision:
                        record = _FlowRecord(session.run_id)
                        session.flows[step_id] = record
                        continue
                    break
                record.status = "skipped" if session.skipping else "completed"
                session.ready = True
                await self._publish_context(session)
                await _event("step.finished", skipped=session.skipping, result=result)
                if self.config.advancement == "manual" and not session.skipping:
                    await session.advance_requested.wait()
                return result
        except Exception:
            record.status = "failed"
            raise
        finally:
            await self._stop_flow(record)
            record._task = None

    async def _flow_state(self, session: _Session, flow_id: str, record: _FlowRecord, state: Any) -> None:
        """Report state only for the exact execution already registered by the runner."""

        def owns_execution():
            return (
                self._sessions.get(session.participant_id) is session
                and session.connected
                and session.run_id == record.run_id
                and session.status == "running"
                and session.flows.get(flow_id) is record
                and record.status not in {"skipped", "stopped"}
                and not record._stop_requested
                and record._task is not None
                and not record._task.done()
                and not record._task.cancelling()
            )

        if not owns_execution():
            return
        if flow_id not in _STEP_IDS:
            record.status = state.status
        record.state = state
        await _event("flow.state", flow_id=flow_id, state=state)
        if not owns_execution():
            return
        await self._publish_context(session)
        if not owns_execution():
            return
        await self._runtime.publish(
            GUIDANCE_RECORD_TOPIC,
            GuidanceRecord(
                run_id=record.run_id,
                timestamp_us=time.time_ns() // 1000,
                event="flow.state",
                step_id=flow_id,
                message="",
                state=_json(state),
            ),
            participant_id=session.participant_id,
        )

        if flow_id == "heat_water" and state.observations:
            reading = state.observations[-1].parsed
            if (
                isinstance(reading, _TemperatureObservation)
                and reading.value is not None
                and reading.role != "setpoint"
                and not reading.has_other_unit
            ):
                conflict = (
                    reading.unit is not None
                    and session.display_unit is not None
                    and reading.unit != session.display_unit
                )
                gap = (
                    "conflicting_units"
                    if conflict
                    else "missing_unit"
                    if reading.unit is None and session.display_unit is None
                    else None
                )
                marker = (gap, session.temperature_context_revision)
                if gap is not None and marker != session.unit_gap_asked and "unit_needed" in self.config.messages:
                    session.unit_gap_asked = marker
                    await self._notice(session, self.config.messages["unit_needed"])

    def _resolved_settings(self, session: _Session) -> dict[str, Any]:
        """Use valid partial results and label only missing values as runner defaults."""
        identification_record = session.flows.get("identify")
        identification = identification_record.state if identification_record else None
        settings = (
            identification.resolved_data if isinstance(identification, VisionRAGRetrievalState) else BrewingSettings()
        )
        sources = identification.sources if isinstance(identification, VisionRAGRetrievalState) else {}
        identity = identification.visual_data if isinstance(identification, VisionRAGRetrievalState) else None
        return {
            "tea_name": (identity.tea_name or identity.tea_type)
            if identity is not None
            else self.config.default_tea_name,
            "temperature_c": (
                settings.temperature.celsius if settings.temperature is not None else self.config.default_temperature_c
            ),
            "duration_seconds": (
                settings.steep_duration.seconds
                if settings.steep_duration is not None
                else self.config.default_duration_seconds
            ),
            "sources": {
                "temperature": _json(sources["temperature"]) if "temperature" in sources else {"kind": "default"},
                "steep_duration": _json(sources["steep_duration"])
                if "steep_duration" in sources
                else {"kind": "default"},
            },
        }

    def _flow_context(self, session: _Session, flow_id: str, state: Any) -> dict[str, Any]:
        """Supply facts and actual assessments, never model judging instructions."""
        facts = _json(state)
        facts.pop("goal", None)
        facts.pop("completion_criteria", None)
        if flow_id == "heat_water" and state.observations:
            observation = state.observations[-1]
            reading = observation.parsed
            if isinstance(reading, _TemperatureObservation):
                reason = _temperature_assessment_issue(reading, session.display_unit)
                effective_unit = (
                    None
                    if reason in {"non_temperature_or_unrecognized_unit", "conflicting_units"}
                    else reading.unit or session.display_unit
                )
                target_celsius = self._resolved_settings(session)["temperature_c"]
                facts["assessment"] = {
                    "status": "not_assessed" if reason else "assessed",
                    "judgment": "unknown" if reason else observation.judgment,
                    "reason": reason or ("judge_unresolved" if observation.judgment == "unknown" else None),
                    "sampled_at_us": observation.timestamp_us,
                    "reading_value": reading.value,
                    "effective_unit": effective_unit,
                    "unit_source": "visible"
                    if reading.unit is not None
                    else "user_declared"
                    if effective_unit
                    else None,
                    "minimum_value": (
                        target_celsius * 9 / 5 + 32
                        if effective_unit == "fahrenheit"
                        else target_celsius
                        if effective_unit == "celsius"
                        else None
                    ),
                    "minimum_unit": effective_unit,
                }
        return facts

    def context_snapshot(self, participant_id: str) -> dict[str, Any]:
        """Expose entered steps, never turn future configuration into observed state."""
        session = self._sessions.get(participant_id)
        if session is None:
            return {"status": "idle", "active_flows": {}}
        if session.status == "idle":
            return {
                "status": "idle",
                "active_flows": {},
                "historical_previous_run": session.last_run,
                "last_interaction": session.last_interaction,
            }
        snapshot = {
            "run_id": session.run_id,
            "status": session.status,
            "current_step": self._step_id(session),
            "step_ready": session.ready,
            "advancement": self.config.advancement,
            "entered_step_instructions": {
                step_id: self.config.messages[step_id].format_map(self._resolved_settings(session))
                for step_id in _STEP_IDS
                if step_id in session.flows
            },
            "flow_outcomes": {flow_id: record.status for flow_id, record in session.flows.items()},
            "active_flows": {
                flow_id: {
                    **self._flow_context(session, flow_id, record.state),
                    "sampled_at_utc": datetime.fromtimestamp(record.state.updated_at_us / 1_000_000, UTC).isoformat(
                        timespec="seconds"
                    ),
                }
                for flow_id, record in session.flows.items()
                if record.state is not None and record.status == "running" and session.status == "running"
            },
            "completed_or_skipped_flows": {
                flow_id: {"outcome": record.status, "state": self._flow_context(session, flow_id, record.state)}
                for flow_id, record in session.flows.items()
                if record.state is not None and record.status != "running"
            },
            "instrument_unit": {"value": session.display_unit, "source": session.display_unit_source},
            "timer_start_source": session.timer_start_source,
            "issue": session.issue,
            "last_interaction": session.last_interaction,
            "historical_previous_run": session.last_run,
        }
        # Defaults become execution settings only after identification completes or
        # is explicitly skipped. Partial model values remain in the flow state.
        if "identify" in session.flows and session.flows["identify"].status in {"completed", "skipped"}:
            snapshot["resolved_settings"] = self._resolved_settings(session)
        return snapshot

    def _conversation_flow_context(self, session: _Session, flow_id: str, state: Any) -> dict[str, Any]:
        """Project current facts for QA; execution prompts and evidence stay local."""
        facts = {
            "status": session.flows[flow_id].status,
            "sampled_at_us": state.updated_at_us,
            "sampled_at_utc": datetime.fromtimestamp(state.updated_at_us / 1_000_000, UTC).isoformat(
                timespec="seconds"
            ),
        }
        if isinstance(state, VisionRAGRetrievalState):
            facts.update(
                phase=state.phase,
                visual_data=_json(state.visual_data),
                resolved_data=_json(state.resolved_data),
                sources={name: source.kind for name, source in state.sources.items()},
                issue=state.issue,
            )
        elif isinstance(state, VisualVerificationState):
            facts.update(
                waiting_reason=state.waiting_reason,
                confirmation={
                    "positives": state.positives_in_window,
                    "required": state.required_positives,
                },
            )
            if state.observations:
                observation = state.observations[-1]
                # A parsed reading replaces its raw JSON, rather than repeating
                # both representations or carrying previous-step observations.
                facts["latest_observation"] = {
                    "sampled_at_us": observation.timestamp_us,
                    "judgment": observation.judgment,
                    "reading": _json(observation.parsed)
                    if observation.parsed is not None
                    else observation.description[:600],
                }
            if flow_id == "heat_water":
                assessment = self._flow_context(session, flow_id, state).get("assessment")
                if assessment is not None:
                    facts["assessment"] = assessment
        else:
            # Timer deadlines and sample times let QA distinguish a current
            # timer from a remaining-time value spoken earlier in the dialogue.
            facts.update(
                duration_seconds=state.duration_seconds,
                started_at_us=state.started_at_us,
                deadline_us=state.deadline_us,
                remaining_seconds=state.remaining_seconds,
                start_source=session.timer_start_source,
            )
        return facts

    def _conversation_context(self, session: _Session) -> dict[str, Any]:
        """Keep conversation's live view separate from full runner/recording state.

        Completed steps contribute outcomes only. Their captions, retrieval
        passages, prompts and confirmation histories must not follow the user
        into later steps. Independently running flows still expose current facts.
        """
        snapshot = {
            "status": session.status,
            "active_flows": {},
            "last_interaction": session.last_interaction,
        }
        if session.last_run is not None:
            previous = session.last_run
            snapshot["historical_previous_run"] = {
                name: previous[name] for name in ("run_id", "status", "last_step") if name in previous
            }
        if session.status == "idle":
            return snapshot
        snapshot.update(
            run_id=session.run_id,
            current_step=self._step_id(session),
            step_ready=session.ready,
            advancement=self.config.advancement,
            flow_outcomes={flow_id: record.status for flow_id, record in session.flows.items()},
            instrument_unit={"value": session.display_unit, "source": session.display_unit_source},
            issue=session.issue,
        )
        current_step = self._step_id(session)
        if session.status == "running" and current_step in self.config.messages:
            snapshot["current_step_instruction"] = self.config.messages[current_step].format_map(
                self._resolved_settings(session)
            )
        snapshot["active_flows"] = {
            flow_id: self._conversation_flow_context(session, flow_id, record.state)
            for flow_id, record in session.flows.items()
            if record.state is not None and session.status == "running" and record.status == "running"
        }
        # Brewing values remain useful across steps; retrieved source text does
        # not. The complete provenance remains available in the run recording.
        if "identify" in session.flows and session.flows["identify"].status in {"completed", "skipped"}:
            snapshot["resolved_settings"] = self._resolved_settings(session)
            snapshot["resolved_settings"]["sources"] = {
                name: {"kind": source["kind"]} for name, source in snapshot["resolved_settings"]["sources"].items()
            }
        return snapshot

    async def _publish_context(self, session: _Session) -> None:
        """Replace the SDK SOP-status source; the conversation agent owns its dialogue."""
        if self._sessions.get(session.participant_id) is not session or not session.connected:
            return
        await self._context.update(
            session.participant_id,
            SOP_CONTEXT_SOURCE,
            ConversationContextUpdate(text=json.dumps(self._conversation_context(session), ensure_ascii=False)),
            mode="summary",
            timestamp_us=time.time_ns() // 1000,
        )

    async def _announce_entry(self, session: _Session, step_index: int, text: str) -> None:
        """Give user-caused guidance to the native reply; speak autonomous progress."""
        reservation = session.native_reply_entry
        if reservation is not None and reservation[0] == step_index:
            session.native_reply_entry = None
            if not reservation[1].done():
                reservation[1].set_result(text)
            return
        await self._notice(session, text)

    async def _reply_to_control(
        self, turn: AgentTurn, text: str, *, started: Callable[[], Awaitable[None]]
    ) -> DestinationResult:
        """Deliver native workflow facts once and retain the real spoken exchange."""
        async with self._responses.reply(
            turn.participant_id, request_id=turn.turn_id, timestamp_us=turn.timestamp_us, started=started
        ) as reply:
            await reply.send(text)
        if reply.delivered and not asyncio.current_task().cancelling():
            self._context.record_exchange(
                turn.participant_id,
                turn.query,
                text,
                timestamp_us=time.time_ns() // 1000,
                exchange_id=current_turn_context().exchange_id,
            )
        return DestinationResult("answer", text)

    async def _notice(self, session: _Session, text: str) -> None:
        """Publish native step instructions without involving conversation generation."""
        if self._sessions.get(session.participant_id) is session and session.connected:
            timestamp_us = time.time_ns() // 1000
            await self._responses.update(session.participant_id, text, timestamp_us=timestamp_us)
            await self._runtime.publish(
                GUIDANCE_NOTICE_TOPIC,
                GuidanceNotice(timestamp_us=timestamp_us, text=text),
                participant_id=session.participant_id,
            )

    async def _stop_run(self, session: _Session) -> None:
        """Drain owned work before replacing a run or releasing participant images."""
        if session.status == "running":
            session.status = "stopped"
        try:
            if session.procedure is not None and not session.procedure.done():
                if not session.procedure.cancelling():
                    session.procedure.cancel()
                await self._drain(session.procedure)
        finally:
            session.procedure = None
            await self._drain_flows(session)

    @staticmethod
    async def _drain(task: asyncio.Future[Any]) -> None:
        """Wait for child cleanup while preserving cancellation directed at this owner."""
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError:
            owner = asyncio.current_task()
            if owner is not None and owner.cancelling():
                # Cleanup must finish even when the owner receives cancellation.
                while not task.done():
                    try:
                        await asyncio.shield(task)
                    except asyncio.CancelledError:
                        continue
                raise
            if not task.cancelled():
                raise

    @staticmethod
    def _step_id(session: _Session) -> str | None:
        return _STEP_IDS[session.step_index] if 0 <= session.step_index < len(_STEP_IDS) else None

    def _run_summary(self, session: _Session) -> dict[str, Any]:
        """Keep the prior run explicitly historical without retaining every frame twice."""
        return {
            "run_id": session.run_id,
            "status": session.status,
            "settings": self._resolved_settings(session)
            if "identify" in session.flows and session.flows["identify"].status in {"completed", "skipped"}
            else {},
            "last_step": self._step_id(session),
        }


__all__ = ["SOPAgent"]
