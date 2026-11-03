# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Replay control/Q&A cases through the real runner, SDK router and Conversation."""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from pathlib import Path
from types import SimpleNamespace

import yaml
from tea_making_worker.application.application_config import load_config
from tea_making_worker.application.tea_events import USER_QUERY_TOPIC
from tea_making_worker.application.tea_interaction import _TeaConversationLanguage, _TeaInteraction
from tea_making_worker.application.tea_sop_agent import SOP_CONTEXT_SOURCE, SOPAgent
from xr_ai_conversation import ContextManager, Conversation
from xr_ai_hub import FrameUnavailable
from xr_ai_models import load_models_config, make_decision, make_llm
from xr_ai_routing import AgentRouter, AgentTurn, ParticipantAgentFactory, RoutingAid
from xr_ai_runtime import AgentRuntime
from xr_ai_tools.rag import RetrieveResult
from xr_ai_voice import VOICE_OUTPUT_TOPIC

_SAMPLE = Path(__file__).resolve().parents[1]
_APPLIED_CONTROLS = {
    "workflow_start_new_run": "start",
    "workflow_stop_applied": "stop",
    "workflow_restart_new_run": "restart",
    "advanced_confirmed_step": "next",
    "requested_step_skipped": "skip",
}


class _Decisions:
    """Keep actual bounded-choice requests/results, including routing and authorization."""

    def __init__(self, service):
        self.service = service
        self.calls = []

    async def decide(self, state, questions, **kwargs):
        started = time.perf_counter()
        result = await self.service.decide(state, questions, **kwargs)
        self.calls.append(
            {
                "state": state,
                "questions": {
                    key: {"instructions": question.instructions, "criteria": dict(question.criteria)}
                    for key, question in questions.items()
                },
                "answers": {key: answer.choice for key, answer in result.answers.items()},
                "probabilities": {key: dict(answer.probabilities) for key, answer in result.answers.items()},
                "duration_ms": (time.perf_counter() - started) * 1000,
            }
        )
        return result


async def main():
    """Use production composition; omit camera input rather than fabricating visual evidence."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, default=_SAMPLE / "eval/cases.yaml")
    parser.add_argument("--output", type=Path)
    arguments = parser.parse_args()
    cases = yaml.safe_load(arguments.cases.read_text())
    config = load_config(_SAMPLE / "yaml/tea_making_worker.yaml")
    models = load_models_config(config.models_config)
    llm, service = make_llm(models, "llm"), make_decision(models, "decision")
    decisions = _Decisions(service)
    conversation_requests = []

    async def record_conversation_stream(messages):
        """Observe actual SDK-built messages without changing conversation behavior."""
        conversation_requests.append(messages)
        stream = llm.stream_events(messages)
        try:
            async for event in stream:
                yield event
        finally:
            await stream.aclose()

    runtime = AgentRuntime()
    context = ContextManager(
        llm,
        summary_context_topics=(SOP_CONTEXT_SOURCE,),
        dialogue_budget_bytes=config.context_budget_bytes,
        topic_budget_bytes=config.sop_context_budget_bytes,
        compaction_input_budget_bytes=config.compaction_input_budget_bytes,
    )

    async def no_camera(_request):
        raise FrameUnavailable("Routing evaluation supplies no camera image.")

    async def no_passages(_request):
        return RetrieveResult(results=[])

    async def control_output(_turn, _route, _text):
        """Discard router feedback; destinations publish replies to the eval runtime."""

    current_sop = None

    async def create_interaction(participant_id):
        nonlocal current_sop
        sop = SOPAgent(
            participant_id=participant_id,
            config=config.sop,
            llm=llm,
            decisions=decisions,
            frames=SimpleNamespace(execute=no_camera),
            image_query=SimpleNamespace(),
            rag=SimpleNamespace(retrieve=SimpleNamespace(execute=no_passages)),
            context=context,
            runtime=runtime,
        )
        try:
            await sop.initialize()
        except BaseException:
            await sop.close()
            raise
        current_sop = sop
        return _TeaInteraction(sop, conversation, decisions)

    runtime.register("sop-conversation-context", context.subscriber())
    conversation = Conversation(
        _TeaConversationLanguage(SimpleNamespace(stream_events=record_conversation_stream)),
        context=context,
        system_prompt=config.conversation_system_prompt,
        instructions=config.sop.conversation_instructions,
        routing=RoutingAid("conversation", config.sop.conversation_description),
        runtime=runtime,
        output_topic=VOICE_OUTPUT_TOPIC,
    )
    router = AgentRouter(
        {"tea": ParticipantAgentFactory(create=create_interaction, close=_TeaInteraction.close)},
        decisions,
        default_destination="tea",
        query_topic=USER_QUERY_TOPIC,
        output_topic=VOICE_OUTPUT_TOPIC,
        output=control_output,
        cleanup_participant=context.clear,
    )
    runtime.register("routing", router.runtime_subscriber())
    rows = []
    try:
        async with runtime:
            try:
                for index, case in enumerate(cases):
                    participant = f"eval-{index}"
                    current_sop = None
                    try:
                        setup = case.get("setup_requests", [])
                        for setup_index, query in enumerate(setup):
                            await router.handle(AgentTurn(participant, f"setup-{index}-{setup_index}", query))
                        setup_status = current_sop.context_snapshot()["status"] if current_sop is not None else "idle"
                        first_call = len(decisions.calls)
                        first_answer_request = len(conversation_requests)
                        started = time.perf_counter()
                        turn_id = f"case-{index}"
                        result = await router.handle(AgentTurn(participant, turn_id, case["query"]))
                        assert current_sop is not None
                        snapshot = current_sop.context_snapshot()
                        interaction = snapshot.get("last_interaction")
                        executed_control = None
                        if interaction and interaction["turn_id"] == turn_id:
                            executed_control = _APPLIED_CONTROLS.get(interaction["outcome"])
                        answered = len(conversation_requests) > first_answer_request
                        destination = (
                            "mixed" if answered and executed_control else
                            "conversation" if answered else "workflow" if result.text else None
                        )
                        passed = (
                            (not setup or setup_status == "running")
                            and bool(result.text)
                            and destination == case["expected_destination"]
                            and executed_control == case.get("expected_control")
                        )
                        row = {
                            "case": case["name"],
                            "query": case["query"],
                            "passed": passed,
                            "destination": destination,
                            "control": executed_control,
                            "response": result.text,
                            "setup_status": setup_status,
                            "duration_ms": (time.perf_counter() - started) * 1000,
                            "sop": snapshot,
                            "decisions": decisions.calls[first_call:],
                            "conversation_messages": [
                                {"role": message.role, "content": message.content}
                                for request in conversation_requests[first_answer_request:]
                                for message in request
                            ],
                        }
                        rows.append(row)
                        print(json.dumps(row, ensure_ascii=False))
                    finally:
                        await router.participant_left(participant)
            finally:
                await router.stop()
    finally:
        await conversation.close()
        await context.close()
        await llm.close()
        await service.close()
    if arguments.output:
        arguments.output.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
    if not all(row["passed"] for row in rows):
        raise SystemExit(1)


if __name__ == "__main__":
    asyncio.run(main())
