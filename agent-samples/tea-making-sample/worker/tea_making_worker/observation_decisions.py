# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Choice-only observation policy for tea workflow steps."""

from xr_ai_models import DecisionQuestion, DecisionService, ModelsConfig, make_decision

from .spec import Workflow

_CLEF_STEP_IDS = ("fill_water", "start_steeping")
_OBSERVATION_OUTCOMES = {
    "positive": "The caption establishes the step's configured observation requirement.",
    "negative": "The caption clearly contradicts the step's configured observation requirement.",
    "unknown": "The caption does not establish whether the step's configured observation requirement is met.",
}


def _sample_decision_questions(workflow: Workflow) -> dict[str, DecisionQuestion]:
    questions = {}
    for step_id in _CLEF_STEP_IDS:
        if step_id not in workflow.steps:
            continue
        prompt = workflow.step(step_id).agent.prompt
        if not prompt:
            raise ValueError(f"workflow step {step_id!r} requires an agent.prompt for its Clef decision")
        questions[step_id] = DecisionQuestion(prompt, _OBSERVATION_OUTCOMES)
    return questions


def _make_observation_decisions(workflow: Workflow, models: ModelsConfig) -> DecisionService | None:
    steps = [step_id for step_id in _CLEF_STEP_IDS if step_id in workflow.steps]
    if not steps:
        return None
    if "decision" not in models.entries:
        raise ValueError(f"workflow step(s) {', '.join(steps)} require a Clef model entry named 'decision'")
    return make_decision(models, "decision")
