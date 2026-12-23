# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Choice-only observation policy for tea workflow steps."""

from xr_ai_models import DecisionQuestion, DecisionService, ModelsConfig, make_decision

from .spec import Workflow

_OBSERVATION_OUTCOMES = {
    "positive": "The caption establishes the step's configured observation requirement.",
    "negative": "The caption clearly contradicts the step's configured observation requirement.",
    "unknown": "The caption does not establish whether the step's configured observation requirement is met.",
}

_TEMPERATURE_UNIT_QUESTION = DecisionQuestion(
    "Interpret only the literal visible instrument unit in the state. "
    "Accept a complete scale word or conventional Celsius or Fahrenheit scale mark. "
    "An unfinished word must not be expanded into a unit. "
    "Separate absence of a scale mark from visible unrelated or ambiguous unit text.",
    {
        "celsius": (
            "An explicit C, °C, ℃, or the complete word Celsius; an explicit C after a degree abbreviation also counts."
        ),
        "fahrenheit": (
            "An explicit F, °F, ℉, or the complete word Fahrenheit; "
            "an explicit F after a degree abbreviation also counts."
        ),
        "absent": "The text only shows an isolated degree sign or otherwise supplies no unit mark at all.",
        "unusable": (
            "The text shows an unrelated unit, an incomplete word, an ambiguous symbol, or an unresolved scale."
        ),
    },
)


def _sample_decision_questions(workflow: Workflow) -> dict[str, DecisionQuestion]:
    questions = {}
    for step in workflow.steps.values():
        if step.agent.mode != "clef":
            continue
        prompt = step.agent.prompt
        if not prompt:
            raise ValueError(f"workflow step {step.id!r} requires an agent.prompt for its Clef decision")
        questions[step.id] = DecisionQuestion(prompt, _OBSERVATION_OUTCOMES)
    return questions


def _make_observation_decisions(workflow: Workflow, models: ModelsConfig) -> DecisionService | None:
    steps = [step.id for step in workflow.steps.values() if step.agent.mode in {"clef", "temperature"}]
    if not steps:
        return None
    if "decision" not in models.entries:
        raise ValueError(f"workflow step(s) {', '.join(steps)} require a Clef model entry named 'decision'")
    return make_decision(models, "decision")
