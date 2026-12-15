# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Choice-only observation policy for the bundled tea recipe."""

from pathlib import Path

from xr_ai_models import DecisionQuestion, ModelsConfig

_WATER_CONFIRMATION = DecisionQuestion(
    "Judge the fresh caption for water inside the physical target kettle or pot in direct view. "
    "The contents of a depiction do not establish the contents of the physical vessel.",
    {
        "positive": "A visible liquid surface or level establishes water inside the physical target vessel.",
        "negative": "A clear direct view of the physical target vessel's interior establishes that it is empty or dry.",
        "unknown": "A direct view of the physical target vessel or its contents is not established, "
        "including when the vessel is only depicted.",
    },
)


def _sample_decision_questions(
    workflow_path: Path,
    models_path: Path,
    models: ModelsConfig,
) -> dict[str, DecisionQuestion]:
    recipe = workflow_path.resolve()
    bundled = Path(__file__).resolve().parents[2] / "yaml" / "workflow.yaml"
    if bundled.is_file():
        if recipe != bundled:
            return {}
    else:
        # The worker wheel is separate from the recipe shipped by the sample launcher.
        sample_dir = recipe.parent.parent
        if (
            sample_dir.name != "tea-making-sample"
            or recipe != sample_dir / "yaml" / "workflow.yaml"
            or not (sample_dir / "main.py").is_file()
        ):
            return {}
    if "decision" not in models.entries and models_path.resolve() != recipe.with_name("models.local.json"):
        return {}
    return {"fill_water": _WATER_CONFIRMATION}
