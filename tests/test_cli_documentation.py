# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for static sample command discovery."""

from __future__ import annotations

from pathlib import Path
from runpy import run_path

import pytest

_ROOT = Path(__file__).resolve().parents[1]
_CLI_REFERENCE = run_path(str(_ROOT / "docs" / "source" / "_cli_reference.py"))
_extract_arguments = _CLI_REFERENCE["_extract_arguments"]
load_cli_catalog = _CLI_REFERENCE["load_cli_catalog"]


def test_sample_command_catalog_matches_top_level_projects() -> None:
    samples = _ROOT / "agent-samples"
    projects = [
        manifest.parent.relative_to(samples).as_posix()
        for pattern in ("*/pyproject.toml", "*/model-servers/pyproject.toml")
        for manifest in samples.glob(pattern)
        if (manifest.parent / "main.py").is_file()
    ]
    commands = load_cli_catalog(_ROOT)
    assert sorted(command.program for command in commands) == sorted(projects)

    for command in commands:
        name = Path(command.program)
        assert command.project_dir == Path("agent-samples") / name
        if name.name == "model-servers":
            expected = {"--gpu-profile"}
        else:
            expected = {"--session-recording", "--hub-config", "--health-port"}
            if name.name in {"lab-instrument-monitoring", "tea-making-sample"}:
                expected.add("--expose-web-events")
            if name.name == "procedure-capture-guide":
                expected.update({"--mode", "guide_path", "--output-root"})
        assert {flag for argument in command.arguments for flag in argument.flags} == expected, name


def test_catalog_builds_source_invocation() -> None:
    commands = {command.program: command for command in load_cli_catalog(_ROOT)}

    assert commands["simple-vlm-example/model-servers"].invocation == (
        "uv run --locked python main.py [--gpu-profile NAME]"
    )


def test_formatter_handles_positionals_and_nargs(tmp_path: Path) -> None:
    module = tmp_path / "main.py"
    module.write_text(
        '''
parser.add_argument("query", help="Required query.")
parser.add_argument("output", nargs="?", help="Optional output.")
parser.add_argument("items", nargs="*", help="Optional items.")
parser.add_argument("paths", nargs="+", metavar="PATH", help="One or more paths.")
parser.add_argument("pair", nargs=2, metavar="VALUE", help="A pair.")
parser.add_argument("--tag", nargs="+", choices=("a", "b"), help="Tags.")
''',
        encoding="utf-8",
    )

    arguments = {argument.flags[0]: argument for argument in _extract_arguments(module)}

    assert (arguments["query"].label, arguments["query"].usage) == ("query", "query")
    assert (arguments["output"].label, arguments["output"].usage) == (
        "output",
        "[output]",
    )
    assert (arguments["items"].label, arguments["items"].usage) == (
        "items",
        "[items ...]",
    )
    assert (arguments["paths"].label, arguments["paths"].usage) == (
        "PATH",
        "PATH [PATH ...]",
    )
    assert (arguments["pair"].label, arguments["pair"].usage) == (
        "VALUE",
        "VALUE VALUE",
    )
    assert (arguments["--tag"].label, arguments["--tag"].usage) == (
        "--tag {a,b} [{a,b} ...]",
        "[--tag {a,b} [{a,b} ...]]",
    )


def test_formatter_handles_all_no_value_actions(tmp_path: Path) -> None:
    module = tmp_path / "main.py"
    actions = (
        "append_const",
        "count",
        "help",
        "store_const",
        "store_false",
        "store_true",
        "version",
    )
    module.write_text(
        "\n".join(
            f'parser.add_argument("--{action}", action="{action}", help="{action}.")'
            for action in actions
        ),
        encoding="utf-8",
    )

    arguments = _extract_arguments(module)

    assert [argument.label for argument in arguments] == [
        f"--{action}" for action in actions
    ]
    assert [argument.usage for argument in arguments] == [
        f"[--{action}]" for action in actions
    ]


@pytest.mark.parametrize(
    ("declaration", "message"),
    [
        ('"--mode", action="custom", help="Mode."', "unsupported action"),
        ('"--value", nargs="...", help="Value."', "unsupported nargs"),
        (
            '"--version", action="version", nargs="?", help="Version."',
            "no-value action cannot use",
        ),
    ],
)
def test_formatter_rejects_unrepresentable_declarations(
    tmp_path: Path,
    declaration: str,
    message: str,
) -> None:
    module = tmp_path / "main.py"
    module.write_text(f"parser.add_argument({declaration})\n", encoding="utf-8")

    with pytest.raises(ValueError, match=message):
        _extract_arguments(module)
