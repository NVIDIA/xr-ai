<!--
  SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
  SPDX-License-Identifier: Apache-2.0
-->

# Contributing and conventions

## Overview

Repository contracts for changes to shared code, dependencies, documentation,
and release guidance. Application-owned projects under `apps/` are outside the
repository contribution tooling described here.

## Repository contracts

Refer to the root
[`CONTRIBUTING.md`](https://github.com/NVIDIA/xr-ai/blob/main/CONTRIBUTING.md)
for setup, testing, pull requests, and DCO sign-off. Refer to
[`AGENTS.md`](https://github.com/NVIDIA/xr-ai/blob/main/AGENTS.md) for the
architecture and change constraints used by humans and coding agents. Refer to
{doc}`Documentation style <documentation-style>` for requirements governing
customer-facing Markdown and reStructuredText. Refer to
{doc}`Python code style <python-code-style>` for public API, exception handling,
and module layout conventions, including `Raises:` exclusions for caller
mistakes. Refer to
[`DEPENDENCIES.md`](https://github.com/NVIDIA/xr-ai/blob/main/DEPENDENCIES.md)
for the package dependency map.

For a Python change:

```bash
uv sync --locked --project <affected-project>
uv run --locked --project tests pytest <affected-test-files>
uv tool run ruff check <changed-python-files>
```

## Change contract

New public names and wider exported contracts need a concrete consumer and
maintainer agreement. Default new helpers to private.

After changing or removing a name, path, flag, port, default, or behavior,
search `docs/source/`, READMEs, configuration and YAML comments, docstrings,
port tables, `skills/`, `.github/workflows/`, and `sonar-project.properties`.
Update affected references in the same PR.

Public Python references are generated from each enrolled module's literal
`__all__`, declarations, annotations, defaults, and docstrings. An API-only
change therefore updates the code, its co-located documentation, and tests; the
strict documentation build rejects unresolved or undocumented exports. Update
a narrative page when concepts, workflows, operations, or architecture change,
and add a migration entry for a breaking change to released behavior. Refer to
{ref}`migration-release-rollover` for the migration guide's release scope.

Ruff enforces exception-handling rules (`BLE001`, `S110`, `S112`, `B904`) on
all new code. Violations that predate the rules are grandfathered in the
generated `ruff-baseline.toml`, which records the exact count per file and rule
and can only shrink. When a change fixes violations, run
`uv run --script .github/scripts/ruff_baseline.py --write` and commit the
lowered entries. Running the script without `--write` checks that the baseline
matches the code and prints how much of the repository each rule covers; the
pre-commit hook runs that check when Python files change. To keep
a deliberate broad catch in new code, add an inline `# noqa: BLE001` comment with
the reason.

(repository-documentation)=
## Repository documentation

`docs/source/` is the canonical home for user-facing concepts, architecture,
workflows, operations, troubleshooting, and reference material. Do not
duplicate that content in a README. A README is a concise repository entry
point: state what the directory contains, link to the canonical documentation,
and keep only the minimum local information needed before following that link.
A top-level sample README under `agent-samples/` additionally keeps the exact
commands needed to start that sample. State the sample directory as the
working directory and write every command relative to it, including commands
that invoke a nested project such as `model-servers` from an agent sample. It
also includes a compact configuration entry point: name the sample-owned YAML
or JSON files, describe the common settings they own, and show one
representative edit. Put exhaustive field descriptions, precedence, path
resolution, architecture, behavior, artifact contracts, extension
instructions, and eval methodology in the sample's `docs/source/` guide.
Nested READMEs may contain only artifact-local instructions that are not
useful in the published documentation.

When documentation exists in both locations, consolidate it into
`docs/source/` and replace the README copy with a link. When moving README
content, preserve any still-valid operational detail in the destination page;
do not delete unique guidance merely to shorten the README. Package API details
remain in declarations and co-located docstrings and are rendered into the
generated Python reference rather than repeated in either narrative location.

The user-facing command catalog is generated from top-level sample
`[project.scripts]` entries and literal `argparse` declarations. Keep option
descriptions in `help=` and do not repeat flag tables in narrative pages.

Sample configuration examples live in checked-in YAML and JSON files, with
field-level guidance in adjacent YAML comments. The
generated catalog enrolls files under a top-level sample's `yaml/` tree and
files beside a direct capability subproject, then renders them verbatim.
Narrative docs cover only
workflows, operational decisions, credentials, and process relationships.

## Project metadata

Application-owned projects under `apps/` are outside the repository sample and
contribution tooling described below. After a `pyproject.toml` change elsewhere,
run
`uv run --script .github/scripts/generate_dependency_map.py`. The pre-commit hook
normally regenerates the Python inventory in `DEPENDENCIES.md` automatically,
and CI rejects drift. Do not edit that generated section by hand. Regenerate the
affected project's committed `uv.lock` and include it in the change. New source files outside
`apps/` require an SPDX header; refer to {doc}`SPDX headers <spdx-headers>`.

(dependency-qualification)=
## Dependency qualification

Every repository-owned Python project commits its own `uv.lock`, including SDK
libraries, services, sample orchestrators and workers, and tests. Library
`pyproject.toml` declarations retain compatibility ranges for consumers; their
locks select development environments. Each process has an independent lock,
so incompatible model stacks can select different dependencies.

Run samples and tests with `uv run --locked` and install with `uv sync --locked`.
The launcher also uses `--locked --exact` for child processes, removing
unrecorded packages from their environments. Each child uses its project-local
`.venv`; inherited `UV_PROJECT_ENVIRONMENT` overrides do not redirect child
synchronization. These commands consume recorded versions without changing locks or admitting newly published packages.
They reject missing or stale locks. Pre-commit and CI check freshness across
all projects before publication:

```bash
uv run --script .github/scripts/check_project_locks.py
```

Repository projects pin Hatchling 1.32.4 as their build backend because runtime
locks do not constrain isolated build dependencies. Change and qualify those
build declarations explicitly when upgrading the backend.

Use uv 0.12.3 to generate and check project locks; CI pins that version. For
example, `uvx uv==0.12.3 lock --project <directory>` selects the recorded tool
without changing your global installation.

After changing dependencies, refresh each affected project lock and commit it
with the declaration changes:

```bash
uv lock --project <directory>
uv sync --locked --project <directory>
```

uv preserves compatible locked versions by default. Use `uv lock --project
<directory> --upgrade-package <package>` for a targeted update, or `--upgrade`
for an intentional refresh of the entire environment. Review the resolved
changes and validate the affected behavior. When changing a shared library's
dependencies, refresh the locks of its consuming projects as reported by the
freshness check. Do not narrow Python or platform declarations merely to produce
a lock: uv locks cover the project's full supported range.

The historical inventory's cutoff and exceptions live in
`dependency-manifest/qualification.toml`, outside uv's automatic configuration
discovery. Normal lock generation and launches do not inherit a cutoff. The
inventory generator passes that file explicitly when refreshing the historical
qualification snapshot. It is independent of the committed project environments.

Regenerate the aggregate manifest only for a repository qualification refresh or
a targeted security refresh, as described in `DEPENDENCIES.md`. Ordinary project
lock updates do not regenerate that snapshot. Application projects under `apps/`
manage and commit their own locks in their application repositories.

(dependency-api-compatibility)=
## Dependency API compatibility

This compatibility guidance applies to both repository and consumer code.
Dependency minimums must supply every API the code uses, including optional
SDK APIs. Standard-library calls must work on the minimum supported Python.
Verify API availability from the minimum version's API surface or by running
the affected tests with that version. Separately, validate dependency resolution
and the changed behavior using the project's lock or resolution workflow. A
newer resolved version does not prove the declared floor.

(pull-request-scope)=
## Pull request scope and descriptions

Keep one concern per NVIDIA/xr-ai pull request, ideally under 300 changed lines,
across all languages and docs. For a larger change, justify its size in the PR
description. Leave unrelated pre-existing defects to follow-ups. Confirm the
intended behavior with the user before expanding scope, and state it in the PR
description.

State the problem, resulting behavior, and whether the change is a refactor.
For validation, give reproducible commands, local or CI execution, results, and
relevant hardware or toolchain versions. State what was not run. A native build
or mocked test does not establish physical-device or GPU behavior. Keep these
claims current when scope changes; link CI runs when citing CI results.

(resource-lifecycle)=
## Resource lifecycle

These lifecycle practices apply to Python, Kotlin, Swift, and browser code in
both XR AI and consumer projects. One owner acquires, uses, and releases each
task, process, track, or native handle. Cleanup after replacement must check
identity before removing shared state. Synchronization covers acquisition,
use, and release whenever they share mutable state.

Make teardown exception-safe so a failed cleanup step does not skip remaining
owned resources. Unpublishing a native track does not by itself establish that
its capture resources are disposed. Await only completion events guaranteed by
the SDK contract, and bound waits so failure remains observable.

In Python, a timeout or cancellation of `asyncio.to_thread()` does not stop an
already running thread. Keep its resource ownership and serialization in force
until the underlying operation finishes; a timed-out await cannot authorize a
concurrent close or reuse. If the thread acquires a resource after its caller
is cancelled, the returned handle can be lost. Have the worker record ownership
or release the resource itself so cleanup does not depend on that return value.

Budget the full shutdown sequence, including drains and joins, within the
owning supervisor's deadline. The repository launcher's `_STOP_TIMEOUT` in
[`xr_ai_launcher/_stack.py`](https://github.com/NVIDIA/xr-ai/blob/main/utils/xr-ai-launcher/xr_ai_launcher/_stack.py)
allows 20 seconds before SIGKILL; sequential cleanup timeouts must fit that total.

(migration-release-rollover)=
## Migration entries and release rollover

{doc}`/reference/migrations` covers changes from the latest published release
to the checked-out version. Use a `Changes since <baseline tag>` heading and
state that `main` is unreleased. Add new entries at the top of that heading's
third-level entries, before `Earlier releases`. Link to the baseline release's
archived guide and {doc}`/reference/migration-history`; users skipping releases
apply earlier guides in release order.

A breaking change requires user or operator action to preserve existing
released behavior. Consider incompatible changes to APIs, CLI flags and exit
statuses, ports, default-stack contents, configuration keys and defaults, and
wire messages between separately deployed peers. Include required operator
actions such as stopping services with the old checkout before updating or
restarting a reused listener. Compatibility with a still-running older peer is
a real deployment case.

Before adding a migration entry or compatibility code for an old name, check the
baseline tag's code and configuration with `git show <baseline-tag>:<path>`. A
change confined to a feature first added since that tag belongs in its canonical
documentation and needs no migration entry unless it also affects a released
contract or requires action for a still-running older peer. Pre-merge PR
revisions never count as released behavior. Compatibility code is needed only
for released contracts or a supported independently deployed peer. Refer to
{doc}`documentation-style` for published URL fragments.

For each breaking change to released behavior, name who is affected, state the
required action, and include a before-and-after example when useful. Update the
entry when another change in the same development cycle supersedes it, so the
instructions lead directly from the baseline release to the final behavior.

Use this checklist for every release:

1. Prepare the guide on the branch being released. Compare its code with the
   previous release, consolidate superseded instructions, and include only
   changes shipped by this release. State the release version in the opening
   paragraph. Release branches can contain a different set of changes from
   `main`.
2. Preserve the completed guide under
   `docs/source/reference/migration-history/<from-tag>-to-<to-tag>.md`, with a
   title and introduction naming both releases. Copy from the branch being
   released and retain the upgrade instructions. Scope explicit labels to the
   archive and pin historical cross-references to the release's tagged
   documentation so current topics cannot change their meaning. Add the guide
   to the toctree in `docs/source/reference/migration-history.md`.
3. Publish the release tag and its versioned documentation. Verify that the
   archived guide is published, its historical links resolve, and
   `https://nvidia.github.io/xr-ai/<tag>/reference/migrations.html` contains the
   completed guide. Use a concrete tag in historical links; `latest` and `main`
   change over time.
4. After verifying publication, bring the completed archive and its index entry
   into `main`, then reconcile the current entries with the tag. Use
   `git merge-base <tag> main` to establish shared history and
   `git diff <tag> main -- docs/source/reference/migrations.md` to compare
   guides, then verify the corresponding code changes, including equivalent
   cherry-picks. Retire an entry only when the published tag covers its change
   and the archive retains its upgrade instructions. Keep main-only entries.
   Carry a release-branch entry into the current guide only when its code is
   also present on `main`. Update the baseline and archive link to the new
   release, state that `main` is unreleased, and mark the current guide empty
   only if no entries remain. Keep completed archives unchanged.
5. Preserve published URL fragments with compact forwarding links to the
   appropriate archived guide or canonical topic. Keep ongoing explanations in
   canonical documentation and update their incoming references before retiring
   the entry.

When porting changes to a release branch, apply dependent commits in ancestry
order. Compare each resulting patch with its source commit and inspect conflict
resolutions for unrelated edits or release-specific behavior lost in the port.
