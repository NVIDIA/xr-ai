<!--
  SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
  SPDX-License-Identifier: Apache-2.0
-->

# Release migration

## Overview

Required changes when upgrading from `v0.4.0-beta` to the checked-out version.
`main` is unreleased. Apply the entries relevant to your application's SDK
usage, configuration, clients, and services.

## Changes since v0.4.0-beta

If upgrading from an older release, first apply
{doc}`migration-history/v0.3.0-beta-to-v0.4.0-beta`. Refer to
{doc}`migration-history` for earlier guides and apply them in release order.



### Commit process dependency locks

The launcher now starts Python projects with `uv run --locked`. Each launched
project needs a current `uv.lock`; startup fails if it is missing or stale.
Repository projects include their locks. For a downstream application, run
`uv lock --project <directory>` for its orchestrator, worker, and any private
service projects, and commit those files in the application repository.

Use `uv sync --locked` and `uv run --locked` for normal operation. After editing
dependency declarations, refresh affected locks with `uv lock --project
<directory>`, validate the change, and commit the updated locks. Refer to the
[dependency workflow](../guides/contributing-and-conventions.md#dependency-qualification).
