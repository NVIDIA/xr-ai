#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

# Ordinary project edits do not refresh the historical inventory. Compare all
# snapshot inputs with the base, including a policy moved from the checkout root.
base=${1:-HEAD}
policy=dependency-manifest/qualification.toml
# Validate even when the snapshot is byte-for-byte unchanged.
uv run --no-project --python '>=3.11' python - "$policy" <<'PY'
import sys
import tomllib
from datetime import datetime, timezone

with open(sys.argv[1], "rb") as stream:
    policy = tomllib.load(stream)
now = datetime.now(timezone.utc)
overrides = policy.get("exclude-newer-package", {})
if not isinstance(overrides, dict):
    sys.exit("exclude-newer-package must be a table")
cutoffs = {"exclude-newer": policy.get("exclude-newer")}
cutoffs.update({f"exclude-newer-package.{key}": value for key, value in overrides.items()})
for key, value in cutoffs.items():
    try:
        cutoff = datetime.fromisoformat(value)
    except (TypeError, ValueError):
        sys.exit(f"{key} must be a valid timestamp")
    if cutoff.tzinfo is None:
        sys.exit(f"{key} must include a timezone")
    if cutoff > now:
        sys.exit(f"{key} is in the future")
PY

previous=$policy
if ! git cat-file -e "$base:$policy" 2>/dev/null; then
    previous=uv.toml
fi
if git diff --quiet "$base" -- dependency-manifest/{pyproject.toml,uv.lock} &&
    git show "$base:$previous" | cmp -s - "$policy"; then
    echo "Python qualification snapshot unchanged."
    exit 0
fi

# A refresh must reproduce the complete manifest and lock, including hashes.
exec uv run --script .github/scripts/generate_dependency_manifest.py --check
