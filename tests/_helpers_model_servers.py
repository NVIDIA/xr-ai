# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Discover the bundled sample model-server profiles."""
from pathlib import Path


def profile_names(base: Path) -> list[str]:
    """List the profile stems in a sample's model-server project."""
    names = sorted(path.stem for path in (base / "yaml").glob("*.yaml"))
    assert names, f"No GPU profiles found in {base / 'yaml'}"
    return names
