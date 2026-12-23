# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Prepare the inline application environment before importing GPU libraries."""

import os
import sys
from pathlib import Path


def prepare_inline_environment() -> None:
    """Restart the CLI with the venv's cuDNN ahead of conflicting host copies."""
    paths = os.environ.get("LD_LIBRARY_PATH", "").split(os.pathsep)
    keep = [path for path in paths if not path or not any(Path(path).glob("libcudnn.so*"))]
    if keep != paths:
        # The dynamic linker reads its search path at process startup.
        env = os.environ.copy()
        if keep:
            env["LD_LIBRARY_PATH"] = os.pathsep.join(keep)
        else:
            env.pop("LD_LIBRARY_PATH")
        os.execve(sys.executable, [sys.executable, *sys.orig_argv[1:]], env)
