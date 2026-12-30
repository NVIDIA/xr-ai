# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Local-first Hugging Face downloads for host model services."""

from __future__ import annotations

import os
from pathlib import Path, PurePosixPath


def _require_hf_download(model: str) -> None:
    """Called only when the service must fetch missing Hub artifacts."""
    from huggingface_hub import get_token

    if get_token():
        return
    # Service-specific HF_HOME directories can hide the user's existing login.
    try:
        token = (Path.home() / ".cache/huggingface/token").read_text().strip()
    except OSError:
        token = ""
    if not token:
        raise RuntimeError(
            f"{model} is not cached. Export HF_TOKEN before downloading it. "
            "See docs/source/getting_started/credentials.md."
        )
    os.environ["HF_TOKEN"] = token


def _cached_nemo_checkpoint(model_name: str, revision: str | None = None) -> str | None:
    """Return the cached ``.nemo`` checkpoint of a Hub model, or ``None``.

    Only a Hub cache miss requires download credentials. With ``HF_HUB_OFFLINE`` set, an uncached
    checkpoint fails here with the model and revision instead of inside NeMo.
    """
    if "/" not in model_name or Path(model_name).exists():
        return None  # NGC catalog name, resolved by NeMo
    from huggingface_hub import constants, try_to_load_from_cache
    from huggingface_hub.utils import HFValidationError

    # NeMo's Hub loader uses the same file name. hf_hub_download is avoided
    # because even with local_files_only it can build request headers, which
    # some Hub releases resolve over the network.
    filename = PurePosixPath(model_name).name + ".nemo"
    try:
        path = try_to_load_from_cache(
            repo_id=model_name, filename=filename, revision=revision
        )
    except HFValidationError:
        return None  # not a Hub repository ID
    if isinstance(path, str):
        return path
    if constants.HF_HUB_OFFLINE:
        raise RuntimeError(
            f"{model_name} (revision {revision or 'main'}, file {filename}) "
            f"is not cached under {constants.HF_HUB_CACHE}, and "
            "HF_HUB_OFFLINE is set. Start once with network access to "
            "download it, or unset HF_HUB_OFFLINE."
        )
    _require_hf_download(model_name)
    return None
