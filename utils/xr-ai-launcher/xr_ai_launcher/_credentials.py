# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Resolve credentials from the environment and the Hugging Face login."""
from __future__ import annotations

import os
import sys
import urllib.error
import urllib.request
from pathlib import Path

_HF_TOKEN_FILE = Path.home() / ".cache" / "huggingface" / "token"
_HF_WHOAMI_URL = "https://huggingface.co/api/whoami-v2"
_HF_CHECK_TIMEOUT_S = 5

_KNOWN: dict[str, tuple[str, str, str]] = {
    "HF_TOKEN": (
        "HuggingFace token",
        "https://huggingface.co/settings/tokens",
        "Without HF_TOKEN, Hub requests are rate-limited: large checkpoint "
        "downloads can stall indefinitely with no error output, and gated "
        "models fail to download.",
    ),
    "NGC_API_KEY": (
        "NGC API key",
        "https://ngc.nvidia.com/setup/api-key",
        "Some NGC-hosted models and containers require authentication to download.",
    ),
}


def _read_hf_token_file() -> str:
    """Read the default login only when the caller uses the default Hub scope."""
    if any(key in os.environ for key in ("HF_HOME", "HF_TOKEN_PATH", "HF_ENDPOINT", "XDG_CACHE_HOME")):
        return ""
    try:
        return _HF_TOKEN_FILE.read_text().strip()
    except OSError:
        return ""


def load_credentials() -> None:
    """Use the Hugging Face login when HF_TOKEN is missing from the environment."""
    if not os.environ.get("HF_TOKEN"):
        hf = _read_hf_token_file()
        if hf:
            os.environ["HF_TOKEN"] = hf


def _report_missing(name: str, *, required: bool) -> None:
    label, url, why = _KNOWN.get(name, (name, "", ""))
    message = "is required but not set." if required else "not set — continuing without it."
    print(f"\n[credentials] {label} {message}", file=sys.stderr)
    if why:
        print(f"  {why}", file=sys.stderr)
    if url:
        print(f"  Get one at {url}.", file=sys.stderr)
        print(f"  In the same Bash terminal, run: read -rsp '{name}: ' {name} && export {name}",
              file=sys.stderr)
    print("  See docs/source/getting_started/credentials.md.", file=sys.stderr)


def warn_if_missing(*names: str) -> None:
    """Warn about missing optional tokens without blocking startup."""
    if "HF_TOKEN" in names:
        load_credentials()
    for name in names:
        if not os.environ.get(name):
            _report_missing(name, required=False)


def _hf_offline() -> bool:
    """True when ``HF_HUB_OFFLINE`` is set.

    This is huggingface_hub's own switch for "make no Hub requests"
    (https://huggingface.co/docs/huggingface_hub/package_reference/environment_variables#hfhuboffline).
    Cached-model launches need no download, so we honor it and skip validation.
    """
    return os.environ.get("HF_HUB_OFFLINE", "").upper() in {"1", "ON", "YES", "TRUE"}


def _hf_token_status(token: str) -> str:
    """Ask the Hub about *token*: ``"valid"``, ``"rejected"`` (HTTP 401) or ``"unknown"``.

    Timeouts, network errors and other HTTP errors are ``"unknown"``: the
    check is inconclusive and startup continues, so Hub outages never block
    launches whose checkpoints are already cached.
    """
    request = urllib.request.Request(
        _HF_WHOAMI_URL, headers={"Authorization": f"Bearer {token}"},
    )
    try:
        with urllib.request.urlopen(request, timeout=_HF_CHECK_TIMEOUT_S):
            return "valid"
    except urllib.error.HTTPError as exc:
        return "rejected" if exc.code == 401 else "unknown"
    except (urllib.error.URLError, OSError, ValueError):
        return "unknown"


def _reject_invalid_hf_token() -> None:
    """Report rejected tokens and check whether an existing login can help."""
    # A token for a custom endpoint must not be sent to huggingface.co.
    if _hf_offline() or os.environ.get("HF_ENDPOINT"):
        return
    token = os.environ["HF_TOKEN"]
    if _hf_token_status(token) != "rejected":
        return
    label, url, _ = _KNOWN["HF_TOKEN"]
    login_token = _read_hf_token_file()
    source = (str(_HF_TOKEN_FILE) if token == login_token
              else "the HF_TOKEN environment variable (check your shell profile)")
    print(f"\n[credentials] {label} is set but the Hugging Face Hub rejected it (HTTP 401).",
          file=sys.stderr)
    print(f"  It came from {source}; it is likely revoked or expired. "
          "Downloads would silently run unauthenticated.", file=sys.stderr)
    status = _hf_token_status(login_token) if login_token and login_token != token else None
    if status == "rejected":
        print(f"  The token in {_HF_TOKEN_FILE} is rejected too. Create a new token at {url}.",
              file=sys.stderr)
    elif status == "valid":
        print(f"  The token in {_HF_TOKEN_FILE} is valid, but the environment variable takes "
              "priority. Unset or update HF_TOKEN to use it.", file=sys.stderr)
    elif status == "unknown":
        print(f"  Could not check the token in {_HF_TOKEN_FILE}, so its validity is unknown.",
              file=sys.stderr)
    else:
        print(f"  Create a new token at {url}, then update it.", file=sys.stderr)
    print("  See docs/source/getting_started/credentials.md.", file=sys.stderr)
    sys.exit(2)


def require_credentials(*names: str, allow_missing: bool = False) -> None:
    """
    Exit non-zero unless each named token is available; NEVER prompts.

    *allow_missing* downgrades to ``warn_if_missing`` behavior.
    """
    if allow_missing:
        warn_if_missing(*names)
        return
    if "HF_TOKEN" in names:
        load_credentials()
    missing = [name for name in names if not os.environ.get(name)]
    if not missing:
        if "HF_TOKEN" in names:
            _reject_invalid_hf_token()
        return
    for name in missing:
        _report_missing(name, required=True)
    sys.exit(2)
