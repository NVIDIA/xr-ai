# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Prepare development TLS files before starting a sample."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

from . import ensure_development_certificates, normalize_extra_sans


def prepare_for_hub(config_path: Path) -> tuple[str, str, str] | None:
    """Prepare the shared files if the hub will use development HTTPS."""
    try:
        with config_path.open(encoding="utf-8") as file:
            config = yaml.safe_load(file)
    except UnicodeDecodeError as exc:
        raise ValueError(f"{config_path}: configuration must be UTF-8 encoded") from exc
    except yaml.YAMLError as exc:
        raise ValueError(f"{config_path}: invalid YAML") from exc
    if config is None:
        return None
    if not isinstance(config, dict):
        raise ValueError(f"{config_path}: top-level configuration must be a YAML mapping")
    if not config.get("enable_web_server", False) or not config.get("web_server_tls", True):
        return None
    if config.get("cert_file") and config.get("key_file"):
        return None
    return ensure_development_certificates(normalize_extra_sans(config.get("web_server_extra_sans")))


def run() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="DeviceIOHub YAML")
    args = parser.parse_args()
    try:
        result = prepare_for_hub(args.config)
    except KeyboardInterrupt:
        parser.exit(130)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")
    if result is not None:
        print(json.dumps(result))


if __name__ == "__main__":
    run()
