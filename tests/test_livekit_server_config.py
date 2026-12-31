# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Standalone LiveKit service configuration uses packaged defaults."""

import pytest
from livekit_server.config import load_server_config


def test_livekit_override_inherits_packaged_tls_and_ports(tmp_path):
    config = tmp_path / "livekit.yaml"
    config.write_text("https_host: 0.0.0.0\n")

    settings = load_server_config(config)

    assert settings.https_host == "0.0.0.0"
    assert settings.development_tls is True
    assert settings.https_port == 7883
    assert settings.lk_port_ws == 7880
    assert settings.room_name == "xr-room"


def test_livekit_credentials_and_tls_paths_resolve_from_config(tmp_path, monkeypatch):
    config_dir = tmp_path / "deployment"
    config_dir.mkdir()
    credentials = config_dir / "private.yaml"
    credentials.touch(mode=0o600)
    credentials.write_text("api_key: custom-key\napi_secret: pretend-test-secret-with-enough-characters\n")
    config = config_dir / "livekit.yaml"
    config.write_text(
        "development_tls: false\ncert_file: cert.pem\nkey_file: key.pem\ncredentials_file: private.yaml\n",
    )
    monkeypatch.chdir(tmp_path)

    settings = load_server_config(config)

    assert settings.api_key == "custom-key"
    assert settings.cert_file == str(config_dir / "cert.pem")
    assert settings.key_file == str(config_dir / "key.pem")


@pytest.mark.parametrize("contents", ["https_prt: 7883\n", "https_port: [\n"])
def test_livekit_rejects_invalid_override(tmp_path, contents):
    config = tmp_path / "livekit.yaml"
    config.write_text(contents)

    with pytest.raises(ValueError, match="livekit.yaml"):
        load_server_config(config)
