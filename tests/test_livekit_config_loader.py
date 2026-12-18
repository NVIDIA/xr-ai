# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import sys
from pathlib import Path

import httpx
import pytest
import yaml
from device_io_hub._config_loader import load_config
from loguru import logger


def _reset_argv(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "argv", ["device_io_hub"])


def test_deployment_config_owns_paths_without_merging_sample_yaml(tmp_path, monkeypatch):
    from device_io_hub.transport.livekit.config import LiveKitConnectorConfig

    deployment = tmp_path / "deployment"
    deployment.mkdir()
    selected = deployment / "hub.yaml"
    selected.write_text("web_client_dir: assets\n"
                        "cert_file: tls/server.crt\nkey_file: tls/server.key\n"
                        "lk_internal_url: ws://127.0.0.1:9880\n"
                        "lk_token_url: https://auth.example/rooms/token\n")
    sample = tmp_path / "sample"
    sample.mkdir()
    default = sample / "device_io_hub.yaml"
    default.write_text("room_name: sample-room\nweb_server_port: 9999\n")
    monkeypatch.chdir(sample)
    monkeypatch.setattr(sys, "argv", ["device_io_hub", "--config", str(selected)])
    cfg = load_config()
    assert cfg.room_name == "xr-room"
    assert cfg.web_server_port == 8080
    assert cfg.web_client_dir == str(deployment / "assets")
    assert cfg.cert_file == str(deployment / "tls/server.crt")
    assert cfg.key_file == str(deployment / "tls/server.key")
    assert cfg.lk_internal_url == "ws://127.0.0.1:9880"
    assert default.read_text() == "room_name: sample-room\nweb_server_port: 9999\n"
    direct = LiveKitConnectorConfig(lk_internal_url="ws://127.0.0.1:9880")
    assert direct.lk_internal_url == cfg.lk_internal_url


@pytest.mark.parametrize(("field", "url", "valid"), [
    ("lk_internal_url", None, False),
    ("lk_internal_url", "https://livekit.example", False),
    ("lk_internal_url", "wss://:9443", False),
    ("lk_internal_url", "ws://livekit.example:port", False),
    ("lk_internal_url", "wss://livekit.example?token=x", False),
    ("lk_internal_url", "wss://livekit.example#fragment", False),
    ("lk_internal_url", "wss://livekit.example:0", False),
    ("lk_internal_url", "wss://livekit.example ", False),
    ("lk_internal_url", "wss://user:placeholder@livekit.example", False),
    ("lk_internal_url", "wss://livekit.example:9443/livekit", True),
    ("lk_token_url", "wss://issuer.example/token", False),
    ("lk_token_url", "http://issuer.example/token", False),
    ("lk_token_url", "https://issuer.example/token?secret=x", False),
    ("lk_token_url", "https://user:secret@issuer.example/token", False),
    ("lk_token_url", "http://[::1]:9000/token", True),
    ("lk_token_url", "https://issuer.example/service/room-token", True),
])
def test_config_validates_independent_livekit_urls(tmp_path, monkeypatch, field, url, valid):
    selected = tmp_path / "hub.yaml"
    selected.write_text(yaml.safe_dump({field: url}))
    monkeypatch.setattr(sys, "argv", ["device_io_hub", "--config", str(selected)])

    if valid:
        assert getattr(load_config(), field) == url
    else:
        with pytest.raises(ValueError, match=field):
            load_config()


def test_sample_binds_the_hub_backend_to_loopback(tmp_path, monkeypatch):
    path = tmp_path / "device_io_hub.yaml"
    path.write_text("web_server_host: 0.0.0.0\nweb_server_port: 8080\n")
    monkeypatch.setattr(sys, "argv", ["device_io_hub", "--config", str(path)])
    monkeypatch.setenv("_XR_AI_SAMPLE_HUB_WEB_PORT", "18080")
    config = load_config()
    assert (config.web_server_host, config.web_server_port) == ("127.0.0.1", 18080)


@pytest.mark.parametrize("port", [0, 65536, "8080", True])
def test_web_connection_config_rejects_invalid_cloudxr_port(port):
    from device_io_hub.transport.livekit.config import LiveKitConnectorConfig

    with pytest.raises(ValueError, match="web_client_cloudxr_port"):
        LiveKitConnectorConfig(web_client_cloudxr_port=port)


def test_stock_samples_use_the_shared_https_port():
    from urllib.parse import urlsplit

    root = Path(__file__).resolve().parents[1] / "agent-samples"
    samples = (
        "conversation-example", "lab-instrument-monitoring", "procedure-capture-guide",
        "simple-vlm-example", "tea-making-sample", "xr-render-demo",
    )
    configs = [root / name / "yaml/device_io_hub.yaml" for name in samples]
    for path in configs:
        data = yaml.safe_load(path.read_text())
        for key in ("web_client_livekit_url", "web_client_token_url"):
            assert urlsplit(data[key]).port == data["web_server_port"] == 8080, path
        if path.parent.parent.name == "xr-render-demo":
            assert data["web_client_cloudxr_port"] == 8080


def test_web_connection_config_accepts_plaintext_loopback_signaling():
    from device_io_hub.transport.livekit.config import LiveKitConnectorConfig

    cfg = LiveKitConnectorConfig(web_client_livekit_url="ws://127.0.0.1:7880")
    assert cfg.web_client_livekit_url == "ws://127.0.0.1:7880"


@pytest.mark.parametrize(("field", "url"), [
    ("web_client_livekit_url", "https://livekit.example"),
    ("web_client_livekit_url", "wss://{host}.example.com"),
    ("web_client_livekit_url", "wss://livekit.example/{host}"),
    ("web_client_livekit_url", "wss://{host}:7883/{extra}"),
    ("web_client_livekit_url", "wss://livekit.example/tenant?a=1"),
    ("web_client_livekit_url", "ws://{host}:7883"),
    ("web_client_livekit_url", "ws://livekit.example:7883"),
    ("web_client_token_url", "http://{host}:7883/token"),
    ("web_client_token_url", "http://livekit.example:7883/token"),
    ("web_client_token_url", "https://user:private@issuer.example/token"),
    ("web_client_token_url", "https://issuer.example/token#{host}"),
])
def test_web_connection_config_rejects_invalid_urls(tmp_path, monkeypatch, field, url):
    path = tmp_path / "device_io_hub.yaml"
    path.write_text(yaml.safe_dump({field: url}))
    monkeypatch.setattr(sys, "argv", ["device_io_hub", "--config", str(path)])

    with pytest.raises(ValueError, match=field):
        load_config()


def test_stock_webxr_browser_config_identifies_same_origin_signaling(tmp_path, monkeypatch):
    from device_io_hub.transport.livekit._web_server import _build_app
    from device_io_hub.transport.livekit.config import LiveKitConnectorConfig
    from fastapi.testclient import TestClient

    cfg = LiveKitConnectorConfig(web_client_dir=str(tmp_path), web_client_cloudxr_port=8080)
    monkeypatch.setenv("_XR_AI_SAMPLE_CLOUDXR_GATEWAY", "1")
    with TestClient(_build_app(cfg, None)) as client:
        assert client.get("/connection-config.json").json() == {"cloudXRPort": 8080, "cloudXRSameOrigin": True}


@pytest.mark.parametrize(("overrides", "expected"), [
    ({}, {}),
    ({"web_client_cloudxr_port": 8080}, {"cloudXRPort": 8080}),
    (
        {"web_client_livekit_url": "wss://{host}:7883/rtc-base"},
        {"liveKitURL": "wss://{host}:7883/rtc-base"},
    ),
    (
        {"web_client_token_url": "https://{host}:7883/deployment/token"},
        {"tokenURL": "https://{host}:7883/deployment/token"},
    ),
    (
        {"web_client_livekit_url": "wss://signaling.example:8443/tenant",
         "web_client_token_url": "https://issuer.example:9443/mint?room=team"},
        {"liveKitURL": "wss://signaling.example:8443/tenant",
         "tokenURL": "https://issuer.example:9443/mint?room=team"},
    ),
])
async def test_hub_serves_configured_web_endpoints_without_deriving_other_urls(overrides, expected, tmp_path):
    from device_io_hub.transport.livekit._web_server import _build_app
    from device_io_hub.transport.livekit.config import LiveKitConnectorConfig

    (tmp_path / "connection-config.json").write_text('{"stale": true}')
    cfg = LiveKitConnectorConfig(
        lk_internal_url="ws://127.0.0.1:7880",
        lk_token_url="http://127.0.0.1:7884/token",
        web_client_dir=str(tmp_path),
        **overrides,
    )
    app = _build_app(cfg, None)
    transport = httpx.ASGITransport(app=app, client=("192.0.2.5", 1111))
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(transport=transport, base_url="http://hub-internal:8080") as client:
            response = await client.get("/connection-config.json", headers={
                "Host": "[bad", "X-Forwarded-Proto": "https",
            })

    assert response.status_code == 200
    assert response.headers["cache-control"] == "no-store"
    assert response.json() == expected


@pytest.mark.parametrize("retired", ["lk_port_ws", "lk_port_tcp", "lk_port_udp",
                                     "lk_use_external_ip", "lk_skip_external_ip_validation"])
def test_hub_yaml_rejects_moved_livekit_server_settings(tmp_path, monkeypatch, retired):
    path = tmp_path / "device_io_hub.yaml"
    path.write_text(yaml.safe_dump({retired: 9000}))
    monkeypatch.setattr(sys, "argv", ["device_io_hub", "--config", str(path)])
    with pytest.raises(ValueError, match=f"{retired}.*livekit_server.yaml.*lk_internal_url"):
        load_config()


@pytest.mark.parametrize("selected", [False, True])
def test_selected_and_default_config_share_validation(tmp_path, monkeypatch, selected):
    monkeypatch.chdir(tmp_path)
    path = tmp_path / ("customer.yaml" if selected else "device_io_hub.yaml")
    path.write_text("return_audio_max_buffer_s: 0\n")
    monkeypatch.setattr(sys, "argv", ["device_io_hub", "--config", str(path)] if selected else ["device_io_hub"])
    with pytest.raises(ValueError, match="return_audio_max_buffer_s"):
        load_config()


@pytest.mark.parametrize(("field", "value"), [
    ("enable_token_server", True),
    ("enable_token_server", False),
    ("token_server_host", "localhost"),
    ("token_server_port", 8000),
    ("token_server_url", "wss://hub.example"),
    ("browser_dir", "./web"),
])
def test_retired_hub_token_server_settings_name_their_replacements(tmp_path, monkeypatch, field, value):
    path = tmp_path / "device_io_hub.yaml"
    path.write_text(yaml.safe_dump({field: value}))
    monkeypatch.setattr(sys, "argv", ["device_io_hub", "--config", str(path)])

    with pytest.raises(ValueError, match=f"{field}.*web_client_livekit_url.*web_client_token_url") as caught:
        load_config()

    assert str(path) in str(caught.value)


def test_hub_accepts_explicit_listener_addresses(tmp_path, monkeypatch):
    path = tmp_path / "device_io_hub.yaml"
    path.write_text("web_server_host: 0.0.0.0\n")
    monkeypatch.setattr(sys, "argv", ["device_io_hub", "--config", str(path)])

    assert load_config().web_server_host == "0.0.0.0"

    path.write_text("web_server_host: localhost\n")
    assert load_config().web_server_host == "localhost"


@pytest.mark.parametrize("value", [None, "", " "])
def test_yaml_rejects_empty_listener_hosts(tmp_path, monkeypatch, value):
    path = tmp_path / "device_io_hub.yaml"
    path.write_text(yaml.safe_dump({"web_server_host": value}))
    monkeypatch.setattr(sys, "argv", ["device_io_hub", "--config", str(path)])
    with pytest.raises(ValueError, match="web_server_host must be a non-empty host name or address") as caught:
        load_config()
    assert str(path) in str(caught.value)


@pytest.mark.parametrize("key", ["api_key", "api_secret"])
def test_hub_rejects_inline_livekit_signing_credentials(tmp_path, monkeypatch, key):
    path = tmp_path / "device_io_hub.yaml"
    path.write_text(yaml.safe_dump({key: "private-value"}))
    monkeypatch.setattr(sys, "argv", ["device_io_hub", "--config", str(path)])
    with pytest.raises(ValueError, match=f"{key}.*lk_token_url") as caught:
        load_config()
    assert str(path) in str(caught.value)
    assert "private-value" not in str(caught.value)


@pytest.mark.parametrize(
    "config_path",
    [Path("services/device-io-hub/device_io_hub.yaml")]
    + sorted(Path(__file__).resolve().parents[1].glob("agent-samples/*/yaml/device_io_hub.yaml")),
)
def test_shipped_hub_config_uses_local_issuer_without_credentials(monkeypatch, config_path):
    root = Path(__file__).resolve().parents[1]
    config_path = root / config_path
    data = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    assert "api_key" not in data and "api_secret" not in data
    monkeypatch.setattr(sys, "argv", ["device_io_hub", "--config", str(config_path)])

    config = load_config()

    assert config.lk_token_url == "http://127.0.0.1:7884/token"
    assert config.web_server_host == data.get("web_server_host", "0.0.0.0")


@pytest.fixture
def config_logs():
    messages = []
    sink = logger.add(messages.append, level="INFO")
    try:
        yield messages
    finally:
        logger.remove(sink)


@pytest.mark.parametrize(
    ("contents", "section", "unknown", "accepted", "secret_value"),
    [
        ("web_server_prt: port-secret\n", "top-level", "web_server_prt", "web_server_port", "port-secret"),
        ("api_secert: credential-secret\n", "top-level", "api_secert", "lk_token_url", "credential-secret"),
        ("video_recording:\n  enabld: enabled-secret\n", "video_recording", "enabld", "enabled", "enabled-secret"),
        ("video_recording:\n  bit_rate: bitrate-secret\n", "video_recording", "bit_rate", "bitrate", "bitrate-secret"),
    ],
)
def test_unknown_config_keys_warn_with_source_and_accepted_keys(
    tmp_path, monkeypatch, config_logs, contents, section, unknown, accepted, secret_value
) -> None:
    config_path = tmp_path / "custom_hub.yaml"
    config_path.write_text(contents + "web_server_port: 8123\n", encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["device_io_hub", "--config", str(config_path)])

    cfg = load_config()

    warnings = [message.record["message"] for message in config_logs if message.record["level"].name == "WARNING"]
    assert len(warnings) == 1
    assert str(config_path) in warnings[0]
    assert f"section {section}" in warnings[0]
    assert unknown in warnings[0]
    assert accepted in warnings[0]
    assert secret_value not in warnings[0]
    assert cfg.web_server_port == 8123


def test_unknown_keys_are_grouped_by_section(tmp_path, monkeypatch, config_logs) -> None:
    config_path = tmp_path / "custom_hub.yaml"
    config_path.write_text(
        "web_server_prt: port-secret\napi_secert: credential-secret\n"
        "video_recording:\n  room_name: nested-secret\n  enabled: false\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(sys, "argv", ["device_io_hub", "--config", str(config_path)])

    load_config()

    warnings = [message.record["message"] for message in config_logs if message.record["level"].name == "WARNING"]
    assert len(warnings) == 2
    top_level, recording = warnings
    assert "section top-level" in top_level
    assert "web_server_prt" in top_level and "api_secert" in top_level
    assert "section video_recording" in recording
    assert "room_name" in recording and "accepted keys: " in recording and "enabled" in recording
    for warning in warnings:
        assert str(config_path) in warning
        assert all(secret not in warning for secret in ("port-secret", "credential-secret", "nested-secret"))


def test_known_config_keys_do_not_warn(tmp_path, monkeypatch, config_logs) -> None:
    config_path = tmp_path / "device_io_hub.yaml"
    config_path.write_text(
        "room_name: configured\nvideo_recording:\n  enabled: false\n  bitrate: 1000\n",
        encoding="utf-8",
    )
    _reset_argv(monkeypatch)
    monkeypatch.chdir(tmp_path)

    assert load_config().room_name == "configured"
    assert not any(message.record["level"].name == "WARNING" for message in config_logs)


@pytest.mark.parametrize("contents", [None, "", "# Empty configuration\n"])
def test_config_default_fallback_is_visible(tmp_path, monkeypatch, config_logs, contents) -> None:
    config_path = (tmp_path / "device_io_hub.yaml").resolve()
    if contents is not None:
        config_path.write_text(contents, encoding="utf-8")
    _reset_argv(monkeypatch)
    monkeypatch.chdir(tmp_path)

    load_config()

    messages = [message.record["message"] for message in config_logs]
    assert any(str(config_path) in message and "using defaults" in message for message in messages)
    if contents is None:
        assert any("--config <path>" in message for message in messages)


@pytest.mark.parametrize("contents", ["false\n", "[]\n", "room_name\n"])
def test_hub_config_requires_a_mapping(tmp_path, monkeypatch, contents) -> None:
    config_path = tmp_path / "device_io_hub.yaml"
    config_path.write_text(contents, encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["device_io_hub", "--config", str(config_path)])

    with pytest.raises(ValueError, match="must be a YAML mapping") as error:
        load_config()

    assert str(config_path) in str(error.value)


@pytest.mark.parametrize("contents", ["true", "false", "[a]", "[]", "0", "''", "recording"])
def test_recording_config_requires_a_mapping(tmp_path, monkeypatch, contents) -> None:
    config_path = tmp_path / "custom_hub.yaml"
    config_path.write_text(f"video_recording: {contents}\n", encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["device_io_hub", "--config", str(config_path)])

    with pytest.raises(ValueError, match="video_recording must be a YAML mapping") as error:
        load_config()

    assert str(config_path) in str(error.value)


@pytest.mark.parametrize("contents", ["null", "{}"])
def test_null_or_empty_recording_config_is_disabled(tmp_path, monkeypatch, contents) -> None:
    config_path = tmp_path / "custom_hub.yaml"
    config_path.write_text(f"video_recording: {contents}\n", encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["device_io_hub", "--config", str(config_path)])

    assert load_config().video_recording in (None, {})


def test_hub_config_utf8_error_names_the_file(tmp_path, monkeypatch) -> None:
    config_path = tmp_path / "custom_hub.yaml"
    config_path.write_bytes(b"room_name: \xff\n")
    monkeypatch.setattr(sys, "argv", ["device_io_hub", "--config", str(config_path)])

    with pytest.raises(ValueError, match="must be UTF-8 encoded") as error:
        load_config()

    assert str(config_path) in str(error.value)
    assert isinstance(error.value.__cause__, UnicodeDecodeError)
