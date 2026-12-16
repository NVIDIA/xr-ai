# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import sys
from pathlib import Path

import jwt
import pytest
import yaml
from device_io_hub._config_loader import load_config
from device_io_hub.transport.livekit._token import make_client_token
from livekit_server._docker import _render_livekit_config
from livekit_server.config import load_server_config
from loguru import logger


def _reset_argv(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "argv", ["device_io_hub"])


def test_deployment_config_owns_paths_without_merging_sample_yaml(tmp_path, monkeypatch):
    from device_io_hub.transport.livekit.config import LiveKitConnectorConfig

    deployment = tmp_path / "deployment"
    deployment.mkdir()
    selected = deployment / "hub.yaml"
    selected.write_text("web_client_dir: assets\nbrowser_dir: legacy-assets\n"
                        "cert_file: tls/server.crt\nkey_file: tls/server.key\n"
                        "lk_internal_url: ws://127.0.0.1:9880\ntoken_server_port: 9000\n"
                        "api_key: key\napi_secret: secret\n")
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
    assert cfg.browser_dir == str(deployment / "legacy-assets")
    assert cfg.cert_file == str(deployment / "tls/server.crt")
    assert cfg.key_file == str(deployment / "tls/server.key")
    assert cfg.lk_internal_url == "ws://127.0.0.1:9880"
    assert cfg.token_server_url == "ws://localhost:9000"
    assert default.read_text() == "room_name: sample-room\nweb_server_port: 9999\n"
    direct = LiveKitConnectorConfig(api_key="key", api_secret="secret", lk_internal_url="ws://127.0.0.1:9880")
    assert direct.lk_internal_url == cfg.lk_internal_url


@pytest.mark.parametrize("token_port", [8000, 9000])
@pytest.mark.parametrize("explicit", [None, ("ws://127.0.0.1:7880", "ws://localhost:8000"),
                                     ("wss://internal.example:9443/rtc", "wss://public.example/rtc")])
def test_listener_url_derivation_is_identical_for_yaml_and_direct_config(tmp_path, monkeypatch, explicit, token_port):
    from device_io_hub.transport.livekit.config import LiveKitConnectorConfig

    values = {"api_key": "key", "api_secret": "secret", "token_server_port": token_port}
    if explicit is not None:
        values.update(lk_internal_url=explicit[0], token_server_url=explicit[1])
    selected = tmp_path / "hub.yaml"
    selected.write_text(yaml.safe_dump(values))
    monkeypatch.setattr(sys, "argv", ["device_io_hub", "--config", str(selected)])
    loaded = load_config()
    direct = LiveKitConnectorConfig(**values)
    for cfg in (loaded, direct):
        assert cfg.lk_internal_url == (explicit[0] if explicit else "ws://127.0.0.1:7880")
        assert cfg.token_server_url == (explicit[1] if explicit else f"ws://localhost:{token_port}")


@pytest.mark.parametrize(
    ("url", "credentials", "error"),
    [
        ("wss://livekit.example:9443/livekit", {}, "LiveKit credentials are required"),
        (None, {"api_key": "key", "api_secret": "secret"}, "lk_internal_url"),
        ("https://livekit.example", {"api_key": "key", "api_secret": "secret"}, "lk_internal_url"),
        ("wss://:9443", {"api_key": "key", "api_secret": "secret"}, "lk_internal_url"),
        ("ws://livekit.example:port", {"api_key": "key", "api_secret": "secret"}, "lk_internal_url"),
        ("wss://livekit.example?token=x", {"api_key": "key", "api_secret": "secret"}, "lk_internal_url"),
        ("wss://livekit.example#fragment", {"api_key": "key", "api_secret": "secret"}, "lk_internal_url"),
        ("wss://livekit.example:0", {"api_key": "key", "api_secret": "secret"}, "lk_internal_url"),
        ("wss://livekit.example ", {"api_key": "key", "api_secret": "secret"}, "lk_internal_url"),
        ("wss://:placeholder@livekit.example", {"api_key": "key", "api_secret": "secret"}, "lk_internal_url"),
        ("wss://@livekit.example", {"api_key": "key", "api_secret": "secret"}, "lk_internal_url"),
        ("wss://user:placeholder@livekit.example", {"api_key": "key", "api_secret": "secret"}, "lk_internal_url"),
        ("wss://livekit.example:9443/livekit", {"api_key": "key", "api_secret": "secret"}, None),
    ],
)
def test_config_validates_livekit_url_and_credentials(
    tmp_path, monkeypatch, url, credentials, error,
):
    selected = tmp_path / "hub.yaml"
    selected.write_text(yaml.safe_dump({
        "lk_internal_url": url, **credentials,
    }))
    monkeypatch.setattr(sys, "argv", ["device_io_hub", "--config", str(selected)])
    monkeypatch.delenv("LIVEKIT_API_KEY", raising=False)
    monkeypatch.delenv("LIVEKIT_API_SECRET", raising=False)

    if error is not None:
        with pytest.raises(ValueError, match=error):
            load_config()
    else:
        cfg = load_config()
        assert cfg.lk_internal_url == url
        assert {"api_key": cfg.api_key, "api_secret": cfg.api_secret} == credentials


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
    monkeypatch.setenv("LIVEKIT_API_KEY", "key")
    monkeypatch.setenv("LIVEKIT_API_SECRET", "secret")
    with pytest.raises(ValueError, match="return_audio_max_buffer_s"):
        load_config()


@pytest.mark.parametrize("advertised", [None, "wss://external.example/rtc"])
@pytest.mark.parametrize("web_tls", [True, False])
@pytest.mark.asyncio
async def test_token_response_tracks_listener_unless_url_is_explicit(advertised, web_tls):
    web_url = f"{'wss' if web_tls else 'ws'}://web.example:9443"
    import httpx
    from device_io_hub.transport.livekit._token_server import build_app
    from device_io_hub.transport.livekit._web_server import _build_app
    from device_io_hub.transport.livekit.config import LiveKitConnectorConfig

    cfg = LiveKitConnectorConfig(api_key="key", api_secret="test-secret-" * 4,
                                token_server_port=9000, token_server_url=advertised,
                                web_server_port=9443, web_server_tls=web_tls,
                                lk_internal_url="wss://lk.internal",
                                identity="custom-hub")
    for app, expected in ((build_app(cfg), advertised or "ws://localhost:9000"),
                          (_build_app(cfg, None), web_url)):
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="https://web.example",
            ) as client:
                result = await client.get("/token")
                assert result.status_code == 200
                assert result.json()["url"] == expected
                hub_identity = await client.get("/token", params={"identity": cfg.identity})
                assert hub_identity.status_code == 400


@pytest.mark.parametrize(
    ("api_key", "api_secret"),
    [
        ("env-key", None),
        (None, "env-secret"),
        ("   ", "env-secret"),
        ("env-key", "   "),
        ("", None),
        (None, ""),
        ("   ", None),
        (None, "   "),
        ("", ""),
        ("   ", "   "),
    ],
)
@pytest.mark.parametrize(
    "yaml_text",
    [
        None,
        'api_key: ""\napi_secret: ""\n',
        "api_key: yaml-key\napi_secret: yaml-secret\n",
    ],
)
def test_load_config_rejects_partial_livekit_credentials(
    tmp_path,
    monkeypatch,
    api_key,
    api_secret,
    yaml_text,
) -> None:
    if yaml_text is not None:
        (tmp_path / "device_io_hub.yaml").write_text(yaml_text, encoding="utf-8")
    _reset_argv(monkeypatch)
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("LIVEKIT_API_KEY", raising=False)
    monkeypatch.delenv("LIVEKIT_API_SECRET", raising=False)
    if api_key is not None:
        monkeypatch.setenv("LIVEKIT_API_KEY", api_key)
    if api_secret is not None:
        monkeypatch.setenv("LIVEKIT_API_SECRET", api_secret)

    with pytest.raises(ValueError, match="LiveKit credentials are required") as exc_info:
        load_config()

    message = str(exc_info.value)
    assert "device_io_hub.yaml" in message
    assert "LIVEKIT_API_KEY" in message
    assert "LIVEKIT_API_SECRET" in message


def test_load_config_accepts_livekit_credentials_from_environment(
    tmp_path, monkeypatch
) -> None:
    _reset_argv(monkeypatch)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("LIVEKIT_API_KEY", "env-key")
    monkeypatch.setenv("LIVEKIT_API_SECRET", "env-secret")

    cfg = load_config()

    assert cfg.api_key == "env-key"
    assert cfg.api_secret == "env-secret"
    assert cfg.enable_web_server is False


def test_public_dev_credentials_require_a_local_signaling_endpoint(tmp_path, monkeypatch):
    _reset_argv(monkeypatch)
    monkeypatch.chdir(tmp_path)
    (tmp_path / "device_io_hub.yaml").write_text("lk_internal_url: wss://livekit.example.test\n")
    monkeypatch.setenv("LIVEKIT_API_KEY", "devkey")
    monkeypatch.setenv("LIVEKIT_API_SECRET", "secret")

    with pytest.raises(ValueError, match="development credentials require a loopback lk_internal_url"):
        load_config()


@pytest.mark.parametrize("field", ["web_server_host", "token_server_host"])
def test_explicit_non_loopback_listener_conflicts_with_public_credentials(tmp_path, monkeypatch, field):
    path = tmp_path / "device_io_hub.yaml"
    path.write_text(f"{field}: 0.0.0.0\n")
    monkeypatch.setattr(sys, "argv", ["device_io_hub", "--config", str(path)])
    monkeypatch.setenv("LIVEKIT_API_KEY", "devkey")
    monkeypatch.setenv("LIVEKIT_API_SECRET", "secret")

    with pytest.raises(ValueError, match=f"development credentials require a loopback {field}"):
        load_config()

    path.write_text(f"{field}: localhost\n")
    assert getattr(load_config(), field) == "localhost"


@pytest.mark.parametrize("field", ["web_server_host", "token_server_host"])
@pytest.mark.parametrize("value", [None, "", " "])
def test_yaml_rejects_empty_listener_hosts(tmp_path, monkeypatch, field, value):
    path = tmp_path / "device_io_hub.yaml"
    path.write_text(yaml.safe_dump({field: value}))
    monkeypatch.setattr(sys, "argv", ["device_io_hub", "--config", str(path)])
    with pytest.raises(ValueError, match=f"{field} must be a non-empty host name or address") as caught:
        load_config()
    assert str(path) in str(caught.value)


def test_load_config_strips_livekit_credentials(tmp_path, monkeypatch) -> None:
    config_path = tmp_path / "device_io_hub.yaml"
    config_path.write_text(
        "api_key: ' yaml-key  '\napi_secret: ' yaml-secret  '\n",
        encoding="utf-8",
    )
    _reset_argv(monkeypatch)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("LIVEKIT_API_KEY", " env-key\n")
    monkeypatch.setenv("LIVEKIT_API_SECRET", " env-secret\n")

    cfg = load_config()

    assert cfg.api_key == "env-key"
    assert cfg.api_secret == "env-secret"


def test_load_config_environment_overrides_yaml_credentials(
    tmp_path, monkeypatch
) -> None:
    config_path = tmp_path / "device_io_hub.yaml"
    config_path.write_text(
        "api_key: yaml-key\n"
        "api_secret: yaml-secret\n"
        "room_name: yaml-room\n",
        encoding="utf-8",
    )
    _reset_argv(monkeypatch)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("LIVEKIT_API_KEY", "env-key")
    monkeypatch.setenv("LIVEKIT_API_SECRET", "env-secret")

    cfg = load_config()

    assert cfg.api_key == "env-key"
    assert cfg.api_secret == "env-secret"
    assert cfg.room_name == "yaml-room"


def test_load_config_accepts_yaml_credentials(tmp_path, monkeypatch) -> None:
    config_path = tmp_path / "device_io_hub.yaml"
    config_path.write_text(
        "api_key: yaml-key\napi_secret: yaml-secret\n",
        encoding="utf-8",
    )
    _reset_argv(monkeypatch)
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("LIVEKIT_API_KEY", raising=False)
    monkeypatch.delenv("LIVEKIT_API_SECRET", raising=False)

    cfg = load_config()

    assert cfg.api_key == "yaml-key"
    assert cfg.api_secret == "yaml-secret"


@pytest.mark.parametrize("from_env", [True, False])
def test_hub_and_standalone_server_use_the_same_explicit_credentials(tmp_path, monkeypatch, from_env):
    _reset_argv(monkeypatch)
    monkeypatch.chdir(tmp_path)
    key = "sample-key"
    secret = "sample-secret-" * 3
    if from_env:
        monkeypatch.setenv("LIVEKIT_API_KEY", key)
        monkeypatch.setenv("LIVEKIT_API_SECRET", secret)
        server_path = None
    else:
        monkeypatch.delenv("LIVEKIT_API_KEY", raising=False)
        monkeypatch.delenv("LIVEKIT_API_SECRET", raising=False)
        credentials = yaml.safe_dump({"api_key": key, "api_secret": secret})
        (tmp_path / "device_io_hub.yaml").write_text(credentials)
        server_path = tmp_path / "livekit_server.yaml"
        server_path.write_text(credentials)
    first = load_config()
    server = yaml.safe_load(_render_livekit_config(load_server_config(server_path)))
    claims = jwt.decode(
        make_client_token(first, identity="alice"),
        server["keys"][first.api_key],
        algorithms=["HS256"],
        issuer=first.api_key,
    )
    assert claims["sub"] == "alice"
    assert claims["video"]["room"] == first.room_name


@pytest.mark.parametrize(
    "yaml_text",
    [
        "api_key: yaml-key\n",
        "api_secret: yaml-secret\n",
        'api_key: null\napi_secret: ""\n',
    ],
)
def test_load_config_rejects_partial_or_invalid_yaml_credentials(
    tmp_path, monkeypatch, yaml_text
) -> None:
    (tmp_path / "device_io_hub.yaml").write_text(yaml_text, encoding="utf-8")
    _reset_argv(monkeypatch)
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("LIVEKIT_API_KEY", raising=False)
    monkeypatch.delenv("LIVEKIT_API_SECRET", raising=False)

    with pytest.raises(ValueError, match="LiveKit credentials are required"):
        load_config()


@pytest.mark.parametrize(
    "config_path",
    [Path("services/device-io-hub/device_io_hub.yaml")]
    + sorted(Path(__file__).resolve().parents[1].glob("agent-samples/*/yaml/device_io_hub.yaml")),
)
def test_shipped_hub_config_accepts_environment_credentials(monkeypatch, config_path) -> None:
    root = Path(__file__).resolve().parents[1]
    config_path = root / config_path
    data = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    expected = ("devkey", "secret") if "agent-samples" in config_path.parts else ("", "")
    assert (data["api_key"], data["api_secret"]) == expected
    monkeypatch.setattr(sys, "argv", ["device_io_hub", "--config", str(config_path)])
    monkeypatch.delenv("LIVEKIT_API_KEY", raising=False)
    monkeypatch.delenv("LIVEKIT_API_SECRET", raising=False)

    monkeypatch.setenv("LIVEKIT_API_KEY", "key")
    monkeypatch.setenv("LIVEKIT_API_SECRET", "secret")

    config = load_config()

    assert (config.api_key, config.api_secret) == ("key", "secret")
    assert config.web_server_host == data.get("web_server_host", "0.0.0.0")
    assert config.token_server_host == data.get("token_server_host", "0.0.0.0")


@pytest.mark.parametrize(
    "path", sorted(Path(__file__).resolve().parents[1].glob("agent-samples/*/yaml/device_io_hub.yaml")),
)
def test_shipped_samples_use_loopback_with_public_dev_credentials(monkeypatch, path):
    monkeypatch.setattr(sys, "argv", ["device_io_hub", "--config", str(path)])
    monkeypatch.delenv("LIVEKIT_API_KEY", raising=False)
    monkeypatch.delenv("LIVEKIT_API_SECRET", raising=False)

    config = load_config()

    assert (config.api_key, config.api_secret) == ("devkey", "secret")
    assert config.lk_internal_url == "ws://127.0.0.1:7880"
    assert config.web_server_host == config.token_server_host == "127.0.0.1"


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
        ("api_secert: credential-secret\n", "top-level", "api_secert", "api_secret", "credential-secret"),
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
    monkeypatch.setenv("LIVEKIT_API_KEY", "env-key")
    monkeypatch.setenv("LIVEKIT_API_SECRET", "env-secret")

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
    monkeypatch.setenv("LIVEKIT_API_KEY", "env-key")
    monkeypatch.setenv("LIVEKIT_API_SECRET", "env-secret")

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
    monkeypatch.setenv("LIVEKIT_API_KEY", "env-key")
    monkeypatch.setenv("LIVEKIT_API_SECRET", "env-secret")

    assert load_config().room_name == "configured"
    assert not any(message.record["level"].name == "WARNING" for message in config_logs)


def test_credential_typo_warns_with_environment_credentials(tmp_path, monkeypatch, config_logs) -> None:
    config_path = (tmp_path / "device_io_hub.yaml").resolve()
    config_path.write_text("api_secert: intended-secret\n", encoding="utf-8")
    _reset_argv(monkeypatch)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("LIVEKIT_API_KEY", "key")
    monkeypatch.setenv("LIVEKIT_API_SECRET", "configured-credential-value")

    config = load_config()

    assert config.api_key == "key"
    assert config.api_secret == "configured-credential-value"
    messages = [message.record["message"] for message in config_logs]
    assert any(str(config_path) in message and "api_secert" in message for message in messages)
    assert all("intended-secret" not in message and config.api_secret not in message for message in messages)


@pytest.mark.parametrize("contents", [None, "", "# Empty configuration\n"])
def test_config_default_fallback_is_visible(tmp_path, monkeypatch, config_logs, contents) -> None:
    config_path = (tmp_path / "device_io_hub.yaml").resolve()
    if contents is not None:
        config_path.write_text(contents, encoding="utf-8")
    _reset_argv(monkeypatch)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("LIVEKIT_API_KEY", "env-key")
    monkeypatch.setenv("LIVEKIT_API_SECRET", "env-secret")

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
    monkeypatch.setenv("LIVEKIT_API_KEY", "env-key")
    monkeypatch.setenv("LIVEKIT_API_SECRET", "env-secret")

    assert load_config().video_recording in (None, {})


def test_hub_config_utf8_error_names_the_file(tmp_path, monkeypatch) -> None:
    config_path = tmp_path / "custom_hub.yaml"
    config_path.write_bytes(b"room_name: \xff\n")
    monkeypatch.setattr(sys, "argv", ["device_io_hub", "--config", str(config_path)])

    with pytest.raises(ValueError, match="must be UTF-8 encoded") as error:
        load_config()

    assert str(config_path) in str(error.value)
    assert isinstance(error.value.__cause__, UnicodeDecodeError)
