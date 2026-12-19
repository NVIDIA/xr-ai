# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for the development root CA and signed server leaf."""
from __future__ import annotations

import asyncio
import datetime
import errno
import fcntl
import json
import shutil
import socket
import ssl
import stat
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from threading import Event

import httpx
import pytest
from cryptography import x509
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID
from device_io_hub.transport.livekit import _web_server
from device_io_hub.transport.livekit._token import request_room_token
from device_io_hub.transport.livekit.config import LiveKitConnectorConfig
from livekit.api import TokenVerifier
from livekit_server import __main__ as _livekit_cli
from livekit_server import _https
from livekit_server._docker import StartupError
from livekit_server.config import LiveKitServerConfig
from loguru import logger
from xr_ai_dev_tls import __main__ as _tls_cli
from xr_ai_dev_tls import _certificates as _tls

from _helpers_subprocess import pick_free_port


@pytest.fixture()
def cert_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    monkeypatch.setattr(_tls, "_CERT_DIR", tmp_path)
    monkeypatch.setattr(_tls, "_ROOT_CERT_FILE", tmp_path / "root-ca.crt")
    monkeypatch.setattr(_tls, "_ROOT_KEY_FILE", tmp_path / "root-ca.key")
    monkeypatch.setattr(_tls, "_CERT_FILE", tmp_path / "web-server.crt")
    monkeypatch.setattr(_tls, "_KEY_FILE", tmp_path / "web-server.key")
    monkeypatch.setattr(_tls, "_local_ipv4_addrs", lambda: {"10.0.0.5"})
    monkeypatch.setattr(_tls.socket, "gethostname", lambda: "testhost")
    return tmp_path


def _cert(path: str | Path) -> x509.Certificate:
    return x509.load_pem_x509_certificate(Path(path).read_bytes())


def _mode(path: str | Path) -> int:
    return stat.S_IMODE(Path(path).stat().st_mode)


def test_normalize_san_canonicalizes_ips() -> None:
    assert _tls._normalize_san("203.0.113.7") == "203.0.113.7"
    assert _tls._normalize_san("2001:DB8::0:1") == "2001:db8::1"
    assert _tls._normalize_san("hub.example.com") == "hub.example.com"


def test_san_general_name_types() -> None:
    assert isinstance(_tls._san_general_name("203.0.113.7"), x509.IPAddress)
    assert isinstance(_tls._san_general_name("2001:db8::1"), x509.IPAddress)
    assert isinstance(_tls._san_general_name("hub.example.com"), x509.DNSName)
    assert _tls._san_general_name("hüb.example.com") is None


def test_fresh_chain_has_required_extensions_and_sans(cert_env: Path) -> None:
    leaf_path, leaf_key_path, root_path = _tls.ensure_development_certificates(
        ["203.0.113.7", "proxy.example.com"]
    )

    root = _cert(root_path)
    leaf = _cert(leaf_path)
    root_constraints = root.extensions.get_extension_for_class(x509.BasicConstraints).value
    root_usage = root.extensions.get_extension_for_class(x509.KeyUsage).value
    leaf_constraints = leaf.extensions.get_extension_for_class(x509.BasicConstraints).value
    leaf_usage = leaf.extensions.get_extension_for_class(x509.KeyUsage).value
    leaf_eku = leaf.extensions.get_extension_for_class(x509.ExtendedKeyUsage).value

    assert root_constraints.ca is True
    assert root_usage.key_cert_sign is True
    assert root_usage.crl_sign is True
    assert root.subject == root.issuer
    assert leaf_constraints.ca is False
    assert leaf_usage.key_cert_sign is False
    assert ExtendedKeyUsageOID.SERVER_AUTH in leaf_eku
    assert leaf.issuer == root.subject
    assert _tls._is_signed_by(leaf, root)
    assert {
        "localhost",
        "testhost",
        "127.0.0.1",
        "10.0.0.5",
        "203.0.113.7",
        "proxy.example.com",
    } <= _tls._cert_san_entries(leaf)
    assert Path(leaf_key_path).exists()


def test_leaf_validity_does_not_exceed_root(cert_env: Path) -> None:
    now = datetime.datetime.now(datetime.timezone.utc)
    root, root_key = _tls._generate_root(
        now - datetime.timedelta(days=3650 - 45)
    )
    _tls._write_cert(_tls._ROOT_CERT_FILE, root)
    _tls._write_private_key(_tls._ROOT_KEY_FILE, root_key)

    leaf_path, _, root_path = _tls.ensure_development_certificates()
    cached_root = _cert(root_path)
    leaf = _cert(leaf_path)

    assert cached_root.serial_number == root.serial_number
    assert leaf.not_valid_after_utc == cached_root.not_valid_after_utc


def test_openssl_verifies_leaf_against_root(cert_env: Path) -> None:
    if shutil.which("openssl") is None:
        pytest.skip("openssl not installed")
    leaf_path, _, root_path = _tls.ensure_development_certificates()

    result = subprocess.run(
        ["openssl", "verify", "-CAfile", root_path, leaf_path],
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == f"{leaf_path}: OK"


def test_same_inputs_reuse_cached_root_and_leaf(cert_env: Path) -> None:
    leaf_path, _, root_path = _tls.ensure_development_certificates(["203.0.113.7"])
    serials = (_cert(leaf_path).serial_number, _cert(root_path).serial_number)

    leaf_path, _, root_path = _tls.ensure_development_certificates(["203.0.113.7"])

    assert (_cert(leaf_path).serial_number, _cert(root_path).serial_number) == serials


def test_removed_extra_does_not_regenerate_leaf(cert_env: Path) -> None:
    leaf_path, _, root_path = _tls.ensure_development_certificates(["203.0.113.7"])
    serials = (_cert(leaf_path).serial_number, _cert(root_path).serial_number)

    leaf_path, _, root_path = _tls.ensure_development_certificates([])

    assert (_cert(leaf_path).serial_number, _cert(root_path).serial_number) == serials


def test_new_san_rotates_only_leaf_and_keeps_old_entries(cert_env: Path) -> None:
    leaf_path, _, root_path = _tls.ensure_development_certificates(["203.0.113.7"])
    leaf_serial = _cert(leaf_path).serial_number
    root_serial = _cert(root_path).serial_number

    leaf_path, _, root_path = _tls.ensure_development_certificates(["198.51.100.9"])

    leaf = _cert(leaf_path)
    assert leaf.serial_number != leaf_serial
    assert _cert(root_path).serial_number == root_serial
    assert {"198.51.100.9", "203.0.113.7"} <= _tls._cert_san_entries(leaf)


def test_missing_local_ip_rotates_only_leaf(
    cert_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    leaf_path, _, root_path = _tls.ensure_development_certificates()
    leaf_serial = _cert(leaf_path).serial_number
    root_serial = _cert(root_path).serial_number

    monkeypatch.setattr(_tls, "_local_ipv4_addrs", lambda: {"10.0.0.5", "192.0.2.33"})
    leaf_path, _, root_path = _tls.ensure_development_certificates()

    leaf = _cert(leaf_path)
    assert leaf.serial_number != leaf_serial
    assert _cert(root_path).serial_number == root_serial
    assert {"192.0.2.33", "10.0.0.5"} <= _tls._cert_san_entries(leaf)


def test_legacy_ca_as_leaf_is_migrated_with_clear_log(cert_env: Path) -> None:
    now = datetime.datetime.now(datetime.timezone.utc)
    legacy_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    legacy_name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "XR AI Experiences")])
    legacy_cert = (
        x509.CertificateBuilder()
        .subject_name(legacy_name)
        .issuer_name(legacy_name)
        .public_key(legacy_key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - datetime.timedelta(days=1))
        .not_valid_after(now + datetime.timedelta(days=3650))
        .add_extension(
            x509.SubjectAlternativeName([x509.DNSName("legacy.example.com")]),
            critical=False,
        )
        .add_extension(x509.BasicConstraints(ca=True, path_length=0), critical=True)
        .add_extension(
            x509.KeyUsage(
                digital_signature=True,
                content_commitment=False,
                key_encipherment=True,
                data_encipherment=False,
                key_agreement=False,
                key_cert_sign=True,
                crl_sign=False,
                encipher_only=False,
                decipher_only=False,
            ),
            critical=True,
        )
        .add_extension(
            x509.ExtendedKeyUsage([ExtendedKeyUsageOID.SERVER_AUTH]), critical=False
        )
        .sign(legacy_key, hashes.SHA256())
    )
    _tls._write_cert(_tls._CERT_FILE, legacy_cert)
    _tls._write_private_key(_tls._KEY_FILE, legacy_key)
    messages: list[str] = []
    sink = logger.add(messages.append, format="{message}")
    try:
        leaf_path, _, root_path = _tls.ensure_development_certificates()
    finally:
        logger.remove(sink)

    assert _tls._is_server_leaf(_cert(leaf_path))
    assert _tls._is_development_root(_cert(root_path))
    assert _tls._is_signed_by(_cert(leaf_path), _cert(root_path))
    assert {"legacy.example.com"} <= _tls._cert_san_entries(_cert(leaf_path))
    assert any("migrating legacy CA-as-server certificate" in message for message in messages)
    assert any("Install root-ca.crt" in message for message in messages)


def test_replaced_root_warns_clients_to_reinstall(cert_env: Path) -> None:
    _, _, root_path = _tls.ensure_development_certificates()
    root_serial = _cert(root_path).serial_number
    Path(_tls._ROOT_KEY_FILE).write_text("corrupt")
    messages: list[str] = []
    sink = logger.add(messages.append, format="{message}")
    try:
        _, _, root_path = _tls.ensure_development_certificates()
    finally:
        logger.remove(sink)

    assert _cert(root_path).serial_number != root_serial
    assert any("Previously enrolled clients will reject" in message for message in messages)
    assert any("reinstall the new root-ca.crt" in message for message in messages)


def test_generated_file_permissions_are_restrictive(cert_env: Path) -> None:
    leaf_path, leaf_key_path, root_path = _tls.ensure_development_certificates()

    assert _mode(cert_env) == 0o700
    assert _mode(leaf_key_path) == 0o600
    assert _mode(_tls._ROOT_KEY_FILE) == 0o600
    assert _mode(leaf_path) == 0o644
    assert _mode(root_path) == 0o644


def test_public_root_reader_never_returns_private_key(cert_env: Path) -> None:
    _, _, root_path = _tls.ensure_development_certificates()
    root_pem = Path(root_path).read_bytes()
    root_key_pem = Path(_tls._ROOT_KEY_FILE).read_bytes()
    Path(root_path).write_bytes(root_pem + root_key_pem)
    exposed = _tls.read_public_root_ca(root_path)

    assert exposed == root_pem
    assert b"PRIVATE KEY" not in exposed


def test_preflight_cli_prepares_tls_without_a_frontend(cert_env, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["check_hub_web_settings", "--prepare-tls"])
    _tls_cli.run()
    assert json.loads(capsys.readouterr().out) == [
        str(cert_env / name) for name in ("web-server.crt", "web-server.key", "root-ca.crt")
    ]


def test_preflight_cli_checks_hub_token_scheme_with_development_tls(tmp_path, monkeypatch, capsys):
    hub = tmp_path / "hub.yaml"
    hub.write_text("lk_token_url: http://127.0.0.1:7883/token\n")
    monkeypatch.setattr(sys, "argv", [
        "livekit_server", "--check-stack", "--development-tls", "--hub-config", str(hub),
    ])

    with pytest.raises(SystemExit) as caught:
        _livekit_cli.run()

    assert caught.value.code == 1
    assert "lk_token_url must be https://127.0.0.1:7883/token" in capsys.readouterr().err


def test_preflight_cli_handles_keyboard_interrupt(monkeypatch, capsys) -> None:
    def interrupt(_config, _frontend):
        raise KeyboardInterrupt

    monkeypatch.setattr(_tls_cli, "hub_web_port", interrupt)
    monkeypatch.setattr(sys, "argv", [
        "check_hub_web_settings", "--config", "device_io_hub.yaml", "--frontend-config", "frontend.yaml",
    ])

    with pytest.raises(SystemExit) as caught:
        _tls_cli.run()

    assert caught.value.code == 130
    assert not capsys.readouterr().err


@pytest.mark.parametrize("value", ["not json", '["/cert", "/key"]', '["relative", "/key", "/ca"]'])
def test_prepared_tls_rejects_invalid_paths(monkeypatch, value) -> None:
    monkeypatch.setenv("_XR_AI_PREPARED_DEV_TLS", value)

    with pytest.raises(ValueError, match="Invalid prepared development TLS paths"):
        _tls.prepared_development_certificates()


def test_cache_provisioning_waits_for_another_owner(cert_env: Path, monkeypatch) -> None:
    lock_attempted = Event()
    real_flock = fcntl.flock
    expected = ("cert", "key", "ca")

    def observe_flock(lock, flags):
        lock_attempted.set()
        real_flock(lock, flags)

    monkeypatch.setattr(_tls.fcntl, "flock", observe_flock)
    monkeypatch.setattr(_tls, "_ensure_cached_certificates", lambda _sans: expected)
    with (cert_env / "development-tls.lock").open("a") as lock, ThreadPoolExecutor() as pool:
        real_flock(lock, fcntl.LOCK_EX)
        try:
            pending = pool.submit(_tls.ensure_development_certificates)
            assert lock_attempted.wait(timeout=2)
            with pytest.raises(TimeoutError):
                pending.result(timeout=0.05)
        finally:
            real_flock(lock, fcntl.LOCK_UN)
        assert pending.result(timeout=2) == expected


async def test_web_server_uses_prepared_tls_and_serves_its_public_root(
    cert_env: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    paths = _tls.ensure_development_certificates(("dev.example.com",))
    leaf_path, _, root_path = paths
    san = _cert(leaf_path).extensions.get_extension_for_class(x509.SubjectAlternativeName).value
    assert x509.DNSName("dev.example.com") in san
    monkeypatch.setenv("_XR_AI_PREPARED_DEV_TLS", json.dumps(paths))
    monkeypatch.setattr(
        _web_server,
        "ensure_development_certificates",
        lambda *_: pytest.fail("the stock hub must use the prepared certificate on startup"),
    )
    port = pick_free_port(8080)
    web_dir = cert_env / "public"
    web_dir.mkdir()
    warnings = []
    monkeypatch.setattr(_web_server.logger, "warning", lambda message, *args: warnings.append(message.format(*args)))
    cfg = LiveKitConnectorConfig(
        web_client_dir=str(web_dir),
        web_server_host="127.0.0.1",
        web_server_port=port,
    )
    server = _web_server.WebServer(cfg)
    await server.start()
    try:
        context = ssl.create_default_context(cafile=root_path)
        async with httpx.AsyncClient(verify=context, trust_env=False) as client:
            response = await client.get(f"https://localhost:{port}/cert")
            defaults = await client.get(f"https://localhost:{port}/connection-config.json")
    finally:
        await server.stop()

    assert warnings == [
        "Browser connection fields require manual entry unless configured: "
        "web_client_livekit_url, web_client_token_url",
    ]
    assert defaults.json() == {"developmentCA": True}
    assert response.status_code == 200
    assert response.content == Path(root_path).read_bytes()


@pytest.fixture()
def standalone_https_config(cert_env: Path) -> LiveKitServerConfig:
    cert, key, _ = _tls.ensure_development_certificates()
    return LiveKitServerConfig(
        "test-key", "test-secret-at-least-32-bytes-long",
        https_host="127.0.0.1", https_port=pick_free_port(), cert_file=cert, key_file=key,
    )


async def test_https_issuer_uses_configured_listener_host(standalone_https_config):
    cfg = replace(standalone_https_config, https_host="0.0.0.0")
    endpoint = _https.LiveKitEndpoint(cfg)
    try:
        assert (endpoint._server.config.host, endpoint._server.config.ssl_certfile) == ("0.0.0.0", cfg.cert_file)
    finally:
        await endpoint.stop()


async def test_hub_uses_shared_local_https_issuer(standalone_https_config, cert_env, monkeypatch):
    server = standalone_https_config
    root_ca = str(cert_env / "root-ca.crt")
    monkeypatch.setenv("_XR_AI_PREPARED_DEV_TLS", json.dumps([server.cert_file, server.key_file, root_ca]))
    cfg = LiveKitConnectorConfig(
        lk_token_url=f"https://127.0.0.1:{server.https_port}/token",
        room_name=server.room_name,
    )
    endpoint = _https.LiveKitEndpoint(server)
    try:
        await endpoint.start()
        hub_token = await request_room_token(cfg)
        context = ssl.create_default_context(cafile=root_ca)
        async with httpx.AsyncClient(verify=context, trust_env=False) as client:
            reply = await client.get(cfg.lk_token_url, params={"identity": "client"})
        verifier = TokenVerifier(server.api_key, server.api_secret)
        assert verifier.verify(hub_token).identity == cfg.identity
        assert verifier.verify(reply.json()["token"]).identity == "client"
    finally:
        await endpoint.stop()


@pytest.mark.parametrize("setting", ["cert_file", "key_file"])
async def test_standalone_https_names_a_missing_tls_file(standalone_https_config, cert_env, setting):
    missing = str(cert_env / "missing.pem")
    endpoint = _https.LiveKitEndpoint(replace(standalone_https_config, **{setting: missing}))
    try:
        with pytest.raises(StartupError, match=rf"Cannot read LiveKit HTTPS {setting} ") as caught:
            await endpoint.start()
        assert missing in str(caught.value)
        assert endpoint._task is None
    finally:
        await endpoint.stop()
    assert endpoint._upstream.is_closed


async def test_standalone_https_names_a_mismatched_tls_pair(standalone_https_config, cert_env):
    other_key = cert_env / "other-key.pem"
    _tls._write_private_key(other_key, rsa.generate_private_key(public_exponent=65537, key_size=2048))
    endpoint = _https.LiveKitEndpoint(replace(standalone_https_config, key_file=str(other_key)))
    try:
        with pytest.raises(StartupError, match="cert_file.*key_file") as caught:
            await endpoint.start()
        assert standalone_https_config.cert_file in str(caught.value)
        assert str(other_key) in str(caught.value)
    finally:
        await endpoint.stop()
    assert endpoint._upstream.is_closed


async def test_standalone_https_reports_an_occupied_port(standalone_https_config):
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        port = listener.getsockname()[1]
        endpoint = _https.LiveKitEndpoint(replace(standalone_https_config, https_port=port))
        try:
            with pytest.raises(StartupError, match=f"Could not bind.*{port}.*sudo fuser -v {port}/tcp"):
                await endpoint.start()
            assert endpoint._task is None
        finally:
            await endpoint.stop()
    assert endpoint._upstream.is_closed


async def test_https_preflight_reserves_the_port_against_other_reusable_sockets(standalone_https_config):
    endpoint = _https.LiveKitEndpoint(standalone_https_config)
    try:
        endpoint.prepare()
        with socket.socket() as competitor:
            competitor.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            with pytest.raises(OSError) as caught:
                competitor.bind(("127.0.0.1", standalone_https_config.https_port))
            assert caught.value.errno == errno.EADDRINUSE
    finally:
        await endpoint.stop()


async def test_timed_out_standalone_endpoint_releases_its_socket(standalone_https_config, monkeypatch):
    serving = asyncio.Event()

    async def stall(*, sockets):
        serving.set()
        await asyncio.Future()

    endpoint = _https.LiveKitEndpoint(standalone_https_config)
    monkeypatch.setattr(endpoint._server, "serve", stall)
    monkeypatch.setattr(_https, "_STARTUP_TIMEOUT_S", 0.1)
    try:
        with pytest.raises(StartupError, match="Timed out starting LiveKit HTTPS"):
            await endpoint.start()
        assert serving.is_set()
    finally:
        await asyncio.wait_for(endpoint.stop(), 5)
    assert endpoint._task is None
    assert endpoint._upstream.is_closed
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", standalone_https_config.https_port))


async def test_external_certificates_terminate_https_without_exposing_leaf(
    cert_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    leaf_path, leaf_key_path, root_path = _tls.ensure_development_certificates()
    external_cert = cert_env / "external-server.crt"
    external_key = cert_env / "external-server.key"
    shutil.copyfile(leaf_path, external_cert)
    shutil.copyfile(leaf_key_path, external_key)
    monkeypatch.setattr(
        _web_server,
        "ensure_development_certificates",
        lambda *_: pytest.fail("external TLS must not auto-generate certificates"),
    )
    port = pick_free_port(8080)
    cfg = LiveKitConnectorConfig(
        web_server_host="127.0.0.1",
        web_server_port=port,
        cert_file=str(external_cert),
        key_file=str(external_key),
    )
    server = _web_server.WebServer(cfg)
    await server.start()
    try:
        context = ssl.create_default_context(cafile=root_path)
        async with httpx.AsyncClient(verify=context) as client:
            cert_response = await client.get(f"https://localhost:{port}/cert")
    finally:
        await server.stop()

    assert cert_response.status_code == 404


async def test_running_server_reloads_renewed_development_leaf(
    cert_env: Path,
) -> None:
    port = pick_free_port(8080)
    cfg = LiveKitConnectorConfig(
        web_server_host="127.0.0.1",
        web_server_port=port,
    )
    server = _web_server.WebServer(cfg)
    await server.start()
    root_path = str(_tls._ROOT_CERT_FILE)

    async def served_leaf() -> x509.Certificate:
        context = ssl.create_default_context(cafile=root_path)
        _, writer = await asyncio.open_connection(
            "127.0.0.1", port, ssl=context, server_hostname="localhost"
        )
        try:
            ssl_object = writer.get_extra_info("ssl_object")
            return x509.load_der_x509_certificate(ssl_object.getpeercert(binary_form=True))
        finally:
            writer.close()
            await writer.wait_closed()

    try:
        first_leaf = await served_leaf()
        first_root = Path(root_path).read_bytes()
        root = _cert(root_path)
        root_key = _tls._load_private_key(_tls._ROOT_KEY_FILE)
        assert root_key is not None
        expiring_leaf, expiring_key = _tls._generate_leaf(
            root,
            root_key,
            _tls._cert_san_entries(first_leaf),
            datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(days=380),
        )
        _tls._write_cert(_tls._CERT_FILE, expiring_leaf)
        _tls._write_private_key(_tls._KEY_FILE, expiring_key)

        await server._refresh_development_certificates()
        second_leaf = await served_leaf()
        context = ssl.create_default_context(cafile=root_path)
        async with httpx.AsyncClient(verify=context) as client:
            cert_response = await client.get(f"https://localhost:{port}/cert")
    finally:
        await server.stop()

    assert second_leaf.serial_number != first_leaf.serial_number
    assert second_leaf.serial_number != expiring_leaf.serial_number
    assert cert_response.content == first_root


async def test_running_server_exposes_replaced_development_root(
    cert_env: Path,
) -> None:
    port = pick_free_port(8080)
    cfg = LiveKitConnectorConfig(
        web_server_host="127.0.0.1",
        web_server_port=port,
    )
    server = _web_server.WebServer(cfg)
    await server.start()
    root_path = str(_tls._ROOT_CERT_FILE)
    old_root = Path(root_path).read_bytes()
    Path(_tls._ROOT_KEY_FILE).write_text("corrupt")

    try:
        await server._refresh_development_certificates()
        new_root = Path(root_path).read_bytes()
        context = ssl.create_default_context(cafile=root_path)
        async with httpx.AsyncClient(verify=context) as client:
            cert_response = await client.get(f"https://localhost:{port}/cert")
    finally:
        await server.stop()

    assert new_root != old_root
    assert cert_response.content == new_root


def test_invalid_extras_are_skipped_not_fatal(cert_env: Path) -> None:
    leaf_path, _, _ = _tls.ensure_development_certificates(
        [None, 10.0, "  ", "hüb.example.com", " 203.0.113.7 "]  # type: ignore[list-item]
    )

    entries = _tls._cert_san_entries(_cert(leaf_path))
    assert "203.0.113.7" in entries
    assert "hüb.example.com" not in entries
    assert "2" not in entries


def test_unencodable_entries_do_not_regen_loop(cert_env: Path) -> None:
    leaf_path, _, _ = _tls.ensure_development_certificates(["hüb.example.com"])
    serial = _cert(leaf_path).serial_number

    leaf_path, _, _ = _tls.ensure_development_certificates(["hüb.example.com"])

    assert _cert(leaf_path).serial_number == serial


@pytest.mark.parametrize(
    ("yaml_value", "expected"),
    [
        ("web_server_extra_sans: hub.example.com", ["hub.example.com"]),
        ("web_server_extra_sans:", []),
        ("web_server_extra_sans: true", []),
        ("web_server_extra_sans:\n  - 203.0.113.7", ["203.0.113.7"]),
    ],
)
def test_loader_coerces_extra_sans(
    yaml_value: str, expected: list[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from device_io_hub._config_loader import load_config

    cfg_file = tmp_path / "device_io_hub.yaml"
    cfg_file.write_text(yaml_value + "\n")
    monkeypatch.setattr("sys.argv", ["prog", "--config", str(cfg_file)])

    assert load_config().web_server_extra_sans == expected



def test_frontend_preflight_rejects_mismatched_cert_and_key(standalone_https_config, cert_env, monkeypatch, capsys):
    from web_frontend.__main__ import run

    other_key = cert_env / "other-key.pem"
    _tls._write_private_key(other_key, rsa.generate_private_key(public_exponent=65537, key_size=2048))
    config = cert_env / "frontend.yaml"
    config.write_text(f"cert_file: {standalone_https_config.cert_file}\nkey_file: {other_key}\n")
    monkeypatch.setattr(sys, "argv", ["web_frontend", "--config", str(config), "--check-config"])
    with pytest.raises(SystemExit) as error:
        run()
    assert error.value.code == 1
    assert "KEY_VALUES_MISMATCH" in capsys.readouterr().err
