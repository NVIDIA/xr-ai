# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for the development root CA and signed server leaf."""
from __future__ import annotations

import asyncio
import datetime
import shutil
import ssl
import stat
import subprocess
from pathlib import Path

import _xr_ai_dev_tls as _tls
import httpx
import pytest
from cryptography import x509
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID
from device_io_hub.transport.livekit import _web_server
from device_io_hub.transport.livekit.config import LiveKitConnectorConfig
from loguru import logger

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


@pytest.mark.parametrize(("cached_root", "system_trust"), [
    ("valid", False),
    ("missing", False),
    ("invalid", False),
    ("invalid", True),
])
async def test_hub_fetches_room_token_over_verified_loopback_tls(
    cert_env: Path, monkeypatch: pytest.MonkeyPatch, cached_root: str, system_trust: bool,
) -> None:
    from device_io_hub._config_loader import load_config
    from device_io_hub._errors import StartupError
    from device_io_hub.transport.livekit._room_token import request_room_token
    from livekit_server._https import LiveKitEndpoint
    from livekit_server.config import load_server_config, with_prepared_tls

    from _helpers_subprocess import pick_free_port

    monkeypatch.delenv("_XR_AI_PREPARED_DEV_TLS", raising=False)
    port = pick_free_port()
    service_path = cert_env / "livekit.yaml"
    service_path.write_text(f"https_port: {port}\nroom_name: lab\n")
    service_config = with_prepared_tls(load_server_config(service_path))
    hub_path = cert_env / "hub.yaml"
    hub_path.write_text(f"lk_token_url: https://127.0.0.1:{port}/token\nroom_name: lab\n")
    monkeypatch.setattr("sys.argv", ["device_io_hub", "--config", str(hub_path)])
    hub_config = load_config()

    endpoint = LiveKitEndpoint(service_config)
    try:
        await endpoint.start()
        if system_trust:
            monkeypatch.setenv("SSL_CERT_FILE", str(_tls._ROOT_CERT_FILE))
        if cached_root == "invalid":
            invalid_root = cert_env / "invalid-root.crt"
            invalid_root.write_text("invalid root CA")
            monkeypatch.setattr(_tls, "_ROOT_CERT_FILE", invalid_root)
        elif cached_root == "missing":
            monkeypatch.setattr(_tls, "_ROOT_CERT_FILE", cert_env / "missing-root.crt")

        if system_trust or cached_root == "valid":
            assert await request_room_token(hub_config, "hub")
        else:
            with pytest.raises(StartupError, match="Could not reach LiveKit token issuer"):
                await request_room_token(hub_config, "hub")
    finally:
        await endpoint.stop()


def test_public_root_reader_never_returns_private_key(cert_env: Path) -> None:
    _, _, root_path = _tls.ensure_development_certificates()
    root_pem = Path(root_path).read_bytes()
    root_key_pem = Path(_tls._ROOT_KEY_FILE).read_bytes()
    Path(root_path).write_bytes(root_pem + root_key_pem)
    exposed = _tls.read_public_root_ca(root_path)

    assert exposed == root_pem
    assert b"PRIVATE KEY" not in exposed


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
        api_key="devkey",
        api_secret="test-secret-at-least-32-bytes-long",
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
            token_response = await client.get(f"https://localhost:{port}/token")
            cert_response = await client.get(f"https://localhost:{port}/cert")
    finally:
        await server.stop()

    assert token_response.status_code == 200
    assert cert_response.status_code == 404


async def test_running_server_reloads_renewed_development_leaf(
    cert_env: Path,
) -> None:
    port = pick_free_port(8080)
    cfg = LiveKitConnectorConfig(
        api_key="devkey",
        api_secret="test-secret-at-least-32-bytes-long",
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
        api_key="devkey",
        api_secret="test-secret-at-least-32-bytes-long",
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
    cfg_file.write_text("api_key: devkey\napi_secret: secret\n" + yaml_value + "\n")
    monkeypatch.setattr("sys.argv", ["prog", "--config", str(cfg_file)])

    assert load_config().web_server_extra_sans == expected
