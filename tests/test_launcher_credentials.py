# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Launcher credential resolution, validation and diagnostics."""
from __future__ import annotations

import contextlib
import os
import subprocess
import sys
import urllib.error
from unittest.mock import patch

import pytest

# Import the private helpers directly to exercise them in isolation.
import xr_ai_launcher._credentials as _creds


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    monkeypatch.setattr(os, "environ", os.environ.copy())
    for name in (
        "HF_TOKEN", "NGC_API_KEY", "HF_HUB_OFFLINE", "HF_TOKEN_PATH", "HF_HOME",
        "HF_ENDPOINT", "XDG_CACHE_HOME", "XR_AI_TEST_LEGACY_ONLY",
    ):
        os.environ.pop(name, None)
    # Never reach the real Hub; tests opt in to a rejection explicitly.
    monkeypatch.setattr(_creds, "_hf_token_status", lambda _token: "valid")


@pytest.fixture()
def hf_file(tmp_path, monkeypatch):
    path = tmp_path / "hf_token"
    monkeypatch.setattr(_creds, "_HF_TOKEN_FILE", path)
    return path


@pytest.mark.parametrize("logged_in", [False, True])
def test_credential_resolution_leaves_user_files_untouched(tmp_path, logged_in):
    # Import in a fresh interpreter so even paths resolved at import use the fake home.
    legacy = tmp_path / ".config/xr-ai/credentials.json"
    legacy.parent.mkdir(parents=True)
    legacy.write_text(
        '{"HF_TOKEN":"legacy-token","NGC_API_KEY":"legacy-key","XR_AI_TEST_LEGACY_ONLY":"ignored"}'
    )
    login = tmp_path / ".cache/huggingface/token"
    if logged_in:
        login.parent.mkdir(parents=True)
        login.write_text("login-token\n")
    before = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    result = subprocess.run(
        [sys.executable, "-c", """
import os
from xr_ai_launcher import load_credentials
load_credentials()
assert "NGC_API_KEY" not in os.environ
assert "XR_AI_TEST_LEGACY_ONLY" not in os.environ
assert os.getenv("HF_TOKEN") == ("login-token" if os.environ["LOGGED_IN"] == "True" else None)
"""],
        env={**os.environ, "HOME": str(tmp_path), "LOGGED_IN": str(logged_in)},
        stdin=subprocess.DEVNULL, capture_output=True, text=True, check=True,
    )
    assert before == {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    for secret in ("legacy-token", "legacy-key", "login-token"):
        assert secret not in result.stdout + result.stderr


def test_load_env_takes_precedence_over_hf_file(hf_file, monkeypatch):
    hf_file.write_text("file_token\n")
    monkeypatch.setenv("HF_TOKEN", "env_token")
    _creds.load_credentials()
    assert os.environ["HF_TOKEN"] == "env_token"


@pytest.mark.parametrize("check", [_creds.warn_if_missing, _creds.require_credentials])
def test_ngc_checks_do_not_export_hub_login(hf_file, monkeypatch, check):
    hf_file.write_text("unrelated-login")
    monkeypatch.setenv("NGC_API_KEY", "ngc-token")
    check("NGC_API_KEY")
    assert "HF_TOKEN" not in os.environ


@pytest.mark.parametrize("setting", ["HF_TOKEN_PATH", "HF_HOME", "HF_ENDPOINT", "XDG_CACHE_HOME"])
def test_custom_hub_scope_excludes_default_login(hf_file, monkeypatch, setting):
    hf_file.write_text("unrelated-login")
    monkeypatch.setenv(setting, "custom")
    _creds.load_credentials()
    assert "HF_TOKEN" not in os.environ


def test_custom_endpoint_token_is_not_sent_to_public_hub(monkeypatch):
    monkeypatch.setenv("HF_ENDPOINT", "https://mirror.invalid")
    monkeypatch.setenv("HF_TOKEN", "mirror-token")
    with patch.object(_creds, "_hf_token_status") as status:
        _creds.require_credentials("HF_TOKEN")
    status.assert_not_called()


class TestRequireCredentials:
    """require_credentials exits non-zero on a missing token; NEVER prompts."""

    @pytest.mark.parametrize("name", ["HF_TOKEN", "NGC_API_KEY"])
    def test_missing_token_exits(self, hf_file, capsys, name):
        with patch("getpass.getpass", side_effect=AssertionError("must not prompt")):
            with pytest.raises(SystemExit) as exc_info:
                _creds.require_credentials(name)
        assert exc_info.value.code == 2
        assert f"export {name}" in capsys.readouterr().err

    def test_allow_missing_downgrades_to_warning(self, hf_file, monkeypatch):
        with patch("getpass.getpass", side_effect=AssertionError("must not prompt")):
            _creds.require_credentials("HF_TOKEN", allow_missing=True)
        assert not os.environ.get("HF_TOKEN")

    def test_env_token_passes(self, hf_file, monkeypatch):
        monkeypatch.setenv("HF_TOKEN", "env_tok")
        _creds.require_credentials("HF_TOKEN")
        assert os.environ["HF_TOKEN"] == "env_tok"

    def test_hf_token_file_passes(self, hf_file, monkeypatch):
        hf_file.write_text("file_tok\n")
        _creds.require_credentials("HF_TOKEN")
        assert os.environ.get("HF_TOKEN") == "file_tok"

    def test_mixed_present_and_missing_exits(self, hf_file, monkeypatch, capsys):
        monkeypatch.setenv("HF_TOKEN", "env_tok")
        with pytest.raises(SystemExit) as exc_info:
            _creds.require_credentials("HF_TOKEN", "NGC_API_KEY")
        assert exc_info.value.code == 2
        err = capsys.readouterr().err
        assert "NGC API key" in err
        assert "HuggingFace token" not in err


class TestRejectedHFToken:
    """A present but Hub-rejected HF_TOKEN must fail with the real cause."""

    def test_rejected_env_token_exits_naming_env(self, hf_file, monkeypatch, capsys):
        monkeypatch.setenv("HF_TOKEN", "bad")
        monkeypatch.setattr(_creds, "_hf_token_status", lambda _token: "rejected")
        with pytest.raises(SystemExit) as exc:
            _creds.require_credentials("HF_TOKEN")
        assert exc.value.code == 2
        err = capsys.readouterr().err
        assert "rejected it (HTTP 401)" in err
        assert "environment variable" in err
        assert "bad" not in err

    def test_valid_file_token_is_suggested_when_env_shadows_it(self, hf_file, monkeypatch, capsys):
        hf_file.write_text("good")
        monkeypatch.setenv("HF_TOKEN", "bad")
        monkeypatch.setattr(_creds, "_hf_token_status", lambda t: "rejected" if t == "bad" else "valid")
        with pytest.raises(SystemExit):
            _creds.require_credentials("HF_TOKEN")
        assert "takes priority" in capsys.readouterr().err

    def test_rejected_file_token_names_file(self, hf_file, monkeypatch, capsys):
        hf_file.write_text("bad")
        monkeypatch.setattr(_creds, "_hf_token_status", lambda _token: "rejected")
        with pytest.raises(SystemExit):
            _creds.require_credentials("HF_TOKEN")
        assert str(hf_file) in capsys.readouterr().err

    def test_allow_missing_skips_validation(self, hf_file, monkeypatch):
        monkeypatch.setenv("HF_TOKEN", "bad")
        monkeypatch.setattr(_creds, "_hf_token_status", lambda _token: pytest.fail("validated"))
        _creds.require_credentials("HF_TOKEN", allow_missing=True)

    @pytest.mark.parametrize("value", ["1", "true", "YES", "on"])
    def test_offline_mode_skips_validation_without_http(self, hf_file, monkeypatch, value):
        monkeypatch.undo()  # exercise the real _hf_token_status
        monkeypatch.setenv("HF_HUB_OFFLINE", value)
        monkeypatch.setenv("HF_TOKEN", "bad")

        def fail_urlopen(*_a, **_k):
            pytest.fail("contacted the Hub in offline mode")
        monkeypatch.setattr(_creds.urllib.request, "urlopen", fail_urlopen)
        _creds.require_credentials("HF_TOKEN")

    @pytest.mark.parametrize(("outcome", "expected"), [
        (urllib.error.HTTPError("u", 401, "Unauthorized", {}, None), "rejected"),
        (urllib.error.HTTPError("u", 503, "Unavailable", {}, None), "unknown"),
        (urllib.error.URLError("offline"), "unknown"),
        (TimeoutError(), "unknown"),
        (None, "valid"),
    ])
    def test_status_classifies_hub_outcomes(self, monkeypatch, outcome, expected):
        monkeypatch.undo()  # restore the real _hf_token_status
        def fake_urlopen(*_a, **_k):
            if outcome is None:
                return contextlib.nullcontext()
            raise outcome
        monkeypatch.setattr(_creds.urllib.request, "urlopen", fake_urlopen)
        assert _creds._hf_token_status("tok") == expected

    def test_unknown_active_token_allows_startup(self, hf_file, monkeypatch):
        monkeypatch.setenv("HF_TOKEN", "tok")
        monkeypatch.setattr(_creds, "_hf_token_status", lambda _t: "unknown")
        _creds.require_credentials("HF_TOKEN")

    @pytest.mark.parametrize(("fallback_status", "expected", "forbidden"), [
        ("valid", "is valid, but", None),
        ("rejected", "rejected too", "is valid"),
        ("unknown", "validity is unknown", "is valid"),
    ])
    def test_fallback_claims_follow_validation(
            self, hf_file, monkeypatch, capsys, fallback_status, expected, forbidden):
        hf_file.write_text("fallback")
        monkeypatch.setenv("HF_TOKEN", "active")
        monkeypatch.setattr(_creds, "_hf_token_status",
                            lambda t: "rejected" if t == "active" else fallback_status)
        with pytest.raises(SystemExit) as exc:
            _creds.require_credentials("HF_TOKEN")
        assert exc.value.code == 2
        err = capsys.readouterr().err
        assert expected in err
        if forbidden:
            assert forbidden not in err


class TestWarnIfMissing:
    """warn_if_missing surfaces a missing token but NEVER prompts."""

    def test_missing_token_does_not_prompt(self, hf_file, monkeypatch):
        # If getpass were called this would raise; warn_if_missing must not call it.
        with patch("getpass.getpass", side_effect=AssertionError("must not prompt")):
            _creds.warn_if_missing("HF_TOKEN")
        assert not os.environ.get("HF_TOKEN")  # still unset, nothing saved

    def test_env_token_short_circuits(self, hf_file, monkeypatch):
        monkeypatch.setenv("HF_TOKEN", "env_tok")
        with patch("getpass.getpass", side_effect=AssertionError("must not prompt")):
            _creds.warn_if_missing("HF_TOKEN")
        assert os.environ.get("HF_TOKEN") == "env_tok"
