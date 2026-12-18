# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Configured voice construction, real adapters, and executable NIM selection."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
import yaml
from xr_ai_interaction import UserQuery
from xr_ai_models import load_models_config, load_models_config_from_dict
from xr_ai_models._openai_compat import OpenAICompatSTT
from xr_ai_runtime import Topic
from xr_ai_voice import VoiceAgent, _runtime, _session
from xr_ai_voice._processors import VadConfig
from xr_ai_voicegate import load_voice_gate_config

ROOT = Path(__file__).resolve().parents[1]


def test_factory_preserves_constructor_option_signature():
    import inspect

    constructor = dict(inspect.signature(VoiceAgent.__init__).parameters)
    factory = dict(inspect.signature(VoiceAgent.from_models).parameters)
    constructor.pop("self")
    constructor.pop("stt")
    constructor.pop("speaker_base_url")
    factory.pop("models")
    assert list(factory) == list(constructor)
    assert factory == constructor
    assert inspect.signature(VoiceAgent.__init__).return_annotation == "None"
    assert inspect.signature(VoiceAgent.from_models).return_annotation == "VoiceAgent"


def gate(tmp_path):
    path = tmp_path / "voice.yaml"
    path.write_text(yaml.safe_dump({"mode": "conversation", "speaker": {"diagnostics": True}}))
    return load_voice_gate_config(path)


def options(voice_gate):
    return dict(query_topic=Topic("test.factory", UserQuery),
                tts=SimpleNamespace(close=AsyncMock()), vad=VadConfig(), voice_gate=voice_gate)


SPEAKER = {"adapter": {"preset": "speaker_stt"}, "endpoint": {"base_url": "http://127.0.0.1:8102"}}
BATCH = {"adapter": {"preset": "parakeet_stt"}, "endpoint": {"base_url": "http://localhost:8103"}}


async def test_speaker_entry_selects_speaker_asr_without_batch_client(tmp_path, monkeypatch):
    models = load_models_config_from_dict({"speaker_stt": SPEAKER})
    monkeypatch.setattr(_runtime, "make_stt", lambda *_a: pytest.fail("batch dependency constructed"))
    monkeypatch.setattr(_session, "HubVoiceTransport", lambda: pytest.fail("media allocated"))
    voice = VoiceAgent.from_models(models=models, **options(gate(tmp_path)))
    assert voice._session.stt is None
    assert voice._session.speaker_base_url == "http://127.0.0.1:8102"
    assert voice._session._transport is None
    await voice._session.close()


async def test_stt_entry_selects_real_batch_client(tmp_path):
    models = load_models_config_from_dict({"stt": BATCH})
    voice = VoiceAgent.from_models(models=models, **options(gate(tmp_path)))
    assert isinstance(voice._session.stt, OpenAICompatSTT)
    assert voice._session.speaker_base_url is None
    await voice._session.close()


@pytest.mark.parametrize("entries, message", [
    ({}, "neither of 'speaker_stt' and 'stt'"),
    ({"stt": BATCH, "speaker_stt": SPEAKER}, "both of 'speaker_stt' and 'stt'"),
    ({"speaker_stt": BATCH}, "'speaker_stt' must use the speaker_stt preset"),
])
def test_factory_needs_exactly_one_speech_input_before_media(tmp_path, monkeypatch, entries, message):
    monkeypatch.setattr(_runtime, "make_stt", lambda *_a: pytest.fail("batch dependency constructed"))
    monkeypatch.setattr(_session, "HubVoiceTransport", lambda: pytest.fail("media allocated"))
    with pytest.raises(ValueError, match=message):
        VoiceAgent.from_models(models=load_models_config_from_dict(entries), **options(gate(tmp_path)))


def test_factory_wrong_role_and_invalid_capacity_fail_before_client(tmp_path, monkeypatch):
    models = load_models_config(ROOT / "deployment/nim/models.yaml")
    models.entries["stt"] = models.entries["tts"]
    with pytest.raises(TypeError, match="STTSpec"):
        VoiceAgent.from_models(models=models, **options(gate(tmp_path)))
    monkeypatch.setattr(_runtime, "make_stt", lambda *_a: pytest.fail("client allocated"))
    with pytest.raises(ValueError, match="positive"):
        VoiceAgent.from_models(models=models, response_capacity=0, **options(gate(tmp_path)))


@pytest.mark.parametrize("sample, model_file", [
    ("simple-vlm-example", "models.json"),
    ("tea-making-sample", "models.local.json"),
])
async def test_documented_nim_switch_preserves_first_backup_and_restores_active_preset(
    tmp_path, sample, model_file,
):
    import json
    import re
    import shutil
    import subprocess
    import sys

    from xr_ai_models._riva_grpc import RivaSTT

    relative = Path("agent-samples") / sample / "yaml"
    target = tmp_path / relative
    shutil.copytree(ROOT / relative, target)
    local_models = json.loads((target / model_file).read_text())
    local_models["models"]["vlm"]["endpoint"]["base_url"] = "http://localhost:9990"
    (target / model_file).write_text(json.dumps(local_models))
    model_original = (target / model_file).read_bytes()
    gate_original = (target / "voice_gate.yaml").read_bytes()
    source = tmp_path / "models.nim.yaml"
    shutil.copy(ROOT / "deployment/nim/models.yaml", source)
    backup_dir = tmp_path / "local-backup"
    docs = (ROOT / "docs/source/guides/deploying-with-nim.md").read_text()
    code = re.search(r"python - <<'PYTHON'\n(.*?)\nPYTHON", docs, re.S).group(1)
    restore = re.search(r"```bash\n(cp /tmp/simple-vlm.local-backup/.*?)\nuv run", docs, re.S).group(1)
    def adapt(text):
        return (text.replace("/tmp/models.nim.yaml", str(source))
                .replace("/tmp/simple-vlm.local-backup", str(backup_dir))
                .replace("agent-samples/simple-vlm-example/yaml/models.json", str(relative / model_file))
                .replace(str(backup_dir / "models.json"), str(backup_dir / model_file)))
    code, restore = adapt(code), adapt(restore)
    # Run the actual recipe, adapting only sample selection and temporary paths.
    subprocess.run([sys.executable, "-c", code], cwd=tmp_path, check=True)
    if sample == "tea-making-sample":
        switched = json.loads((target / model_file).read_text())
        assert switched["models"]["decision"] == local_models["models"]["decision"]
    models = load_models_config(target / model_file)
    assert "speaker_stt" not in models.entries
    # Speech input is a models.json choice; the voice-gate YAML is left untouched.
    selected = load_voice_gate_config(target / "voice_gate.yaml")
    assert (target / "voice_gate.yaml").read_bytes() == gate_original
    voice = VoiceAgent.from_models(models=models, **options(selected))
    assert isinstance(voice._session.stt, RivaSTT)
    await voice._session.close()
    switched_models = (target / model_file).read_bytes()
    repeated = subprocess.run([sys.executable, "-c", code], cwd=tmp_path, capture_output=True)
    assert repeated.returncode != 0 and b"FileExistsError" in repeated.stderr
    assert (backup_dir / model_file).read_bytes() == model_original
    assert (target / model_file).read_bytes() == switched_models
    # Execute the documented restore copies, without starting inference services.
    subprocess.run(["bash", "-eu", "-c", restore], cwd=tmp_path, check=True)
    assert (target / model_file).read_bytes() == model_original
    restored = VoiceAgent.from_models(models=load_models_config(target / model_file), **options(selected))
    assert restored._session.stt is None
    assert restored._session.speaker_base_url == "http://127.0.0.1:8102"
    await restored._session.close()


def test_speaker_preset_under_the_batch_name_explains_the_entry_name(tmp_path):
    with pytest.raises(ValueError, match="named 'speaker_stt'"):
        VoiceAgent.from_models(models=load_models_config_from_dict({"stt": SPEAKER}), **options(gate(tmp_path)))
