# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for the Pocket TTS service wrapper."""
from __future__ import annotations

import asyncio
import importlib.util
import io
import json
import os
import sys
import threading
import wave
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import numpy as np
import pytest
import yaml
from _helpers_hf import COMMIT, block_network, cache_file, no_hub_credentials, use_hub_cache

from _helpers_subprocess import pick_free_port

_REPO_ROOT = Path(__file__).resolve().parents[1]
_PROJECT = _REPO_ROOT / "services" / "pocket-tts"
_REFERENCE_CONFIG = _PROJECT / "pocket_tts_server" / "default.yaml"
sys.path.insert(0, str(_PROJECT))


def _write_fake_pocket_config(package: Path) -> None:
    """Add the config modules the server reads to resolve cached artifacts."""
    (package / "utils").mkdir()
    (package / "utils" / "__init__.py").write_text("")
    (package / "utils" / "config.py").write_text(
        "from pathlib import Path\n"
        "CONFIGS_DIR = Path(__file__).parent.parent / 'config'\n"
    )
    (package / "utils" / "utils.py").write_text(
        "def get_predefined_voice(language, name):\n"
        f"    return f'hf://kyutai/voices/{{language}}/{{name}}.safetensors@{COMMIT}'\n"
    )
    (package / "config").mkdir()
    (package / "config" / "english.yaml").write_text(
        yaml.safe_dump(
            {
                "weights_path": f"hf://kyutai/gated/model.safetensors@{COMMIT}",
                "weights_path_without_voice_cloning": (
                    f"hf://kyutai/open/model.safetensors@{COMMIT}"
                ),
                "default_temperature": 0.3,
                "flow_lm": {
                    "lookup_table": {
                        "tokenizer_path": f"hf://kyutai/open/tokenizer.model@{COMMIT}",
                    },
                },
            }
        )
    )


def _load_main_module():
    spec = importlib.util.spec_from_file_location(
        "pocket_tts_server.__main__",
        _PROJECT / "pocket_tts_server" / "__main__.py",
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _FakeTensor:
    def __init__(self, values) -> None:
        self._values = np.asarray(values)

    def reshape(self, *shape):
        return _FakeTensor(self._values.reshape(*shape))

    def clamp(self, minimum, maximum):
        return _FakeTensor(np.clip(self._values, minimum, maximum))

    def __mul__(self, scale):
        return _FakeTensor(self._values * scale)

    def short(self):
        return _FakeTensor(self._values.astype(np.int16))

    def detach(self):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return self._values


class _FakeModel:
    sample_rate = 24000
    has_voice_cloning = True

    def __init__(self) -> None:
        self.generated: list[tuple[object, str]] = []
        self.placements: list[str] = []

    def to(self, device: str) -> None:
        self.placements.append(device)

    def get_state_for_audio_prompt(self, voice: str) -> object:
        return {"voice": voice}

    def generate_audio(self, state: object, text: str) -> _FakeTensor:
        self.generated.append((state, text))
        return _FakeTensor([-2.0, -0.5, 0.5, 2.0])

    def generate_audio_stream(self, state: object, text: str):
        self.generated.append((state, text))
        yield _FakeTensor([-0.5, 0.5])
        yield _FakeTensor([-1.0, 1.0])


def _loaded_backend(module, monkeypatch: pytest.MonkeyPatch):
    model = _FakeModel()
    load_model = Mock(return_value=model)
    monkeypatch.setitem(
        sys.modules,
        "pocket_tts",
        SimpleNamespace(TTSModel=SimpleNamespace(load_model=load_model)),
    )
    monkeypatch.setattr(module, "_cached_artifacts", lambda *_args: None)
    backend = module._PocketTTSBackend("bill_boerst", "english", "cpu")
    backend._ensure_loaded()
    return backend, model, load_model


@pytest.fixture()
def cached_pocket(tmp_path, monkeypatch):
    """Pocket TTS stand-in whose shipped config references Hub artifacts."""
    package = tmp_path / "packages" / "pocket_tts"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("")
    _write_fake_pocket_config(package)
    for name in [m for m in sys.modules if m.split(".")[0] == "pocket_tts"]:
        monkeypatch.delitem(sys.modules, name)
    monkeypatch.syspath_prepend(str(package.parent))
    import pocket_tts

    model = _FakeModel()
    loads: list[dict] = []

    def load_model(*, language=None, config=None):
        # The server deletes its generated config after loading.
        loads.append(
            {"language": language, "config": config and yaml.safe_load(Path(config).read_text())}
        )
        return model

    monkeypatch.setattr(
        pocket_tts, "TTSModel", SimpleNamespace(load_model=load_model), raising=False
    )
    cache = use_hub_cache(monkeypatch, tmp_path / "hub")
    return SimpleNamespace(cache=cache, model=model, loads=loads)


def _cache_pocket_file(cache: Path, uri: str) -> Path:
    path, _, commit = uri.removeprefix("hf://").partition("@")
    owner, name, filename = path.split("/", 2)
    return cache_file(cache, f"{owner}/{name}", filename, revision=None, commit=commit)


_GATED = f"hf://kyutai/gated/model.safetensors@{COMMIT}"
_UNGATED = f"hf://kyutai/open/model.safetensors@{COMMIT}"
_TOKENIZER = f"hf://kyutai/open/tokenizer.model@{COMMIT}"
_VOICE = f"hf://kyutai/voices/english/bill_boerst.safetensors@{COMMIT}"


@pytest.mark.parametrize("gated", [False, True])
async def test_cached_artifacts_load_without_network(cached_pocket, monkeypatch, gated):
    module = _load_main_module()
    uris = (_UNGATED, _TOKENIZER, _VOICE) + ((_GATED,) if gated else ())
    paths = {uri: _cache_pocket_file(cached_pocket.cache, uri) for uri in uris}
    attempts = block_network(monkeypatch)
    backend = module._PocketTTSBackend("bill_boerst", "english", "cpu")
    backend._ensure_loaded()
    [load] = cached_pocket.loads
    config = load["config"]
    assert load["language"] is None
    assert config["weights_path"] == str(paths[_GATED if gated else _UNGATED])
    assert "weights_path_without_voice_cloning" not in config
    assert config["flow_lm"]["lookup_table"]["tokenizer_path"] == str(paths[_TOKENIZER])
    assert config["default_temperature"] == 0.3
    assert backend._voice_state == {"voice": paths[_VOICE]}
    assert cached_pocket.model.has_voice_cloning is gated
    assert attempts == []


async def test_partial_cache_falls_back_to_pocket_downloads(cached_pocket, monkeypatch) -> None:
    monkeypatch.setenv("HF_TOKEN", "test-token")
    module = _load_main_module()
    for uri in (_UNGATED, _TOKENIZER):
        _cache_pocket_file(cached_pocket.cache, uri)
    backend = module._PocketTTSBackend("bill_boerst", "english", "cpu")

    backend._ensure_loaded()

    assert cached_pocket.loads == [{"language": "english", "config": None}]
    assert backend._voice_state == {"voice": "bill_boerst"}


async def test_explicit_offline_miss_names_missing_artifact(
    cached_pocket, monkeypatch
) -> None:
    module = _load_main_module()
    use_hub_cache(monkeypatch, cached_pocket.cache, offline=True)
    for uri in (_UNGATED, _TOKENIZER):
        _cache_pocket_file(cached_pocket.cache, uri)
    backend = module._PocketTTSBackend("bill_boerst", "english", "cpu")

    with pytest.raises(RuntimeError, match="HF_HUB_OFFLINE") as raised:
        backend._ensure_loaded()

    assert _VOICE in str(raised.value)
    assert cached_pocket.loads == []


def test_default_config_selects_cc0_voice() -> None:
    config = yaml.safe_load(_REFERENCE_CONFIG.read_text())
    assert config["voice"] == "bill_boerst"
    assert config["language"] == "english"
    assert config["port"] == 8105


async def test_backend_loads_selected_model_and_voice(monkeypatch) -> None:
    module = _load_main_module()
    backend, _model, load_model = _loaded_backend(module, monkeypatch)

    assert backend.ready
    assert backend.sample_rate == 24000
    load_model.assert_called_once_with(language="english")


async def test_backend_auto_selects_cuda_and_warms_up(monkeypatch) -> None:
    module = _load_main_module()
    model = _FakeModel()
    monkeypatch.setitem(
        sys.modules,
        "torch",
        SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: True)),
    )
    monkeypatch.setitem(
        sys.modules,
        "pocket_tts",
        SimpleNamespace(
            TTSModel=SimpleNamespace(load_model=Mock(return_value=model)),
        ),
    )
    monkeypatch.setattr(module, "_cached_artifacts", lambda *_args: None)
    backend = module._PocketTTSBackend("bill_boerst", "english", "auto")

    backend.warmup()

    assert backend._device == "cuda"
    assert model.placements == ["cuda"]
    assert model.generated == [({"voice": "bill_boerst"}, "Ready.")]


@pytest.mark.parametrize(
    ("device", "cuda_available", "message"),
    (
        ("cuda", False, "CUDA is unavailable"),
        ("tpu", True, "must be 'cpu', 'cuda', or 'auto'"),
    ),
)
async def test_backend_rejects_unavailable_or_invalid_device(
    device: str,
    cuda_available: bool,
    message: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = _load_main_module()
    monkeypatch.setitem(
        sys.modules,
        "torch",
        SimpleNamespace(
            cuda=SimpleNamespace(is_available=lambda: cuda_available),
        ),
    )
    monkeypatch.setitem(
        sys.modules,
        "pocket_tts",
        SimpleNamespace(TTSModel=SimpleNamespace(load_model=Mock())),
    )
    backend = module._PocketTTSBackend("bill_boerst", "english", device)

    with pytest.raises((RuntimeError, ValueError), match=message):
        backend._ensure_loaded()


async def test_backend_returns_wav_and_pcm(monkeypatch) -> None:
    module = _load_main_module()
    backend, model, _load_model = _loaded_backend(module, monkeypatch)

    pcm = backend.synthesize("Hello", "pcm")
    wav = backend.synthesize("Hello", "wav")

    expected_pcm = np.array([-32767, -16383, 16383, 32767], dtype=np.int16).tobytes()
    assert pcm == expected_pcm
    with wave.open(io.BytesIO(wav), "rb") as wav_file:
        assert wav_file.getframerate() == 24000
        assert wav_file.getnchannels() == 1
        assert wav_file.getsampwidth() == 2
        assert wav_file.readframes(4) == pcm
    assert len(model.generated) == 2


async def test_backend_streams_pcm(monkeypatch) -> None:
    module = _load_main_module()
    backend, model, _load_model = _loaded_backend(module, monkeypatch)

    chunks = list(backend.stream("Hello"))

    assert chunks == [
        np.array([-16383, 16383], dtype=np.int16).tobytes(),
        np.array([-32767, 32767], dtype=np.int16).tobytes(),
    ]
    assert len(model.generated) == 1


def test_cancelled_stream_drains_before_next_request() -> None:
    module = _load_main_module()
    draining = threading.Event()
    release = threading.Event()
    second_attempted = threading.Event()
    second_started = threading.Event()

    class BlockingModel(_FakeModel):
        def generate_audio_stream(self, state: object, text: str):
            if text == "first":
                yield _FakeTensor([-0.5, 0.5])
                draining.set()
                release.wait(timeout=5)
                yield _FakeTensor([-1.0, 1.0])
                return
            second_started.set()
            yield _FakeTensor([-0.25, 0.25])

    model = BlockingModel()
    backend = module._PocketTTSBackend("bill_boerst", "english")
    backend._model = model
    backend._voice_state = {"voice": "bill_boerst"}
    cancelled = threading.Event()
    first_stream = backend.stream("first", cancelled)
    assert next(first_stream)

    cancelled.set()
    close_thread = threading.Thread(target=first_stream.close)
    close_thread.start()
    assert draining.wait(timeout=1)

    second_chunks: list[bytes] = []

    def run_second_request() -> None:
        second_attempted.set()
        second_chunks.extend(backend.stream("second"))

    second_thread = threading.Thread(target=run_second_request)
    second_thread.start()
    assert second_attempted.wait(timeout=1)
    overlapped = second_started.wait(timeout=0.1)
    release.set()
    close_thread.join(timeout=1)
    second_thread.join(timeout=1)

    assert not overlapped
    assert not close_thread.is_alive()
    assert not second_thread.is_alive()
    assert second_chunks


async def test_backend_returns_valid_empty_wav(monkeypatch) -> None:
    module = _load_main_module()
    backend, model, _load_model = _loaded_backend(module, monkeypatch)

    wav = backend.synthesize("   ")

    with wave.open(io.BytesIO(wav), "rb") as wav_file:
        assert wav_file.getnframes() == 0
        assert wav_file.getframerate() == 24000
    assert model.generated == []


async def test_backend_rejects_unknown_response_format(monkeypatch) -> None:
    module = _load_main_module()
    backend, _model, _load_model = _loaded_backend(module, monkeypatch)

    with pytest.raises(ValueError, match="response_format"):
        backend.synthesize("Hello", "mp3")


async def test_backend_rejects_unknown_voice_before_model_load(monkeypatch) -> None:
    module = _load_main_module()
    load_model = Mock()
    monkeypatch.setitem(
        sys.modules,
        "pocket_tts",
        SimpleNamespace(TTSModel=SimpleNamespace(load_model=load_model)),
    )
    backend = module._PocketTTSBackend("bill_boerts", "english")

    with pytest.raises(ValueError, match="unsupported Pocket TTS voice"):
        backend._ensure_loaded()

    load_model.assert_not_called()


async def test_cancelled_queued_synthesis_skips_generation(monkeypatch) -> None:
    module = _load_main_module()
    backend, model, _load_model = _loaded_backend(module, monkeypatch)
    cancelled = threading.Event()
    cancelled.set()

    with pytest.raises(module._SynthesisCancelled):
        backend.synthesize("abandoned sentence", cancelled=cancelled)

    assert model.generated == []


async def test_http_contract_and_error_mapping(monkeypatch, tmp_path) -> None:
    from fastapi import HTTPException

    module = _load_main_module()
    app, backend = module._build_app({"voice": "bill_boerst", "device": "cpu"}, tmp_path)
    routes = {route.path: route for route in app.routes}

    async def run_inline(_executor, function, *args):
        return function(*args)

    monkeypatch.setattr(asyncio.get_running_loop(), "run_in_executor", run_inline)

    with pytest.raises(HTTPException) as health_error:
        routes["/health"].endpoint()
    assert health_error.value.status_code == 503

    backend._model = SimpleNamespace(sample_rate=24000)
    assert routes["/health"].endpoint() == {
        "status": "ok",
        "service": "pocket_tts_server",
    }
    backend.synthesize = Mock(return_value=b"RIFFtest")
    request = SimpleNamespace(is_disconnected=AsyncMock(return_value=False))
    speech_request = SimpleNamespace(
        input="Hello",
        response_format="wav",
        stream=False,
    )
    response = await routes["/v1/audio/speech"].endpoint(speech_request, request)
    assert response.status_code == 200
    assert response.body == b"RIFFtest"
    assert response.media_type == "audio/wav"

    backend.synthesize.side_effect = ValueError("unsupported format")
    speech_request.response_format = "mp3"
    with pytest.raises(HTTPException) as format_error:
        await routes["/v1/audio/speech"].endpoint(speech_request, request)
    assert format_error.value.status_code == 400
    assert format_error.value.detail == "unsupported format"


async def test_http_streams_pcm_chunks(tmp_path) -> None:
    module = _load_main_module()
    app, backend = module._build_app({"voice": "bill_boerst", "device": "cpu"}, tmp_path)
    route = next(route for route in app.routes if route.path == "/v1/audio/speech")
    backend._model = SimpleNamespace(sample_rate=24000)
    backend.stream = Mock(
        return_value=(chunk for chunk in (b"\x01\x00", b"\x02\x00"))
    )
    request = SimpleNamespace(is_disconnected=AsyncMock(return_value=False))
    speech_request = SimpleNamespace(
        input="Hello",
        response_format="pcm",
        stream=True,
    )

    response = await route.endpoint(speech_request, request)
    chunks = [chunk async for chunk in response.body_iterator]

    assert chunks == [b"\x01\x00", b"\x02\x00"]
    assert response.media_type == "audio/pcm"
    assert response.headers["x-audio-sample-rate"] == "24000"
    assert response.headers["x-audio-channels"] == "1"
    backend.stream.assert_called_once()


async def test_http_rejects_non_pcm_stream(tmp_path) -> None:
    from fastapi import HTTPException

    module = _load_main_module()
    app, backend = module._build_app({"voice": "bill_boerst", "device": "cpu"}, tmp_path)
    route = next(route for route in app.routes if route.path == "/v1/audio/speech")
    request = SimpleNamespace(is_disconnected=AsyncMock(return_value=False))
    speech_request = SimpleNamespace(
        input="Hello",
        response_format="wav",
        stream=True,
    )

    with pytest.raises(HTTPException) as error:
        await route.endpoint(speech_request, request)

    assert error.value.status_code == 400
    assert "response_format 'pcm'" in error.value.detail
    assert not backend.ready


async def test_http_maps_stream_failure_before_response_headers(tmp_path) -> None:
    from fastapi import HTTPException

    module = _load_main_module()
    app, backend = module._build_app({"voice": "bill_boerst", "device": "cpu"}, tmp_path)
    route = next(route for route in app.routes if route.path == "/v1/audio/speech")
    backend._model = SimpleNamespace(sample_rate=24000)

    backend.stream = Mock(side_effect=ValueError("bad streaming input"))
    request = SimpleNamespace(is_disconnected=AsyncMock(return_value=False))
    speech_request = SimpleNamespace(
        input="Hello",
        response_format="pcm",
        stream=True,
    )

    with pytest.raises(HTTPException) as error:
        await route.endpoint(speech_request, request)

    assert error.value.status_code == 400
    assert error.value.detail == "bad streaming input"


async def test_http_cancellation_under_load_does_not_deadlock(tmp_path) -> None:
    module = _load_main_module()
    app, backend = module._build_app({"voice": "bill_boerst", "device": "cpu"}, tmp_path)
    route = next(route for route in app.routes if route.path == "/v1/audio/speech")
    backend._model = SimpleNamespace(sample_rate=24000)
    started = threading.Event()
    release = threading.Event()
    closed = threading.Event()
    stream_calls = 0

    def blocking_stream(_text: str, _cancelled: threading.Event):
        nonlocal stream_calls
        stream_calls += 1
        try:
            yield b"\x01\x00"
            started.set()
            release.wait(timeout=5)
            yield b"\x02\x00"
        finally:
            closed.set()

    backend.stream = blocking_stream
    request = SimpleNamespace(is_disconnected=AsyncMock(return_value=False))
    speech_request = SimpleNamespace(
        input="Hello",
        response_format="pcm",
        stream=True,
    )
    response = await route.endpoint(speech_request, request)
    assert await response.body_iterator.__anext__() == b"\x01\x00"
    assert await asyncio.to_thread(started.wait, 1)
    read_task = asyncio.create_task(response.body_iterator.__anext__())
    await asyncio.sleep(0)

    read_task.cancel()
    await asyncio.sleep(0)
    read_task.cancel()
    queued = [
        asyncio.create_task(route.endpoint(speech_request, request))
        for _ in range(15)
    ]
    await asyncio.sleep(0.01)
    for task in queued:
        task.cancel()

    assert not read_task.done()
    release.set()

    results = await asyncio.wait_for(
        asyncio.gather(read_task, *queued, return_exceptions=True),
        timeout=2,
    )
    assert all(isinstance(result, asyncio.CancelledError) for result in results)
    assert closed.is_set()
    assert stream_calls == 1


async def test_asgi_disconnect_shields_blocked_stream_cleanup(
    tmp_path,
    monkeypatch,
) -> None:
    module = _load_main_module()
    app, backend = module._build_app({"voice": "bill_boerst", "device": "cpu"}, tmp_path)
    backend._model = SimpleNamespace(sample_rate=24000)
    started = threading.Event()
    release = threading.Event()
    closed = threading.Event()

    def blocking_stream(_text: str, _cancelled: threading.Event):
        try:
            yield b"\x01\x00"
            started.set()
            release.wait(timeout=5)
            yield b"\x02\x00"
        finally:
            closed.set()

    backend.stream = blocking_stream
    real_shield = asyncio.shield
    shield_calls = 0

    def counting_shield(awaitable):
        nonlocal shield_calls
        shield_calls += 1
        return real_shield(awaitable)

    monkeypatch.setattr(module.asyncio, "shield", counting_shield)
    body = json.dumps({
        "input": "Hello",
        "response_format": "pcm",
        "stream": True,
    }).encode()
    receive_count = 0

    async def receive() -> dict:
        nonlocal receive_count
        receive_count += 1
        if receive_count == 1:
            return {"type": "http.request", "body": body, "more_body": False}
        if receive_count == 2:
            return {"type": "http.request", "body": b"", "more_body": False}
        assert await asyncio.to_thread(started.wait, 1)
        return {"type": "http.disconnect"}

    sent: list[dict] = []

    async def send(message: dict) -> None:
        sent.append(message)

    scope = {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": "2.3"},
        "http_version": "1.1",
        "scheme": "http",
        "method": "POST",
        "root_path": "",
        "path": "/v1/audio/speech",
        "raw_path": b"/v1/audio/speech",
        "query_string": b"",
        "headers": [
            (b"host", b"testserver"),
            (b"content-type", b"application/json"),
            (b"content-length", str(len(body)).encode()),
        ],
        "client": ("127.0.0.1", 1234),
        "server": ("testserver", 80),
    }
    app_task = asyncio.create_task(app(scope, receive, send))
    assert await asyncio.to_thread(started.wait, 1)
    await asyncio.sleep(0.02)

    assert not app_task.done()
    assert shield_calls < 10

    release.set()
    await asyncio.wait_for(app_task, timeout=1)
    assert closed.is_set()
    assert any(message["type"] == "http.response.start" for message in sent)


async def test_scopes_hugging_face_cache_to_model_cache(tmp_path, monkeypatch) -> None:
    module = _load_main_module()
    model_cache = tmp_path / "models"
    monkeypatch.delenv("HF_HOME", raising=False)
    monkeypatch.delenv("HF_XET_CACHE", raising=False)
    monkeypatch.delenv("HF_XET_HIGH_PERFORMANCE", raising=False)
    monkeypatch.setitem(module.sys.modules, "uvicorn", Mock())

    def check_environment(_cfg: dict, resolved_cache: Path):
        assert resolved_cache == model_cache
        assert os.environ["HF_HOME"] == str(model_cache / "pocket" / "huggingface")
        assert os.environ["HF_XET_CACHE"] == str(model_cache / "pocket" / "xet")
        assert os.environ["HF_XET_HIGH_PERFORMANCE"] == "1"
        raise RuntimeError("environment checked")

    monkeypatch.setattr(module, "_build_app", check_environment)
    with pytest.raises(RuntimeError, match="environment checked"):
        await module._run(
            {"voice": "bill_boerst", "port": pick_free_port(), "model_cache": str(model_cache)},
            tmp_path,
        )


async def test_startup_timeout_does_not_wait_for_cuda_warmup(
    tmp_path,
    monkeypatch,
) -> None:
    module = _load_main_module()
    release = threading.Event()
    backend = Mock()
    backend.warmup.side_effect = lambda: release.wait(timeout=1)
    monkeypatch.setitem(module.sys.modules, "uvicorn", Mock())
    monkeypatch.setattr(
        module,
        "_build_app",
        lambda _cfg, _model_cache: (Mock(), backend),
    )

    try:
        with pytest.raises(TimeoutError, match="within 0.01 seconds"):
            await module._run(
                {"voice": "bill_boerst", "port": pick_free_port(), "startup_timeout_s": 0.01},
                tmp_path,
            )
    finally:
        release.set()


async def test_load_and_warmup_share_daemon_thread() -> None:
    module = _load_main_module()
    calls: list[tuple[str, bool, str]] = []

    class Backend:
        def _ensure_loaded(self) -> None:
            thread = threading.current_thread()
            calls.append(("load", thread.daemon, thread.name))

        def warmup(self) -> None:
            thread = threading.current_thread()
            calls.append(("warmup", thread.daemon, thread.name))

    await module._load_backend(Backend())

    assert calls == [
        ("load", True, "pocket-model-loader"),
        ("warmup", True, "pocket-model-loader"),
    ]


async def test_startup_timeout_cancels_server_that_never_starts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = _load_main_module()
    ready_file = tmp_path / "ready"
    backend = Mock()

    class NeverStartedServer:
        started = False
        cancelled = False

        async def serve(self, *, sockets) -> None:
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                self.cancelled = True
                raise

    server = NeverStartedServer()
    uvicorn = Mock()
    uvicorn.Server.return_value = server
    monkeypatch.setitem(module.sys.modules, "uvicorn", uvicorn)
    monkeypatch.setattr(
        module,
        "_build_app",
        lambda _cfg, _model_cache: (Mock(), backend),
    )

    async def loaded(_backend: object) -> None:
        pass

    # Loading runs on a thread whose start-up time varies; skip it so the
    # timeout always lands while the server is serving.
    monkeypatch.setattr(module, "_load_backend", loaded)

    with pytest.raises(TimeoutError, match="within 0.01 seconds"):
        await module._run(
            {"voice": "bill_boerst", "port": pick_free_port(), "startup_timeout_s": 0.01},
            tmp_path,
            ready_file,
        )

    assert server.cancelled
    assert not ready_file.exists()


@pytest.mark.parametrize("error", [TimeoutError("timed out"), OSError("bind failed")])
async def test_serve_translates_startup_errors(
    error: Exception,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = _load_main_module()

    def fail(coroutine) -> None:
        coroutine.close()
        raise error

    monkeypatch.setattr(module, "setup_logging", lambda *_args: None)
    monkeypatch.setattr(module.asyncio, "run", fail)
    monkeypatch.setattr(module.sys, "argv", ["pocket_tts_server"])

    with pytest.raises(SystemExit, match=rf"\[pocket_tts_server\] {error}") as exc:
        module.run()

    assert exc.value.__cause__ is None


async def test_missing_credentials_stop_before_pocket_download(cached_pocket, monkeypatch, tmp_path):
    no_hub_credentials(monkeypatch, tmp_path)
    with pytest.raises(RuntimeError, match="HF_TOKEN"):
        _load_main_module()._cached_artifacts("english", "bill_boerst")
    assert cached_pocket.loads == []
