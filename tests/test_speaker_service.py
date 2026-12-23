# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Private speaker-service HTTP identity and WebSocket stream contract."""

from __future__ import annotations

import asyncio
import json
import os
import threading
from dataclasses import asdict
from types import SimpleNamespace

import httpx
import pytest
from fastapi.testclient import TestClient
from speaker_stt import __main__ as service
from speaker_stt import _inference
from starlette.websockets import WebSocketDisconnect
from websockets.asyncio.client import connect
from xr_ai_voicegate._speaker import _SpeakerConfig

from _helpers_subprocess import pick_free_port

_CFG = {
    "host": "127.0.0.1",
    "port": 8102,
    "asr_model": "test-asr",
    "diar_model": "test-diar",
}


@pytest.fixture(autouse=True)
def _restore_model_environment(monkeypatch):
    for name in ("HF_HOME", "NEMO_CACHE_DIR", "HF_XET_HIGH_PERFORMANCE", "NEMO_LOGGING_LEVEL"):
        if name in os.environ:
            monkeypatch.setenv(name, os.environ[name])
        else:
            monkeypatch.delenv(name, raising=False)


class _Session:
    def __init__(self):
        self.count = 0

    def _feed(self, audio):
        self.count += 1
        return [{"kind": "transcript", "text": str(self.count)}]


def _models(factory=_Session):
    return SimpleNamespace(_session=lambda cfg, *, audio_origin_us: factory())


def _opening(*, audio_origin_us=1):
    return {"audio_origin_us": audio_origin_us, "config": asdict(_SpeakerConfig())}


def test_speaker_config_requires_an_http_origin():
    assert _SpeakerConfig().base_url == "http://127.0.0.1:8102"
    assert _SpeakerConfig._from_yaml({"enabled": True, "base_url": "http://localhost:8123"})
    assert _SpeakerConfig._from_yaml({"enabled": True, "base_url": "http://speaker.example:8123"})
    for base_url in (
        "https://127.0.0.1:8102",
        "http://127.0.0.1:8102/path",
        "http://127.0.0.1",
    ):
        with pytest.raises(ValueError, match="HTTP origin"):
            _SpeakerConfig._from_yaml({"enabled": True, "base_url": base_url})


@pytest.mark.parametrize("host", ["", 7])
def test_service_rejects_invalid_bind_hosts(host):
    with pytest.raises(ValueError, match="hostname or address"):
        service._base_url({"host": host, "port": 8102})


def test_service_allows_an_operator_selected_bind_host():
    assert service._base_url({"host": "0.0.0.0", "port": 8102}) == "http://127.0.0.1:8102"
    assert service._base_url({"host": "::", "port": 8102}) == "http://[::1]:8102"


def test_sessions_isolate_decoder_state_and_close_idempotently():
    server = service._Server(_models())
    first = server._open(_opening())
    second = server._open(_opening())
    assert server._audio(first, bytes(640))[0]["text"] == "1"
    assert server._audio(second, bytes(640))[0]["text"] == "1"
    assert server._audio(first, bytes(640))[0]["text"] == "2"
    for _ in range(2):
        server._close(first)
    assert list(server.sessions) == [second]


def test_connected_session_retains_capacity_until_explicit_close():
    server = service._Server(_models(), max_sessions=1)
    first = server._open(_opening())
    with pytest.raises(ValueError, match="capacity"):
        server._open(_opening())
    assert server._audio(first, bytes(640))[0]["text"] == "1"
    server._close(first)
    assert server._open(_opening()) in server.sessions


@pytest.mark.parametrize("audio", ["pcm", bytes(32002)])
def test_invalid_audio_fails_before_inference(audio):
    server = service._Server(_models())
    session = server._open(_opening())
    with pytest.raises(ValueError, match="one second"):
        server._audio(session, audio)
    assert server.sessions[session].count == 0


@pytest.mark.parametrize("audio_origin_us", [None, -1, True, 1.5, "1"])
def test_open_requires_nonnegative_integer_audio_origin(audio_origin_us):
    server = service._Server(_models())
    with pytest.raises(ValueError, match="origin timestamp"):
        server._open(_opening(audio_origin_us=audio_origin_us))
    assert not server.sessions


def test_inference_failure_revokes_session():
    class Failing:
        def _feed(self, _audio):
            raise ValueError("model failure")

    server = service._Server(_models(Failing))
    session = server._open(_opening())
    with pytest.raises(ValueError, match="model failure"):
        server._audio(session, bytes(640))
    assert not server.sessions


def test_http_identity_models_and_websocket_session_lifecycle():
    server = service._Server(_models())
    app = service._build_app(server, _CFG)
    with TestClient(app) as client:
        health = client.get("/health").json()
        assert health == service._identity(_CFG)
        assert client.get("/v1/models").json() == {
            "object": "list",
            "data": [
                {"id": "test-asr", "object": "model", "owned_by": "local"},
                {"id": "test-diar", "object": "model", "owned_by": "local"},
            ],
        }
        with client.websocket_connect(service._STREAM_PATH) as websocket:
            websocket.send_json(_opening(audio_origin_us=123))
            assert websocket.receive_json() == {
                "service": service._SERVICE,
                "protocol": service._PROTOCOL,
            }
            assert len(server.sessions) == 1
            websocket.send_bytes(bytes(640))
            assert websocket.receive_json() == {
                "events": [{"kind": "transcript", "text": "1"}],
            }
            websocket.send_bytes(bytes(640))
            assert websocket.receive_json()["events"][0]["text"] == "2"
    assert not server.sessions


def test_websocket_preserves_diagnostic_config_and_display_events():
    event = {"kind": "diagnostic", "speaker_id": 1, "status": "ignored", "pts_us": 123, "text": "hello"}
    observed = []

    def session(cfg, *, audio_origin_us):
        observed.append((cfg.diagnostics, audio_origin_us))
        return SimpleNamespace(_feed=lambda audio: [event])

    server = service._Server(SimpleNamespace(_session=session))
    with TestClient(service._build_app(server, _CFG)) as client:
        with client.websocket_connect(service._STREAM_PATH) as websocket:
            opening = _opening(audio_origin_us=123)
            opening["config"]["diagnostics"] = True
            websocket.send_json(opening)
            assert websocket.receive_json()["protocol"] == service._PROTOCOL
            websocket.send_bytes(bytes(640))
            assert websocket.receive_json() == {"events": [event]}
    assert observed == [(True, 123)]
    assert not server.sessions


def test_websocket_rejects_invalid_opening_and_text_audio():
    server = service._Server(_models())
    with TestClient(service._build_app(server, _CFG)) as client:
        with client.websocket_connect(service._STREAM_PATH) as websocket:
            websocket.send_json(_opening(audio_origin_us=-1))
            assert "origin timestamp" in websocket.receive_json()["error"]
            with pytest.raises(WebSocketDisconnect) as closed:
                websocket.receive_json()
            assert closed.value.code == 1008
        with client.websocket_connect(service._STREAM_PATH) as websocket:
            websocket.send_json(_opening())
            websocket.receive_json()
            websocket.send_text("not PCM")
            assert "binary PCM" in websocket.receive_json()["error"]
    assert not server.sessions


def test_websocket_skip_reports_dropped_audio_without_reopening():
    skipped = []

    class Session(_Session):
        def _skip(self, samples):
            skipped.append(samples)
            return [{"kind": "speech_stop"}]

    server = service._Server(_models(Session))
    with TestClient(service._build_app(server, _CFG)) as client:
        with client.websocket_connect(service._STREAM_PATH) as websocket:
            websocket.send_json(_opening())
            websocket.receive_json()
            websocket.send_bytes(bytes(640))
            assert websocket.receive_json()["events"][0]["text"] == "1"
            websocket.send_text(json.dumps({"skip_samples": 32000}))
            assert websocket.receive_json() == {"events": [{"kind": "speech_stop"}]}
            websocket.send_bytes(bytes(640))
            assert websocket.receive_json()["events"][0]["text"] == "2"
            assert len(server.sessions) == 1
    assert skipped == [32000]


@pytest.mark.parametrize("body", [{}, {"skip_samples": 0}, {"skip_samples": -1},
                                  {"skip_samples": True}, {"skip_samples": 1.5}, [1]])
def test_invalid_skip_is_a_protocol_error(body):
    server = service._Server(_models())
    session = server._open(_opening())
    with pytest.raises(ValueError, match="skip_samples"):
        server._skip(session, body)
    assert session in server.sessions


def test_websocket_inference_error_is_stable_and_revokes_session():
    class Failing:
        def _feed(self, _audio):
            raise ValueError("private model detail")

    server = service._Server(_models(Failing))
    with TestClient(service._build_app(server, _CFG)) as client:
        with client.websocket_connect(service._STREAM_PATH) as websocket:
            websocket.send_json(_opening())
            websocket.receive_json()
            websocket.send_bytes(bytes(640))
            assert websocket.receive_json() == {"error": "speaker inference failed"}
            with pytest.raises(WebSocketDisconnect) as closed:
                websocket.receive_json()
            assert closed.value.code == 1011
    assert not server.sessions


@pytest.mark.parametrize("frame", [b"binary", "not json", "[1,2]"])
def test_malformed_opening_is_a_protocol_error(frame):
    server = service._Server(_models())
    with TestClient(service._build_app(server, _CFG)) as client:
        with client.websocket_connect(service._STREAM_PATH) as websocket:
            if isinstance(frame, bytes):
                websocket.send_bytes(frame)
            else:
                websocket.send_text(frame)
            assert "error" in websocket.receive_json()
            with pytest.raises(WebSocketDisconnect) as closed:
                websocket.receive_json()
            assert closed.value.code == 1008
    assert not server.sessions


def test_odd_pcm_is_rejected_before_model_inference():
    server = service._Server(_models())
    with TestClient(service._build_app(server, _CFG)) as client:
        with client.websocket_connect(service._STREAM_PATH) as websocket:
            websocket.send_json(_opening())
            websocket.receive_json()
            websocket.send_bytes(b"x")
            assert "complete signed 16-bit" in websocket.receive_json()["error"]
            with pytest.raises(WebSocketDisconnect) as closed:
                websocket.receive_json()
            assert closed.value.code == 1008
    assert not server.sessions


class _WebSocket:
    def __init__(self):
        self.incoming = asyncio.Queue()
        self.outgoing = asyncio.Queue()

    async def accept(self):
        pass

    async def receive(self):
        return await self.incoming.get()

    async def send_json(self, body):
        self.outgoing.put_nowait(body)

    async def close(self, code):
        pass


def _handler(server):
    app = service._build_app(server, _CFG)
    return next(route.endpoint for route in app.routes if route.path == service._STREAM_PATH)


@pytest.mark.asyncio
async def test_native_inference_open_and_close_share_one_serialization_boundary():
    entered, release = threading.Event(), threading.Event()
    second_opened = asyncio.Event()
    loop = asyncio.get_running_loop()
    loop_thread = threading.get_ident()
    allocating_threads = []

    class Session:
        def _feed(self, audio):
            entered.set()
            release.wait(5)
            entered.clear()
            return []

    def allocate(*_args, **_kwargs):
        allocating_threads.append(threading.get_ident())
        assert not entered.is_set(), "session allocation overlaps native model inference"
        if len(allocating_threads) == 2:
            loop.call_soon_threadsafe(second_opened.set)
        return Session()

    server = service._Server(SimpleNamespace(_session=allocate), max_sessions=2)
    handler = _handler(server)
    first, second = _WebSocket(), _WebSocket()
    first.incoming.put_nowait({"type": "websocket.receive", "text": json.dumps(_opening())})
    first.incoming.put_nowait({"type": "websocket.receive", "bytes": bytes(640)})
    second.incoming.put_nowait({"type": "websocket.receive", "text": json.dumps(_opening())})
    second.incoming.put_nowait({"type": "websocket.disconnect"})
    request = asyncio.create_task(handler(first))
    competitor = None
    try:
        await asyncio.wait_for(first.outgoing.get(), 1)
        assert await asyncio.to_thread(entered.wait, 2)
        competitor = asyncio.create_task(handler(second))
        request.cancel()
        await asyncio.sleep(0)
        request.cancel()
        with pytest.raises(TimeoutError):
            await asyncio.wait_for(second_opened.wait(), 0.05)
        assert not request.done() and len(server.sessions) == 1
        release.set()
        await asyncio.wait_for(asyncio.gather(request, competitor, return_exceptions=True), 2)
        assert second_opened.is_set()
        assert len(allocating_threads) == 2 and loop_thread not in allocating_threads
        assert not server.sessions
    finally:
        release.set()
        request.cancel()
        if competitor is not None:
            competitor.cancel()
        await asyncio.gather(request, *( [competitor] if competitor is not None else []), return_exceptions=True)


@pytest.mark.asyncio
async def test_cancelled_native_allocation_is_drained_and_closed():
    entered, release = threading.Event(), threading.Event()

    def allocate(*_args, **_kwargs):
        entered.set()
        release.wait(5)
        return _Session()

    server = service._Server(SimpleNamespace(_session=allocate), max_sessions=1)
    websocket = _WebSocket()
    websocket.incoming.put_nowait({"type": "websocket.receive", "text": json.dumps(_opening())})
    request = asyncio.create_task(_handler(server)(websocket))
    try:
        assert await asyncio.to_thread(entered.wait, 2)
        request.cancel()
        await asyncio.sleep(0)
        request.cancel()
        await asyncio.sleep(0)
        assert not request.done()
        release.set()
        await asyncio.wait_for(asyncio.gather(request, return_exceptions=True), 2)
        assert not server.sessions and not websocket.outgoing.qsize()
    finally:
        release.set()
        request.cancel()
        await asyncio.gather(request, return_exceptions=True)


@pytest.mark.asyncio
async def test_cancelled_request_keeps_model_work_owned_until_completion():
    started = threading.Event()
    release = threading.Event()
    finished = threading.Event()

    def model_work():
        started.set()
        release.wait(5)
        finished.set()

    work = asyncio.create_task(asyncio.to_thread(model_work))
    request = asyncio.create_task(service._await_without_abandoning(work))
    await asyncio.to_thread(started.wait, 2)
    request.cancel()
    await asyncio.sleep(0)
    request.cancel()
    await asyncio.sleep(0)
    assert not request.done()
    assert not work.cancelled() and not finished.is_set()
    release.set()
    with pytest.raises(asyncio.CancelledError):
        await request
    assert work.done() and not work.cancelled() and finished.is_set()


@pytest.mark.asyncio
@pytest.mark.parametrize("capacity", [0, -1, True, 1.5, "16"])
async def test_invalid_capacity_fails_before_model_loading_or_readiness(tmp_path, monkeypatch, capacity):
    def fail(_cfg):
        pytest.fail("invalid capacity reached model loading")

    monkeypatch.setattr(_inference, "_Models", fail)
    ready = tmp_path / "ready"
    with pytest.raises(ValueError, match="positive integer"):
        await service._serve({**_CFG, "max_sessions": capacity}, ready)
    assert not ready.exists()
    with pytest.raises(ValueError, match="positive integer"):
        service._Server(SimpleNamespace(), max_sessions=capacity)


@pytest.mark.asyncio
async def test_model_environment_precedence_and_readiness_cleanup(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_HOME", "operator-hf")
    monkeypatch.setenv("HF_XET_HIGH_PERFORMANCE", "0")
    monkeypatch.delenv("NEMO_CACHE_DIR", raising=False)

    cache = tmp_path / "models"
    ready = tmp_path / "ready"

    def load(_cfg):
        assert os.environ["HF_HOME"] == "operator-hf"
        assert os.environ["HF_XET_HIGH_PERFORMANCE"] == "0"
        assert os.environ["NEMO_CACHE_DIR"] == str(cache / "nemo")
        assert not ready.exists()
        raise RuntimeError("model load failed")

    monkeypatch.setattr(_inference, "_Models", load)
    with pytest.raises(RuntimeError, match="model load failed"):
        await service._serve({**_CFG, "port": pick_free_port(), "model_cache": str(cache)}, ready)
    assert not ready.exists()


@pytest.mark.asyncio
async def test_real_loopback_server_exchanges_ordered_pcm(tmp_path, monkeypatch):
    port = pick_free_port()

    monkeypatch.setattr(_inference, "_Models", lambda _cfg: _models())
    cfg = {
        **_CFG,
        "port": port,
        "model_cache": str(tmp_path / "models"),
    }
    ready = tmp_path / "ready"
    task = asyncio.create_task(service._serve(cfg, ready))
    try:
        async with asyncio.timeout(5):
            while not ready.exists():
                await asyncio.sleep(0.01)
        async with httpx.AsyncClient(trust_env=False) as client:
            response = await client.get(f"http://127.0.0.1:{port}/health")
            assert response.json() == service._identity(cfg)
        uri = f"ws://127.0.0.1:{port}{service._STREAM_PATH}"
        async with connect(uri) as websocket:
            await websocket.send(json.dumps(_opening(audio_origin_us=123)))
            assert json.loads(await websocket.recv()) == {
                "service": service._SERVICE,
                "protocol": service._PROTOCOL,
            }
            await websocket.send(bytes(640))
            assert json.loads(await websocket.recv()) == {
                "events": [{"kind": "transcript", "text": "1"}],
            }
    finally:
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    assert not ready.exists()
