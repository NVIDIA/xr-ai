# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The live path: speech in as the group's files configure it, the on-demand picture, readiness, busy/idle.

Each test runs without a hub process or a model server: the voice agent is built but never run, endpoints are stubs,
and model clients are fakes with ``health``/``stream_images``.
"""

from __future__ import annotations

import asyncio
import io
import json
import shutil
from pathlib import Path
from typing import Any

import pytest
import yaml
from PIL import Image
from xr_ai_app import App, Hub, Participant, PerConnection, Turn
from xr_ai_app._base import _bound, _ready
from xr_ai_app._base._frames_feed import client_pictures, hub_endpoint
from xr_ai_app._base._voice_runtime import build_voice_agent
from xr_ai_app.testing import solid_frame
from xr_ai_hub._types import ImageCaptureData

REPO = Path(__file__).resolve().parents[3]
GROUP = REPO / "app-samples" / "single-multimodal-model-examples"
SAMPLE = GROUP / "simple-vlm"


def _group_app(tmp_path: Path, app_yaml: str) -> Path:
    """An app directory holding the group's models.json and voice_gate.yaml, unchanged."""
    (tmp_path / "yaml").mkdir()
    shutil.copy(GROUP / "models.json", tmp_path / "yaml" / "models.json")
    shutil.copy(GROUP / "yaml" / "voice_gate.yaml", tmp_path / "yaml" / "voice_gate.yaml")
    (tmp_path / "app.yaml").write_text(app_yaml)
    return tmp_path / "app.yaml"


async def _close(app: App, voice: Any) -> None:
    voice.request_stop()
    await voice._session.close()
    await app.stop()


# --- speech in and out from the group's files ------------------------------------------------------------------------


def test_the_groups_shared_files_load_with_the_settings_its_samples_need(monkeypatch) -> None:
    from device_io_hub._config_loader import load_config  # noqa: PLC0415
    from device_io_hub.capture.config import load_capture_config  # noqa: PLC0415
    from xr_ai_voicegate import load_voice_gate_config  # noqa: PLC0415

    models = json.loads((GROUP / "models.json").read_text())["models"]
    assert set(models) == {"vlm", "speaker_stt", "tts"}  # what simple-vlm binds, hears and speaks with (endpoints: the
    # servers test)
    assert all(entry["adapter"]["preset"] and entry["endpoint"]["base_url"] for entry in models.values())
    gate = load_voice_gate_config(GROUP / "yaml" / "voice_gate.yaml")  # speech input and mode: the next test
    conversation = gate._conversation
    assert conversation is not None  # the phrases the sample's README tells the user to say
    assert (conversation.start_phrase, conversation.stop_phrase) == ("Start talking to me", "Stop talking to me")
    for name in ("LIVEKIT_API_KEY", "LIVEKIT_API_SECRET", "DEVICE_IO_HUB_NO_WEB_CLIENT"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr("sys.argv", ["device_io_hub", "--config", str(GROUP / "yaml" / "device_io_hub.yaml")])
    hub = load_config()  # as the hub reads it: the web client and the token server the samples are used through
    assert hub.enable_web_server and hub.enable_token_server and hub.web_client_dir
    capture = load_capture_config(GROUP / "yaml" / "media_capture.yaml")
    folder = Path("~/.local/share/xr-ai/captures/xr-ai-app-single-multimodal-model-examples").expanduser()
    assert Path(capture.out_dir) == folder  # the group's own recordings folder


def test_the_group_launcher_runs_each_samples_app_with_its_own_project_and_the_shared_files() -> None:
    import importlib.util  # noqa: PLC0415
    import tomllib  # noqa: PLC0415

    spec = importlib.util.spec_from_file_location("single_multimodal_model_examples_launch", GROUP / "launch.py")
    assert spec is not None and spec.loader is not None
    launch = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(launch)
    assert launch.SAMPLES == ["simple-vlm"]
    for sample in launch.SAMPLES:
        stack = launch.processes(sample)
        assert [p.name for p in stack] == ["hub", "app"]
        hub, app = stack
        assert (hub.project, hub.config) == ("../../services/device-io-hub", "yaml/device_io_hub.yaml")
        assert (GROUP / hub.project / "pyproject.toml").is_file() and (GROUP / hub.config).is_file()
        scripts = tomllib.loads((GROUP / sample / "pyproject.toml").read_text())["project"]["scripts"]
        assert scripts == {app.command: "app:main"}  # the launcher's name for it, run by the sample's own uv
        assert (app.project, app.config) == (sample, f"{sample}/app.yaml")
        config = (GROUP / sample / "app.yaml").read_text()
        assert "profile: ../models.json" in config and "voice_gate_yaml: ../yaml/voice_gate.yaml" in config
        assert not (GROUP / sample / "main.py").exists() and not (GROUP / sample / "yaml").exists()
    assert [p.name for p in launch.processes("simple-vlm", capture=True)] == ["hub", "capture", "app"]
    assert (GROUP / "yaml" / "media_capture.yaml").is_file()
    hub_yaml = yaml.safe_load((GROUP / "yaml" / "device_io_hub.yaml").read_text())
    assert (GROUP / "yaml" / hub_yaml["web_client_dir"]).resolve() == REPO / "client-samples" / "web"


async def test_the_groups_files_give_speaker_asr_and_the_tts_entry(tmp_path) -> None:
    path = _group_app(
        tmp_path,
        "profile: yaml/models.json\n"
        "voice: {voice_gate_yaml: yaml/voice_gate.yaml, speech_out: tts, text_input: false}\n",
    )
    app = App.from_config(path, enrollment=PerConnection(admit=None))
    voice = build_voice_agent(app, app._load_profile())
    session = voice._session
    assert session.speaker_base_url == "http://127.0.0.1:8102"  # the group's speaker_stt entry
    assert session.voice_gate._mode == "conversation"
    assert session.stt is None  # speaker-only: no batch STT client
    assert session.tts is app._closeables[-1]  # the app closes it
    assert voice.text_input is False  # voice.text_input in app.yaml reaches the voice agent
    assert set(app._probes) == {"tts"}  # speech out is waited for before ready
    assert app._agent_status == session.transport.endpoint.set_status
    await _close(app, voice)


async def test_without_a_voice_component_speech_out_is_the_tts_entry(tmp_path) -> None:
    path = _group_app(tmp_path, "profile: yaml/models.json\nvoice: {voice_gate_yaml: yaml/voice_gate.yaml}\n")
    app = App.from_config(path, enrollment=PerConnection(admit=None))
    voice = build_voice_agent(app, app._load_profile())
    assert voice.text_input is True
    assert "tts" in app._probes
    await _close(app, voice)


async def test_a_speaker_speech_in_selects_speaker_asr_and_a_batch_one_batch_stt(tmp_path) -> None:
    models = {
        "models": {
            "speech_in": {"adapter": {"preset": "speaker_stt"}, "endpoint": {"base_url": "http://127.0.0.1:8102"}},
            "speech_out": {"adapter": {"preset": "pocket_tts"}, "endpoint": {"base_url": "http://localhost:8105"}},
        }
    }  # the speech roles of the app samples' shared profiles
    (tmp_path / "models.json").write_text(json.dumps(models))
    (tmp_path / "app.yaml").write_text("{}")
    app = App.from_config(tmp_path / "app.yaml", enrollment=PerConnection(admit=None))
    voice = build_voice_agent(app, app._load_profile())  # speaker-stt on :8102
    assert voice._session.speaker_base_url == "http://127.0.0.1:8102"
    assert voice._session.stt is None
    await _close(app, voice)

    batch = tmp_path / "batch"
    batch.mkdir()
    models["models"]["speech_in"] = {"adapter": {"preset": "parakeet_stt"}, "endpoint": {"base_url": "http://x:1"}}
    (batch / "models.json").write_text(json.dumps(models))
    shutil.copy(GROUP / "yaml" / "voice_gate.yaml", batch / "voice_gate.yaml")  # the voice gate only tunes behaviour
    (batch / "app.yaml").write_text("{}")
    app = App.from_config(batch / "app.yaml", enrollment=PerConnection(admit=None))
    voice = build_voice_agent(app, app._load_profile())
    assert voice._session.speaker_base_url is None
    assert type(voice._session.stt).__name__ == "OpenAICompatSTT"
    await _close(app, voice)


async def test_the_voice_gate_named_in_app_yaml_wins_over_the_one_beside_it(tmp_path) -> None:
    path = _group_app(tmp_path, "profile: yaml/models.json\nvoice: {voice_gate_yaml: yaml/voice_gate.yaml}\n")
    gate = (GROUP / "yaml" / "voice_gate.yaml").read_text()
    assert "diagnostics: true" in gate
    (tmp_path / "voice_gate.yaml").write_text(gate.replace("diagnostics: true", "diagnostics: false"))
    app = App.from_config(path, enrollment=PerConnection(admit=None))
    voice = build_voice_agent(app, app._load_profile())
    assert voice._session.voice_gate._speaker.diagnostics is True
    await _close(app, voice)


def test_speech_roles_in_app_yaml_are_role_names(tmp_path) -> None:
    path = _group_app(tmp_path, "profile: yaml/models.json\nvoice: {speech_out: 3}\n")
    with pytest.raises(ValueError, match="voice.speech_out must be a role name"):
        App.from_config(path, enrollment=PerConnection(admit=None))


# --- the on-demand picture -------------------------------------------------------------------------------------------


def _png(color: str = "red") -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (8, 6), color).save(buffer, format="PNG")
    return buffer.getvalue()


def test_the_hub_endpoint_subscribes_to_data_for_picture_replies() -> None:
    from xr_ai_hub import Subscribe

    endpoint = hub_endpoint()
    try:
        assert endpoint._default_filter == Subscribe.VIDEO | Subscribe.DATA
    finally:
        endpoint.close()


class CapturingEndpoint:
    """What ``xr_ai_hub``'s capture source needs from a ``ProcessorEndpoint``; the client answers with ``reply``."""

    def __init__(self, reply: bytes | None, mime: str = "image/png") -> None:
        self.connected_participants = frozenset({"p1"})
        self.reply, self.mime = reply, mime
        self.image_cbs: list = []
        self.requests: list = []
        self.cancels: list = []

    def _on_image_capture(self, cb):  # noqa: ANN001, ANN202
        self.image_cbs.append(cb)
        return lambda: None

    def on_participant(self, cb) -> None:  # noqa: ANN001
        pass

    async def _request_image_capture(self, request) -> None:  # noqa: ANN001
        self.requests.append(request)
        if self.reply is not None:
            data = ImageCaptureData(request.participant_id, request.request_id, 1, self.mime, self.reply)
            asyncio.get_running_loop().call_soon(lambda: asyncio.ensure_future(self.image_cbs[0](data)))

    async def _cancel_image_capture(self, cancel) -> None:  # noqa: ANN001
        self.cancels.append(cancel)


async def test_client_pictures_go_through_the_hub_packages_capture_source() -> None:
    endpoint = CapturingEndpoint(_png())
    take = client_pictures(endpoint)
    frame = await take("p1")
    assert frame is not None and (frame.width, frame.height, frame.mime_type) == (8, 6, "image/png")
    assert frame.timestamp_us > 1  # an implausible client pts is replaced by the receive time
    assert [r.participant_id for r in endpoint.requests] == ["p1"]
    assert await take("nobody") is None  # not connected: no picture, no exception


async def test_a_cancelled_picture_cancels_the_request_on_the_client() -> None:
    endpoint = CapturingEndpoint(None)  # the client never answers
    take = client_pictures(endpoint)
    with pytest.raises(TimeoutError):
        await asyncio.wait_for(take("p1"), 0.05)
    assert len(endpoint.cancels) == 1


def _app() -> App:
    app = App.from_config(SAMPLE / "app.yaml", enrollment=PerConnection(admit=None))
    app.add(Hub())
    return app


async def test_current_takes_a_fresh_frame_first_then_a_picture_then_the_stream() -> None:
    app = _app()
    seen: list[Any] = []

    @app.on_turn
    async def answer(turn: Turn, p: Participant) -> None:
        seen.append(await p.frames.current(timeout_s=0.2))

    async with app.test_session() as s:
        await s.join()
        s.hub.hold_picture(solid_frame("blue"))
        await s.say("held")  # no stream: the held picture, asked for
        await s.settle()
        await s.show_frame(solid_frame("red"))
        await s.say("streamed")  # a fresh frame: no request
        await s.settle()
        events = [e.kind for e in s.hub.events]
        assert events.count("capture") == 1
        assert seen[0].image == solid_frame("blue").image and seen[1].image == solid_frame("red").image
        captures = s.trace.events(kind="frame")
        assert [e.data["ok"] for e in captures] == [True]


async def test_with_no_picture_current_waits_for_the_stream_as_before() -> None:
    app = _app()
    seen: list[Any] = []

    @app.on_turn
    async def answer(turn: Turn, p: Participant) -> None:
        seen.append(await p.frames.current(timeout_s=0.05))

    async with app.test_session() as s:
        await s.join()
        await s.say("anything there?")
        await s.settle()
        for _ in range(20):
            if seen:
                break
            await asyncio.sleep(0.02)
        assert seen == [None]
        assert [e.detail for e in s.hub.events if e.kind == "capture"] == [None]


# --- busy/idle --------------------------------------------------------------------------------------------------------


async def test_the_device_sees_processing_while_a_turn_runs_and_idle_after_also_when_superseded() -> None:
    app = _app()
    release = asyncio.Event()

    @app.on_turn
    async def answer(turn: Turn, p: Participant) -> None:
        if turn.text == "slow":
            await release.wait()

    async with app.test_session() as s:
        await s.join()
        await s.say("slow")
        await asyncio.sleep(0.02)
        assert s.hub.agent_status() == ["processing"]
        await s.say("quick")  # supersedes the slow turn
        await s.settle()
        assert s.hub.agent_status() == ["processing", "idle", "processing", "idle"]
        assert s.hub.statuses() == []  # error statuses are a separate record
        assert [e.name for e in s.trace.events(kind="status")] == ["processing", "idle", "processing", "idle"]


async def test_on_a_device_busy_idle_goes_to_the_voice_transports_endpoint() -> None:
    app = _app()
    sent: list[tuple[str, str]] = []

    async def set_status(status: str, participant_id: str) -> None:
        sent.append((status, participant_id))

    app._agent_status = set_status
    p = Participant("p1")
    await app._set_agent_status(p, "processing")
    assert sent == [("processing", "p1")]

    async def broken(status: str, participant_id: str) -> None:
        raise RuntimeError("endpoint closed")

    app._agent_status = broken
    await app._set_agent_status(p, "idle")  # contained: a lost status is not a failed turn


# --- readiness --------------------------------------------------------------------------------------------------------


class Client:
    def __init__(self, healthy: list[bool]) -> None:
        self.healthy = healthy
        self.asked: list[str] = []

    async def health(self) -> bool:
        return self.healthy.pop(0) if len(self.healthy) > 1 else self.healthy[0]

    async def stream_images(self, images, question, **_: Any):  # noqa: ANN001, ANN201
        self.asked.append(question)
        if not await self.health():
            raise ConnectionError("loading")
        yield "gray"

    async def close(self) -> None:
        pass


async def test_ready_only_once_every_bound_role_answers_and_a_vision_model_is_warmed(tmp_path, monkeypatch) -> None:
    llm, vlm = Client([False, True]), Client([False, False, True])
    made = {"vlm": vlm}
    monkeypatch.setitem(_bound._MAKERS, "vlm", lambda _models, entry: made[entry])
    monkeypatch.setitem(_bound._MAKERS, "llm", lambda _models, entry: llm)
    monkeypatch.setattr(_ready, "POLL_S", 0.01)
    (tmp_path / "models.json").write_text(
        json.dumps(
            {
                "models": {
                    "vlm": {
                        "category": "vlm",
                        "adapter": {"kind": "openai_compat", "model_name": "v"},
                        "endpoint": {"base_url": "http://127.0.0.1:2"},
                    },
                    "llm": {"adapter": {"preset": "nemotron3_nano"}, "endpoint": {"base_url": "http://127.0.0.1:1"}},
                }
            }
        )
    )
    (tmp_path / "app.yaml").write_text("voice: {enabled: false}\n")
    app = App.from_config(tmp_path / "app.yaml", enrollment=PerConnection(admit=None))
    app.role("vlm")
    app.role("llm")  # bound at import, as a sample does
    ready = tmp_path / "ready"
    stopped = asyncio.Event()

    async def run() -> None:
        # What App.run does with the launcher's --config and --ready-file: the profile and pool are rebuilt, and
        # the roles bound at import are bound again in place, with new probes for their clients.
        app._ready_file = ready
        app._rebind_roles()
        await app.start()
        await stopped.wait()

    task = asyncio.create_task(run())
    for _ in range(200):
        if ready.exists():
            break
        await asyncio.sleep(0.01)
    assert ready.exists()
    assert vlm.asked == ["What is the dominant color?"] * 3  # retried until the warm-up answered
    assert llm.healthy == [True]
    stopped.set()
    await task
    await app.stop()


async def test_stop_while_waiting_for_a_model_server_does_not_wait_out_the_drain(tmp_path, monkeypatch) -> None:
    down = Client([False])
    monkeypatch.setitem(_bound._MAKERS, "llm", lambda _models, entry: down)
    (tmp_path / "models.json").write_text(
        json.dumps({"models": {"llm": {"adapter": {"preset": "nemotron3_nano"}, "endpoint": {"base_url": "http://x"}}}})
    )
    (tmp_path / "app.yaml").write_text("voice: {enabled: false}\ntimeouts: {drain_s: 5}\n")
    app = App.from_config(tmp_path / "app.yaml", enrollment=PerConnection(admit=None))
    app.role("llm")
    app._ready_file = tmp_path / "ready"
    await app.start()
    await asyncio.sleep(0.05)
    loop = asyncio.get_running_loop()
    started = loop.time()
    await app.stop()
    assert loop.time() - started < 1.0
    assert not (tmp_path / "ready").exists()


async def test_every_takes_a_picture_per_tick_when_nothing_is_streamed() -> None:
    app = _app()
    seen: list[Any] = []

    async with app.test_session() as s:
        await s.join()
        s.hub.hold_picture(solid_frame("blue"))  # on-demand camera mode: nothing streamed
        p = s.participant()
        async for frame in p.frames.every(0.01):
            seen.append(frame)
            if len(seen) == 2:
                break
        assert [f.image for f in seen] == [solid_frame("blue").image] * 2
        assert [e.kind for e in s.hub.events].count("capture") == 2
        assert [e.data["ok"] for e in s.trace.events(kind="frame")] == [True, True]
