# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""DeviceIOHub startup, shutdown ordering, and readiness regressions."""
from __future__ import annotations

import asyncio
import sys
from multiprocessing.shared_memory import SharedMemory
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import device_io_hub.__main__ as hub_main
import pytest
from device_io_hub._errors import StartupError
from device_io_hub.ipc._connector import _ConnectorRegistrationError
from device_io_hub.transport.livekit import _room_client
from device_io_hub.transport.livekit import connector as connector_module
from device_io_hub.transport.livekit._room_client import RoomClient
from device_io_hub.transport.livekit.config import LiveKitConnectorConfig
from livekit import rtc


@pytest.mark.asyncio
async def test_registration_failure_never_creates_ready_file(main_runtime):
    runtime = main_runtime
    runtime.connector.start.side_effect = StartupError("registration failed")

    with pytest.raises(StartupError, match="registration failed"):
        await hub_main.main(ready_file=runtime.ready_file)

    assert runtime.hub_started.is_set()
    assert not runtime.ready_file.exists()
    runtime.hub.close.assert_called_once()
    assert all(task.done() for task in runtime.tasks)


@pytest.fixture
def livekit_connector(hub, make_connector, monkeypatch):
    connector = connector_module.LiveKitConnector.__new__(connector_module.LiveKitConnector)
    connector._cfg = SimpleNamespace(room_name="test")
    connector._web = SimpleNamespace(start=AsyncMock(), stop=AsyncMock())
    connector._ep = make_connector()
    connector._room_connect_started = False
    connector._room_client = SimpleNamespace(
        connect=AsyncMock(), disconnect=AsyncMock(), stop=Mock(),
        send_return_data=AsyncMock(), send_return_audio=AsyncMock(), flush_return_audio=AsyncMock(),
    )
    monkeypatch.setattr(connector_module, "require_nvidia_video_codecs", lambda: None)
    return connector


@pytest.mark.asyncio
@pytest.mark.parametrize("connect_fails", [False, True])
async def test_connector_releases_room_and_ipc(
    livekit_connector, monkeypatch, connect_fails,
):
    monkeypatch.setattr(connector_module, "ConnectorEndpoint", lambda **_: livekit_connector._ep)
    room = livekit_connector._room_client
    monkeypatch.setattr(connector_module, "RoomClient", lambda *_: room)
    cfg = LiveKitConnectorConfig(
        lk_internal_url="ws://livekit.example:7880",
    )
    connector = connector_module.LiveKitConnector(cfg)

    if connect_fails:
        room.connect.side_effect = RuntimeError("room connection failed")
        with pytest.raises(RuntimeError, match="room connection failed"):
            await connector.start()
    else:
        await connector.start()
        await connector.stop()

    room.connect.assert_awaited_once()
    room.disconnect.assert_awaited_once()
    assert connector._ep._ring is None


async def test_connector_starts_a_single_public_listener(livekit_connector, monkeypatch):
    from device_io_hub.transport.livekit import _web_server

    monkeypatch.setattr(connector_module, "ConnectorEndpoint", lambda **_: livekit_connector._ep)
    monkeypatch.setattr(connector_module, "RoomClient", lambda *_: livekit_connector._room_client)
    configurations = []

    class Listener:
        def __init__(self, config):
            configurations.append((config.host, config.port))
            self.started = False
            self.should_exit = False

        async def serve(self):
            self.started = True
            while not self.should_exit:
                await asyncio.sleep(0.01)

    monkeypatch.setattr(_web_server.uvicorn, "Server", Listener)
    cfg = LiveKitConnectorConfig(
        enable_web_server=True, web_server_host="127.0.0.1", web_server_port=8123, web_server_tls=False,
    )
    connector = connector_module.LiveKitConnector(cfg)
    try:
        await connector.start()
        assert configurations == [("127.0.0.1", 8123)]
        assert not hasattr(connector_module, "TokenServer")
    finally:
        await connector.stop()


@pytest.fixture
async def room_client(monkeypatch):
    monkeypatch.setattr(_room_client, "request_room_token", AsyncMock(return_value="signed-token"))
    return RoomClient(
        LiveKitConnectorConfig(
            room_name="team-room",
            lk_internal_url="ws://livekit.example:7880",
        ),
        Mock(),
    )


async def test_livekit_connect_failure_explains_signaling_and_issuer(room_client, monkeypatch):
    error = rtc.ConnectError("connection refused")
    monkeypatch.setattr(room_client._room, "connect", AsyncMock(side_effect=error))
    with pytest.raises(StartupError, match="livekit.example:7880.*lk_token_url") as caught:
        await room_client.connect()
    assert caught.value.__cause__ is error
    _room_client.request_room_token.assert_awaited_once_with(room_client._cfg)


async def test_disconnect_during_room_connect_aborts_startup(room_client, monkeypatch):
    async def connect(*_args, **_kwargs):
        room_client._room.emit("disconnected", rtc.DisconnectReason.SERVER_SHUTDOWN)

    monkeypatch.setattr(room_client._room, "connect", connect)
    with pytest.raises(StartupError, match="team-room.*SERVER_SHUTDOWN"):
        await room_client.connect()


async def test_room_eviction_propagates_and_stops_ipc(livekit_connector, room_client):
    connector = livekit_connector
    connector._room_client = room_client
    ipc_started = asyncio.Event()
    ipc_stopped = asyncio.Event()

    async def run_ipc():
        ipc_started.set()
        try:
            await asyncio.Event().wait()
        finally:
            ipc_stopped.set()

    connector._ep = SimpleNamespace(run=run_ipc)
    task = asyncio.create_task(connector.run())
    try:
        await asyncio.wait_for(ipc_started.wait(), timeout=1.0)
        room_client._room.emit("reconnecting")
        await asyncio.sleep(0)
        assert not task.done()

        room_client._room.emit("disconnected", rtc.DisconnectReason.DUPLICATE_IDENTITY)
        with pytest.raises(StartupError, match="separate room_name"):
            await asyncio.wait_for(task, timeout=1.0)
        assert ipc_stopped.is_set()
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


async def test_intentional_room_disconnect_exits_cleanly(room_client, monkeypatch):
    async def disconnect():
        room_client._room.emit("disconnected", rtc.DisconnectReason.CLIENT_INITIATED)

    monkeypatch.setattr(room_client._room, "disconnect", disconnect)

    await room_client.disconnect()
    await asyncio.wait_for(room_client.run(), timeout=1.0)


@pytest.mark.asyncio
@pytest.mark.parametrize("stage", ["web", "register", "connect", "cancel-connect"])
async def test_connector_start_failure_cleans_up_all_resources(livekit_connector, monkeypatch, stage):
    connector = livekit_connector
    endpoint = connector._ep
    failure = asyncio.CancelledError() if stage == "cancel-connect" else RuntimeError(stage)
    if stage == "register":
        failure = _ConnectorRegistrationError("shm_not_found", "segment disappeared")
        monkeypatch.setattr(endpoint, "register", AsyncMock(side_effect=failure))
    elif "connect" in stage:
        connector._room_client.connect.side_effect = failure
    else:
        getattr(connector, f"_{stage}").start.side_effect = failure

    with pytest.raises(StartupError if stage == "register" else type(failure)) as caught:
        await connector.start()

    if stage == "register":
        assert caught.value.__cause__ is failure
        assert str(caught.value).startswith("\n" + "━" * 56 + "\n")
    else:
        assert caught.value is failure
    connector._web.stop.assert_awaited_once()
    if "connect" in stage:
        connector._room_client.disconnect.assert_awaited_once()
    else:
        connector._room_client.connect.assert_not_awaited()
        connector._room_client.disconnect.assert_not_awaited()
    assert endpoint._ring is None
    assert endpoint._push.closed
    assert endpoint._sub.closed
    with pytest.raises(FileNotFoundError):
        SharedMemory(name=endpoint._shm_base_name, create=False)


@pytest.mark.asyncio
@pytest.mark.parametrize("disconnect_error", [None, RuntimeError, asyncio.CancelledError])
async def test_connector_disconnects_room_before_stopping_web_servers(livekit_connector, disconnect_error):
    connector = livekit_connector
    disconnect_started = asyncio.Event()
    release_disconnect = asyncio.Event()
    events = []

    async def disconnect():
        events.append("disconnect-start")
        disconnect_started.set()
        await release_disconnect.wait()
        events.append("disconnect-finished")
        if disconnect_error is not None:
            raise disconnect_error("disconnect failed")

    connector._room_client.disconnect.side_effect = disconnect
    connector._web.stop.side_effect = lambda: events.append("web-stop")
    await connector.start()
    stopping = asyncio.create_task(connector.stop())
    try:
        await asyncio.wait_for(disconnect_started.wait(), timeout=1)
        await asyncio.sleep(0)
        connector._room_client.stop.assert_called_once()
        connector._web.stop.assert_not_awaited()
        release_disconnect.set()
        if disconnect_error is None:
            await asyncio.wait_for(stopping, timeout=1)
        else:
            with pytest.raises(disconnect_error, match="disconnect failed"):
                await asyncio.wait_for(stopping, timeout=1)
    finally:
        release_disconnect.set()
        await asyncio.gather(stopping, return_exceptions=True)

    assert events == ["disconnect-start", "disconnect-finished", "web-stop"]
    assert not connector._room_connect_started
    assert connector._ep._push.closed and connector._ep._sub.closed


@pytest.mark.asyncio
@pytest.mark.parametrize("startup_fails", [True, False])
@pytest.mark.parametrize(
    "cleanup_step", ["disconnect", "endpoint-stop", "room-stop", "endpoint-close", "web"],
)
async def test_cleanup_failure_does_not_skip_later_steps(
    livekit_connector, monkeypatch, startup_fails, cleanup_step,
):
    connector = livekit_connector
    endpoint = connector._ep
    start_error = ValueError("room connection failed")
    cleanup_error = RuntimeError(f"{cleanup_step} cleanup failed")
    endpoint_stop = Mock(wraps=endpoint.stop)
    endpoint_close = Mock(wraps=endpoint.close)
    monkeypatch.setattr(endpoint, "stop", endpoint_stop)
    monkeypatch.setattr(endpoint, "close", endpoint_close)
    operation = {
        "disconnect": connector._room_client.disconnect,
        "endpoint-stop": endpoint_stop,
        "room-stop": connector._room_client.stop,
        "endpoint-close": endpoint_close,
        "web": connector._web.stop,
    }[cleanup_step]
    operation.side_effect = cleanup_error
    try:
        if startup_fails:
            connector._room_client.connect.side_effect = start_error
            with pytest.raises(ValueError) as caught:
                await connector.start()
            assert caught.value is start_error
        else:
            await connector.start()
            with pytest.raises(RuntimeError) as caught:
                await connector.stop()
            assert caught.value is cleanup_error

        endpoint_stop.assert_called_once()
        endpoint_close.assert_called_once()
        connector._room_client.stop.assert_called_once()
        connector._room_client.disconnect.assert_awaited_once()
        connector._web.stop.assert_awaited_once()
        if cleanup_step != "endpoint-close":
            assert endpoint._ring is None
            assert endpoint._push.closed
            assert endpoint._sub.closed
    finally:
        operation.side_effect = None


@pytest.fixture
def main_runtime(monkeypatch, tmp_path):
    hub_started = asyncio.Event()
    runtime_started = asyncio.Event()
    running_tasks = []
    ready_file = tmp_path / "hub.ready"

    async def run_hub():
        running_tasks.append(asyncio.current_task())
        hub_started.set()
        await asyncio.Event().wait()

    async def start_connector():
        assert hub_started.is_set()

    async def run_connector():
        running_tasks.append(asyncio.current_task())
        assert ready_file.exists()
        runtime_started.set()
        await asyncio.Event().wait()

    hub = SimpleNamespace(
        on_frame=Mock(), on_audio=Mock(), on_data=Mock(), on_participant=Mock(),
        run=AsyncMock(side_effect=run_hub), stop=Mock(), close=Mock(),
    )
    connector = SimpleNamespace(
        start=AsyncMock(side_effect=start_connector),
        run=AsyncMock(side_effect=run_connector), stop=AsyncMock(),
    )
    config = SimpleNamespace(
        hub_push_addr="ipc://unused-in", hub_sub_addr="ipc://unused-out",
        hub_file_push_addr="ipc://unused-file-in",
        hub_file_sub_addr="ipc://unused-file-out",
        incoming_file_ipc_hwm=2, incoming_file_max_bytes=16 * 1024 * 1024,
        video_recording={}, web_server_tls=False, enable_web_server=False,
        room_name="test",
        lk_internal_url="ws://livekit.example:7880",
    )
    monkeypatch.setattr(hub_main, "setup_logging", lambda _name: None)
    monkeypatch.setattr(hub_main, "load_config", lambda: config)
    monkeypatch.setattr(hub_main, "HubEndpoint", lambda **_kwargs: hub)
    monkeypatch.setattr(hub_main, "LiveKitConnector", lambda _cfg: connector)
    monkeypatch.setattr(hub_main, "_recorder", None)
    return SimpleNamespace(
        hub=hub, connector=connector, config=config, hub_started=hub_started,
        runtime_started=runtime_started, tasks=running_tasks, ready_file=ready_file,
    )


def test_hub_cli_reports_invalid_livekit_issuer(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "device_io_hub.yaml").write_text("lk_token_url: http://remote.example/token\n")
    monkeypatch.setattr(sys, "argv", ["device_io_hub"])
    monkeypatch.setattr(hub_main, "setup_logging", Mock())
    monkeypatch.setattr(hub_main, "acquire_instance_lock", Mock())
    with pytest.raises(SystemExit) as caught:
        hub_main.run()
    assert caught.value.code == 1
    reported = capsys.readouterr().err
    assert "lk_token_url" in reported
    assert "Traceback" not in reported


def test_cli_exits_unsuccessfully_on_unexpected_connector_failure(main_runtime, monkeypatch):
    main_runtime.connector.run.side_effect = StartupError("LiveKit disconnected the hub")
    monkeypatch.setattr(hub_main, "acquire_instance_lock", Mock())

    with pytest.raises(SystemExit) as caught:
        hub_main.run()

    assert caught.value.code == 1
    main_runtime.connector.stop.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("cleanup_failure", [None, "hub", "connector"])
async def test_failure_after_connector_start_cleans_up_before_ready(
    main_runtime, cleanup_failure,
):
    runtime = main_runtime
    if cleanup_failure == "hub":
        runtime.hub.close.side_effect = RuntimeError("hub cleanup failed")
    elif cleanup_failure == "connector":
        runtime.connector.stop.side_effect = RuntimeError("connector cleanup failed")
    runtime.config.video_recording = {"enabled": True, "chunk_frames": "not-an-integer"}

    with pytest.raises(ValueError):
        await asyncio.wait_for(hub_main.main(ready_file=runtime.ready_file), timeout=1.0)

    assert not runtime.ready_file.exists()
    runtime.connector.stop.assert_awaited_once()
    runtime.hub.stop.assert_called_once()
    runtime.hub.close.assert_called_once()
    assert all(task.done() for task in runtime.tasks)


@pytest.mark.asyncio
@pytest.mark.parametrize("cleanup_error_type", [asyncio.CancelledError, KeyboardInterrupt, SystemExit])
@pytest.mark.parametrize("owner", ["main", "connector"])
async def test_cleanup_preserves_failure_without_swallowing_process_exit(
    main_runtime, livekit_connector, monkeypatch, cleanup_error_type, owner,
):
    startup_error = ValueError("startup failed")
    cleanup_error = cleanup_error_type("cleanup interrupted")
    if owner == "main":
        main_runtime.config.video_recording = Mock()
        main_runtime.config.video_recording.get.side_effect = startup_error
        main_runtime.connector.stop.side_effect = cleanup_error
        operation = hub_main.main(ready_file=main_runtime.ready_file)
    else:
        livekit_connector._room_client.connect.side_effect = startup_error
        livekit_connector._room_client.disconnect.side_effect = cleanup_error
        operation = livekit_connector.start()

    expected = startup_error if cleanup_error_type is asyncio.CancelledError else cleanup_error
    with pytest.raises(type(expected)) as caught:
        await operation
    assert caught.value is expected


@pytest.mark.asyncio
async def test_main_cancellation_after_ready_cleans_up(main_runtime):
    runtime = main_runtime
    main_task = asyncio.create_task(hub_main.main(ready_file=runtime.ready_file))
    try:
        await asyncio.wait_for(runtime.runtime_started.wait(), timeout=1.0)
    finally:
        main_task.cancel()
        await asyncio.gather(main_task, return_exceptions=True)

    assert main_task.cancelled()
    runtime.connector.stop.assert_awaited_once()
    runtime.hub.close.assert_called_once()
    assert all(task.done() for task in runtime.tasks)


@pytest.mark.asyncio
async def test_shutdown_signal_after_ready_exits_cleanly(main_runtime, monkeypatch):
    runtime = main_runtime
    loop = asyncio.get_running_loop()
    handlers = {}
    monkeypatch.setattr(loop, "add_signal_handler", lambda sig, callback: handlers.update({sig: callback}))
    remove_handler = Mock()
    monkeypatch.setattr(loop, "remove_signal_handler", remove_handler)
    main_task = asyncio.create_task(hub_main.main(ready_file=runtime.ready_file))
    try:
        await asyncio.wait_for(runtime.runtime_started.wait(), timeout=1.0)
        handlers[hub_main.signal.SIGTERM]()
        await asyncio.wait_for(main_task, timeout=1.0)
    finally:
        main_task.cancel()
        await asyncio.gather(main_task, return_exceptions=True)

    runtime.connector.stop.assert_awaited_once()
    runtime.hub.close.assert_called_once()
    assert remove_handler.call_count == 2
    assert all(task.done() for task in runtime.tasks)


@pytest.mark.asyncio
@pytest.mark.parametrize("hung_step", ["disconnect", "web"])
async def test_hung_client_cleanup_closes_other_resources(livekit_connector, monkeypatch, hung_step):
    connector = livekit_connector
    monkeypatch.setattr(connector_module, "_CLIENT_CLEANUP_TIMEOUT_S", 0.02)

    async def hang():
        await asyncio.Event().wait()

    operation = {
        "disconnect": connector._room_client.disconnect,
        "web": connector._web.stop,
    }[hung_step]
    operation.side_effect = hang
    await connector.start()
    with pytest.raises(TimeoutError):
        await asyncio.wait_for(connector.stop(), timeout=1)
    connector._room_client.disconnect.assert_awaited_once()
    connector._web.stop.assert_awaited_once()
    assert connector._ep._push.closed and connector._ep._sub.closed
