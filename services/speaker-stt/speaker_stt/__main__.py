# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Launch the private local speaker-ASR HTTP and WebSocket service."""

from __future__ import annotations

import asyncio
import errno
import hashlib
import json
import os
import signal
import socket
from contextlib import suppress
from pathlib import Path
from uuid import uuid4

from _xr_ai_service_config import parse_cli, require_strings
from anyio import CancelScope
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from loguru import logger
from xr_ai_logging import setup_logging
from xr_ai_voicegate._speaker import _SpeakerConfig

_SERVICE = "xr-ai-speaker-stt"
_PROTOCOL = 5
_DEFAULT_HOST = "127.0.0.1"
_DEFAULT_PORT = 8102
_STREAM_PATH = "/v1/audio/transcriptions/stream"


class _ProtocolError(ValueError):
    pass


def _validate_capacity(value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError("max_sessions must be a positive integer")
    return value


def _validate_host(value: object) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError("host must be a non-empty hostname or address")
    return value


def _validate_port(value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= 65535:
        raise ValueError("port must be an integer from 1 through 65535")
    return value


def _base_url(cfg: dict) -> str:
    host = _validate_host(cfg.get("host", _DEFAULT_HOST))
    port = _validate_port(cfg.get("port", _DEFAULT_PORT))
    host = {"0.0.0.0": "127.0.0.1", "::": "::1"}.get(host, host)
    display_host = f"[{host}]" if ":" in host else host
    return f"http://{display_host}:{port}"


def _fingerprint(cfg: dict) -> str:
    return hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()


def _identity(cfg: dict) -> dict:
    return {
        "status": "ok",
        "service": _SERVICE,
        "protocol": _PROTOCOL,
        "fingerprint": _fingerprint(cfg),
    }


async def _await_without_abandoning(task: asyncio.Task):
    """Keep serialized model work owned until its thread finishes."""
    cancelled = False
    with CancelScope(shield=True):
        while not task.done():
            try:
                await asyncio.shield(task)
            except asyncio.CancelledError:
                cancelled = True
            except Exception:
                break
    if cancelled:
        if not task.cancelled():
            task.exception()
        raise asyncio.CancelledError
    return task.result()


class _Server:
    def __init__(self, models, *, max_sessions: int = 16) -> None:
        self.models = models
        self.max_sessions = _validate_capacity(max_sessions)
        self.sessions: dict[str, object] = {}

    def _open(self, body: object) -> str:
        if not isinstance(body, dict):
            raise _ProtocolError("opening message must be a JSON object")
        raw = body.get("config")
        if not isinstance(raw, dict):
            raise _ProtocolError("speaker config must be a mapping")
        audio_origin_us = body.get("audio_origin_us")
        if (
            not isinstance(audio_origin_us, int)
            or isinstance(audio_origin_us, bool)
            or audio_origin_us < 0
        ):
            raise _ProtocolError("invalid audio origin timestamp")
        if len(self.sessions) >= self.max_sessions:
            raise _ProtocolError("speaker session capacity reached")
        try:
            cfg = _SpeakerConfig._from_yaml({**raw, "enabled": True})
        except ValueError as exc:
            raise _ProtocolError(str(exc)) from exc
        session_id = uuid4().hex
        self.sessions[session_id] = self.models._session(cfg, audio_origin_us=audio_origin_us)
        return session_id

    def _audio(self, session_id: str, audio: object) -> list[dict]:
        session = self.sessions.get(session_id)
        if session is None:
            raise _ProtocolError("unknown speaker session; open a new stream")
        if not isinstance(audio, bytes) or len(audio) > 32000:
            raise _ProtocolError("audio must be at most one second of PCM")
        if len(audio) % 2:
            raise _ProtocolError("audio must contain complete signed 16-bit PCM samples")
        try:
            events = session._feed(audio)
        except Exception:
            self.sessions.pop(session_id, None)
            raise
        return events

    def _skip(self, session_id: str, body: object) -> list[dict]:
        session = self.sessions.get(session_id)
        if session is None:
            raise _ProtocolError("unknown speaker session; open a new stream")
        samples = body.get("skip_samples") if isinstance(body, dict) else None
        if not isinstance(samples, int) or isinstance(samples, bool) or samples <= 0:
            raise _ProtocolError("skip_samples must be a positive sample count")
        try:
            return session._skip(samples)
        except Exception:
            self.sessions.pop(session_id, None)
            raise

    def _close(self, session_id: str) -> None:
        self.sessions.pop(session_id, None)


def _build_app(server: _Server, cfg: dict):
    identity = _identity(cfg)
    inference_lock = asyncio.Lock()

    app = FastAPI(title="Speaker STT", version="0.1.0")

    @app.get("/health")
    async def health() -> dict:
        return identity

    @app.get("/v1/models")
    async def models() -> dict:
        return {
            "object": "list",
            "data": [
                {"id": cfg["asr_model"], "object": "model", "owned_by": "local"},
                {"id": cfg["diar_model"], "object": "model", "owned_by": "local"},
            ],
        }

    @app.websocket(_STREAM_PATH)
    async def stream(websocket: WebSocket) -> None:
        await websocket.accept()
        allocated: list[str] = []

        def open_session(opening):
            session_id = server._open(opening)
            allocated.append(session_id)
            return session_id

        async def close_session():
            async with inference_lock:
                work = asyncio.create_task(asyncio.to_thread(server._close, allocated[0]))
                await _await_without_abandoning(work)

        try:
            first = await websocket.receive()
            if first["type"] == "websocket.disconnect":
                return
            if first.get("text") is None:
                raise _ProtocolError("opening frame must be a JSON text message")
            try:
                opening = json.loads(first["text"])
            except json.JSONDecodeError as exc:
                raise _ProtocolError("opening frame must be valid JSON") from exc
            async with inference_lock:
                work = asyncio.create_task(asyncio.to_thread(open_session, opening))
                session_id = await _await_without_abandoning(work)
            await websocket.send_json({"service": _SERVICE, "protocol": _PROTOCOL})
            while True:
                message = await websocket.receive()
                if message["type"] == "websocket.disconnect":
                    break
                audio = message.get("bytes")
                if audio is not None:
                    call = (server._audio, session_id, audio)
                else:
                    # A text frame reports audio the client dropped under load.
                    try:
                        call = (server._skip, session_id, json.loads(message.get("text") or ""))
                    except json.JSONDecodeError as exc:
                        raise _ProtocolError("speaker frames must be binary PCM or a JSON skip") from exc
                async with inference_lock:
                    work = asyncio.create_task(asyncio.to_thread(*call))
                    events = await _await_without_abandoning(work)
                await websocket.send_json({"events": events})
        except WebSocketDisconnect:
            pass
        except _ProtocolError as exc:
            try:
                await websocket.send_json({"error": str(exc)})
                await websocket.close(code=1008)
            except (RuntimeError, WebSocketDisconnect):
                pass
        except Exception:
            logger.exception("speaker ASR stream failed")
            try:
                await websocket.send_json({"error": "speaker inference failed"})
                await websocket.close(code=1011)
            except (RuntimeError, WebSocketDisconnect):
                pass
        finally:
            if allocated:
                cleanup = asyncio.create_task(close_session())
                await _await_without_abandoning(cleanup)

    return app


def _listener(cfg: dict) -> socket.socket:
    host = _validate_host(cfg.get("host", _DEFAULT_HOST))
    port = _validate_port(cfg.get("port", _DEFAULT_PORT))
    family, socktype, proto, _, address = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)[0]
    listener = socket.socket(family, socktype, proto)
    try:
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listener.bind(address)
        listener.listen(2048)
        listener.setblocking(False)
    except Exception:
        listener.close()
        raise
    return listener


async def _serve(cfg: dict, ready_file: Path | None) -> None:
    import uvicorn

    max_sessions = _validate_capacity(cfg.get("max_sessions", 16))
    _base_url(cfg)
    # Own the port before loading models so concurrent starts cannot allocate a
    # second GPU copy while the first process is still warming.
    with _listener(cfg) as listener:
        from ._inference import _Models

        cache = Path(cfg["model_cache"])
        cache.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("NEMO_CACHE_DIR", str((cache / "nemo").resolve()))
        os.environ.setdefault("HF_HOME", str((cache / "huggingface").resolve()))
        os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")
        os.environ.setdefault("NEMO_LOGGING_LEVEL", "ERROR")
        # Before readiness the model loader may be blocked in native code.
        # Process termination releases the listener without waiting for Python's
        # default executor to join an uninterruptible load.
        previous_term = signal.signal(signal.SIGTERM, signal.SIG_DFL)
        previous_int = signal.signal(signal.SIGINT, signal.SIG_DFL)
        try:
            models = await asyncio.to_thread(_Models, cfg)
        finally:
            signal.signal(signal.SIGINT, previous_int)
            signal.signal(signal.SIGTERM, previous_term)
        app = _build_app(_Server(models, max_sessions=max_sessions), cfg)
        server = uvicorn.Server(uvicorn.Config(app, log_level="warning"))
        logger.info("starting speaker ASR at {}", _base_url(cfg))

        marker = None
        task = asyncio.create_task(server.serve(sockets=[listener]))
        try:
            while not server.started:
                if task.done():
                    await task
                    if server.should_exit and not server.lifespan.should_exit:
                        return
                    raise RuntimeError("HTTP server stopped before becoming ready")
                await asyncio.sleep(0.05)
            if ready_file is not None and not server.should_exit:
                marker = ready_file.open("x")
            await asyncio.shield(task)
        finally:
            try:
                if marker is not None:
                    with marker, suppress(FileNotFoundError):
                        if os.path.samestat(os.fstat(marker.fileno()), ready_file.lstat()):
                            ready_file.unlink()
            finally:
                if not task.done():
                    server.should_exit = True
                    await task


def _validate_config(cfg: dict) -> None:
    from ._inference import _validate_precision

    require_strings(cfg, "asr_model", "diar_model", "device")
    _base_url(cfg)
    _validate_capacity(cfg["max_sessions"])
    _validate_precision(cfg["precision"])


def _run() -> None:
    cfg, config_dir, ready_file = parse_cli(
        __file__, package_name=__package__, description=__doc__,
        validate=_validate_config,
    )
    cfg["model_cache"] = str((config_dir / Path(cfg["model_cache"]).expanduser()).resolve())
    if "cuda_visible_devices" in cfg:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(cfg["cuda_visible_devices"])
    setup_logging("speaker-stt")
    # Uvicorn replays captured signals after shutdown. Keep TERM in Python so
    # cancellation unwinds the listener and readiness-file cleanup.
    previous = signal.signal(signal.SIGTERM, signal.default_int_handler)
    try:
        asyncio.run(_serve(cfg, ready_file))
    except KeyboardInterrupt:
        pass
    except OSError as exc:
        if exc.errno == errno.EADDRINUSE:
            raise SystemExit(f"[speaker_stt] port {cfg.get('port', _DEFAULT_PORT)} is already in use") from exc
        raise
    finally:
        signal.signal(signal.SIGTERM, previous)


if __name__ == "__main__":
    _run()
