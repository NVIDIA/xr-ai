# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Launch the private local speaker-ASR HTTP and WebSocket service."""

from __future__ import annotations

import argparse
import asyncio
import errno
import hashlib
import json
import os
import socket
import sys
import urllib.error
import urllib.request
from contextlib import asynccontextmanager
from importlib.resources import files
from pathlib import Path
from uuid import uuid4

import yaml
from anyio import CancelScope
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from loguru import logger
from xr_ai_launcher import has_ownership_marker, pid_on_port_checked
from xr_ai_logging import setup_logging
from xr_ai_voicegate._speaker import _SpeakerConfig

_SERVICE = "xr-ai-speaker-stt"
_PROTOCOL = 5
_DEFAULT_HOST = "127.0.0.1"
_DEFAULT_PORT = 8102
_STREAM_PATH = "/v1/audio/transcriptions/stream"
_REUSE_STATUS_FAILURE_LIMIT = 3
_READY_PROCESS_MAY_EXIT_ENV = "_XR_AI_LAUNCHER_READY_PROCESS_MAY_EXIT"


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
    # Wildcard addresses are valid listener targets, but clients must probe a
    # concrete local address when deciding whether an owned service is reusable.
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


def _blocking_status(base_url: str) -> dict | None:
    try:
        with urllib.request.urlopen(f"{base_url}/health", timeout=2) as response:
            result = json.load(response)
    except (OSError, TimeoutError, urllib.error.URLError, UnicodeDecodeError, json.JSONDecodeError):
        return None
    if (
        not isinstance(result, dict)
        or result.get("service") != _SERVICE
        or result.get("protocol") != _PROTOCOL
    ):
        raise RuntimeError("speaker HTTP endpoint belongs to an incompatible service")
    return result


async def _status(base_url: str) -> dict | None:
    return await asyncio.to_thread(_blocking_status, base_url)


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


async def _watch_reused(base_url: str, fingerprint: str) -> None:
    failures = 0
    while True:
        await asyncio.sleep(5)
        current = await _status(base_url)
        if current is None:
            failures += 1
            if failures < _REUSE_STATUS_FAILURE_LIMIT:
                logger.warning(
                    "reused speaker STT status timed out ({}/{}); retrying",
                    failures,
                    _REUSE_STATUS_FAILURE_LIMIT,
                )
                continue
            raise RuntimeError("reused speaker STT service is no longer available")
        failures = 0
        if current["fingerprint"] != fingerprint:
            raise RuntimeError("reused speaker STT service identity changed")


async def _reuse(cfg: dict, ready_file: Path | None) -> bool:
    port = _validate_port(cfg.get("port", _DEFAULT_PORT))
    pid, checked, listening = await asyncio.to_thread(pid_on_port_checked, port)
    if not checked or (listening and pid is None):
        raise RuntimeError(f"cannot inspect ownership of port {port}")
    if not listening:
        return False
    if not has_ownership_marker(pid, port, "XR_AI_VLLM"):
        raise RuntimeError(f"port {port} belongs to an unmanaged listener; stop it before launching")
    base_url = _base_url(cfg)
    status = await _status(base_url)
    if status is None:
        raise RuntimeError(f"owned speaker service on port {port} is not ready; wait for startup before retrying")
    if status["fingerprint"] != _fingerprint(cfg):
        raise RuntimeError("speaker STT configuration changed; stop the existing speaker service before restarting")
    if await asyncio.to_thread(pid_on_port_checked, port) != (pid, True, True):
        raise RuntimeError(f"listener on port {port} changed during inspection")
    logger.info("speaker ASR already running at {}; reusing", base_url)
    if ready_file is not None:
        ready_file.touch()
    # Persistent-only stacks permit this readiness proxy to exit. Monitored
    # stacks need it to remain alive until the reused service is lost.
    if os.environ.get(_READY_PROCESS_MAY_EXIT_ENV) != "1":
        try:
            await _watch_reused(base_url, status["fingerprint"])
        finally:
            if ready_file is not None:
                ready_file.unlink(missing_ok=True)
    return True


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


def _build_app(server: _Server, cfg: dict, ready_file: Path | None = None):
    identity = _identity(cfg)
    inference_lock = asyncio.Lock()

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        if ready_file is not None:
            ready_file.touch()
        try:
            yield
        finally:
            if ready_file is not None:
                ready_file.unlink(missing_ok=True)

    app = FastAPI(title="Speaker STT", version="0.1.0", lifespan=lifespan)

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
    listener = _listener(cfg)
    try:
        from ._inference import _Models

        cache = Path(cfg["model_cache"])
        cache.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("NEMO_CACHE_DIR", str((cache / "nemo").resolve()))
        os.environ.setdefault("HF_HOME", str((cache / "huggingface").resolve()))
        os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")
        os.environ.setdefault("NEMO_LOGGING_LEVEL", "ERROR")
        models = await asyncio.to_thread(_Models, cfg)
        app = _build_app(_Server(models, max_sessions=max_sessions), cfg, ready_file)
        config = uvicorn.Config(app, log_level="warning")
        uvicorn_server = uvicorn.Server(config)
        logger.info("starting speaker ASR at {}", _base_url(cfg))
        await uvicorn_server.serve(sockets=[listener])
    finally:
        listener.close()
        if ready_file is not None:
            ready_file.unlink(missing_ok=True)


def _run() -> None:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--ready-file", type=Path)
    parser.add_argument("--_serve", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    config_file = args.config if args.config is not None else files(__package__).joinpath("default.yaml")
    try:
        cfg = yaml.safe_load(config_file.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        parser.error(f"could not read config {config_file}: {exc}")
    if not isinstance(cfg, dict):
        parser.error(f"config {config_file} must contain a YAML mapping")

    config_dir = args.config.parent if args.config is not None else Path(__file__).resolve().parent
    cache = Path(cfg.get("model_cache", "../../models"))
    if args.config is None and not (config_dir.parent / "pyproject.toml").is_file():
        cache = Path.cwd() / "models"
    cfg["model_cache"] = str((config_dir / cache).resolve())
    if "cuda_visible_devices" in cfg:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(cfg["cuda_visible_devices"])
    setup_logging("speaker-stt")
    if not args._serve:
        try:
            if asyncio.run(_reuse(cfg, args.ready_file)):
                return
        except RuntimeError as exc:
            raise SystemExit(f"[speaker_stt] {exc}") from exc
        port = _validate_port(cfg.get("port", _DEFAULT_PORT))
        cmd = [sys.executable, "-m", "speaker_stt", "--_serve"]
        if args.config is not None:
            cmd += ["--config", str(args.config)]
        if args.ready_file is not None:
            cmd += ["--ready-file", str(args.ready_file)]
        child_env = os.environ | {
            "XR_AI_VLLM_MANAGED": "1",
            "XR_AI_VLLM_PORT": str(port),
        }
        child_env.pop(_READY_PROCESS_MAY_EXIT_ENV, None)
        os.execvpe(sys.executable, cmd, child_env)
    try:
        asyncio.run(_serve(cfg, args.ready_file))
    except OSError as exc:
        if exc.errno == errno.EADDRINUSE:
            raise SystemExit("[speaker_stt] port is already in use; wait for the managed service startup") from exc
        raise
    except asyncio.CancelledError:
        pass


if __name__ == "__main__":
    _run()
