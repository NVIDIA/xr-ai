# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
pocket_tts_server — Pocket TTS HTTP server.

Pocket TTS is a compact, streaming-capable model. This wrapper exposes the
repository's existing OpenAI-compatible API:

    POST /v1/audio/speech
    GET  /v1/models
    GET  /health

Model weights and the precomputed voice embedding come from Kyutai model
repositories on Hugging Face. The selected model and voice are loaded before
the service reports ready.

Uses packaged defaults with any settings specified by --config <path>.yaml.

Config keys
-----------
    voice:        str   Must be "bill_boerst" (required)
    language:     str   Pocket TTS language/model variant (default: "english")
    device:       str   "cpu", "cuda", or "auto" (default: "auto")
    cuda_visible_devices: str  CUDA device indices exposed to Pocket TTS.
    port:         int   HTTP port (default: 8105)
    host:         str   Bind address (default: "0.0.0.0")
    startup_timeout_s: float  Seconds allowed for a cold start (default: 600)
    model_cache:  str   Hugging Face cache path, resolved relative to this YAML.
                        Fallback for an explicit YAML with no cache: ../../models
"""
import asyncio
import io
import math
import os
import signal
import socket
import sys
import tempfile
import threading
import wave
from contextlib import suppress
from pathlib import Path

import anyio
import yaml
from _xr_ai_service_config import parse_cli, require_strings
from loguru import logger
from xr_ai_logging import setup_logging

_SERVICE = "pocket_tts_server"
_DEFAULT_PORT = 8105
_DEFAULT_STARTUP_TIMEOUT_S = 600.0
_SUPPORTED_VOICES = frozenset({"bill_boerst"})


class _SynthesisCancelled(RuntimeError):
    """A queued request was abandoned before generation started."""


async def _await_cleanup(task: asyncio.Task):
    """Wait for a cleanup task even when the caller is repeatedly cancelled."""
    with anyio.CancelScope(shield=True):
        while not task.done():
            try:
                await asyncio.shield(task)
            except asyncio.CancelledError:
                continue
    return task.result()


def _parse_startup_timeout(value: object) -> float:
    """Return a positive finite startup timeout from user configuration."""
    try:
        timeout_s = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(
            "'startup_timeout_s' must be a finite number greater than zero"
        ) from exc
    if isinstance(value, bool) or not math.isfinite(timeout_s) or timeout_s <= 0:
        raise ValueError(
            "'startup_timeout_s' must be a finite number greater than zero"
        )
    return timeout_s


def _resolve_model_cache(cfg: dict, yaml_dir: Path) -> Path:
    raw = cfg.get("model_cache", "../../models")
    p = Path(raw)
    if not p.is_absolute():
        p = (yaml_dir / p).resolve()
    p.mkdir(parents=True, exist_ok=True)
    return p


def _cached_hub_file(uri: str) -> Path | None:
    """Resolve a Pocket TTS ``hf://<repo>/<file>[@revision]`` from the cache.

    Uses a pure cache lookup: even with ``local_files_only``,
    ``hf_hub_download`` can build request headers, which some Hub releases
    resolve over the network.
    """
    from huggingface_hub import try_to_load_from_cache

    if not uri.startswith("hf://"):
        return Path(uri)
    path, _, revision = uri.removeprefix("hf://").partition("@")
    owner, name, filename = path.split("/", 2)
    cached = try_to_load_from_cache(
        repo_id=f"{owner}/{name}", filename=filename, revision=revision or None
    )
    return Path(cached) if isinstance(cached, str) else None


def _localize(value, missing: list[str]):
    """Replace each ``hf://`` reference in a config tree with its cached path."""
    if isinstance(value, dict):
        return {key: _localize(item, missing) for key, item in value.items()}
    if isinstance(value, list):
        return [_localize(item, missing) for item in value]
    if isinstance(value, str) and value.startswith("hf://"):
        path = _cached_hub_file(value)
        if path is None:
            missing.append(value)
            return value
        return str(path)
    return value


def _cached_artifacts(language: str, voice: str) -> tuple[dict, Path, bool] | None:
    """Return a cache-local model config, voice state file, and cloning flag.

    Returns ``None`` when an artifact is not cached, so the caller can fall back
    to Pocket TTS's own downloads. Makes no network request. With
    ``HF_HUB_OFFLINE`` set, a missing artifact fails here and names it.
    """
    from huggingface_hub import constants
    from pocket_tts.utils.config import CONFIGS_DIR
    from pocket_tts.utils.utils import get_predefined_voice

    config = yaml.safe_load((CONFIGS_DIR / f"{language}.yaml").read_text())
    gated = config.pop("weights_path", None)
    ungated = config.pop("weights_path_without_voice_cloning", None)
    missing: list[str] = []
    config = _localize(config, missing)

    # Pocket TTS prefers the gated voice-cloning weights and falls back to the
    # ungated ones. Either serves the predefined voice, so a cached ungated
    # file is a hit; otherwise every start without gated access would retry
    # the Hub before falling back.
    voice_cloning = False
    if gated or ungated:
        weights = _cached_hub_file(gated) if gated else None
        voice_cloning = weights is not None
        if weights is None and ungated:
            weights = _cached_hub_file(ungated)
        if weights is None:
            missing.append(ungated or gated)
        else:
            config["weights_path"] = str(weights)

    voice_uri = get_predefined_voice(language=language, name=voice)
    voice_state = _cached_hub_file(voice_uri)
    if voice_state is None:
        missing.append(voice_uri)

    if not missing:
        return config, voice_state, voice_cloning
    if constants.HF_HUB_OFFLINE:
        raise RuntimeError(
            f"Pocket TTS language {language!r} voice {voice!r} is not cached "
            f"under {constants.HF_HUB_CACHE}, and HF_HUB_OFFLINE is set. "
            f"Missing: {', '.join(missing)}. Start once with network access "
            "to download it, or unset HF_HUB_OFFLINE."
        )
    return None


def _validate_voice_and_device(voice: str, device: str) -> None:
    if voice not in _SUPPORTED_VOICES:
        choices = ", ".join(sorted(_SUPPORTED_VOICES))
        raise ValueError(f"unsupported Pocket TTS voice {voice!r}; this release supports: {choices}")
    if device not in ("auto", "cpu", "cuda"):
        raise ValueError("Pocket TTS device must be 'cpu', 'cuda', or 'auto'")


class _PocketTTSBackend:
    """Thread-safe Pocket TTS voice loader and synthesizer."""

    def __init__(self, voice: str, language: str, device: str = "auto") -> None:
        self._voice_name = voice
        self._language = language
        self._requested_device = device
        self._device = "cpu"
        self._model = None
        self._voice_state = None
        self._load_lock = threading.Lock()
        self._generation_lock = threading.Lock()

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        with self._load_lock:
            if self._model is not None:
                return
            _validate_voice_and_device(self._voice_name, self._requested_device)

            import torch
            from pocket_tts import TTSModel

            device = self._requested_device
            if device == "auto":
                device = "cuda" if torch.cuda.is_available() else "cpu"
            if device == "cuda" and not torch.cuda.is_available():
                raise RuntimeError("Pocket TTS requested CUDA, but CUDA is unavailable")

            logger.info("Loading Pocket TTS language {!r} on {}…", self._language, device)
            cached = _cached_artifacts(self._language, self._voice_name)
            if cached is None:
                model = TTSModel.load_model(language=self._language)
                voice = self._voice_name
            else:
                config, voice, voice_cloning = cached
                logger.info("Loading cached Pocket TTS artifacts")
                # load_model accepts only a YAML path for a custom config.
                with tempfile.TemporaryDirectory() as directory:
                    config_path = Path(directory) / f"{self._language}.yaml"
                    config_path.write_text(yaml.safe_dump(config))
                    model = TTSModel.load_model(config=config_path)
                model.has_voice_cloning = voice_cloning
            if device != "cpu":
                model.to(device)
            logger.info("Loading voice {!r}…", self._voice_name)
            voice_state = model.get_state_for_audio_prompt(voice)
            self._model = model
            self._voice_state = voice_state
            self._device = device
            weights = (
                "gated voice-cloning"
                if model.has_voice_cloning
                else "ungated no-voice-cloning fallback"
            )
            logger.info(
                "Pocket TTS ready  sample_rate={} device={} weights={}",
                model.sample_rate,
                device,
                weights,
            )

    @property
    def ready(self) -> bool:
        return self._model is not None

    @property
    def sample_rate(self) -> int:
        self._ensure_loaded()
        return self._model.sample_rate

    @staticmethod
    def _pcm(audio) -> bytes:
        return (
            (audio.reshape(-1).clamp(-1, 1) * 32767)
            .short()
            .detach()
            .cpu()
            .numpy()
            .tobytes()
        )

    def stream(
        self,
        text: str,
        cancelled: threading.Event | None = None,
    ):
        """Yield signed 16-bit mono PCM as Pocket TTS generates it."""

        self._ensure_loaded()
        if not text.strip():
            return
        with self._generation_lock:
            if cancelled is not None and cancelled.is_set():
                return
            upstream = iter(self._model.generate_audio_stream(self._voice_state, text))
            try:
                for audio in upstream:
                    if cancelled is not None and cancelled.is_set():
                        break
                    yield self._pcm(audio)
            finally:
                # Pocket TTS owns background generator/decoder threads until
                # its iterator is exhausted. Drain abandoned output while
                # retaining the model lock so another request cannot overlap.
                for _ in upstream:
                    pass

    def warmup(self) -> None:
        """Pay CUDA's one-time kernel startup cost before reporting ready."""

        self._ensure_loaded()
        if self._device == "cuda":
            logger.info("Warming Pocket TTS CUDA kernels…")
            for _chunk in self.stream("Ready."):
                pass

    def synthesize(
        self,
        text: str,
        response_format: str = "wav",
        cancelled: threading.Event | None = None,
    ) -> bytes:
        """Synthesize text to WAV or signed 16-bit mono PCM bytes."""
        if response_format not in {"wav", "pcm"}:
            raise ValueError(
                f"Pocket TTS supports response_format 'wav' or 'pcm', "
                f"got {response_format!r}"
            )
        self._ensure_loaded()

        pcm = b""
        if text.strip():
            with self._generation_lock:
                if cancelled is not None and cancelled.is_set():
                    raise _SynthesisCancelled
                audio = self._model.generate_audio(self._voice_state, text)
            pcm = self._pcm(audio)
        if response_format == "pcm":
            return pcm

        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(self.sample_rate)
            wf.writeframes(pcm)
        return buf.getvalue()


def _build_app(cfg: dict, _model_cache: Path):
    from fastapi import FastAPI, HTTPException, Request
    from fastapi.responses import Response, StreamingResponse
    from pydantic import BaseModel

    voice_name = cfg["voice"]
    language = str(cfg.get("language", "english"))
    device = str(cfg.get("device", "auto"))
    backend = _PocketTTSBackend(voice_name, language, device)
    generation_lock = asyncio.Lock()

    app = FastAPI(title="Pocket TTS Server", version="0.1.0")

    class SpeechRequest(BaseModel):
        model:           str   = voice_name
        input:           str
        voice:           str   = "default"
        speed:           float = 1.0
        response_format: str   = "wav"
        stream:          bool  = False

    @app.get("/health")
    def health():
        if not backend.ready:
            raise HTTPException(status_code=503, detail="model not loaded")
        return {"status": "ok", "service": _SERVICE}

    @app.get("/v1/models")
    def list_models():
        return {
            "object": "list",
            "data": [{"id": voice_name, "object": "model", "owned_by": "local"}],
        }

    @app.post("/v1/audio/speech")
    async def synthesize(req: SpeechRequest, request: Request):
        loop = asyncio.get_running_loop()
        cancelled = threading.Event()
        if req.stream:
            if req.response_format != "pcm":
                raise HTTPException(
                    status_code=400,
                    detail="streaming Pocket TTS requires response_format 'pcm'",
                )

            queue: asyncio.Queue = asyncio.Queue()
            stream_end = object()

            def publish(item: object) -> None:
                try:
                    loop.call_soon_threadsafe(queue.put_nowait, item)
                except RuntimeError:
                    pass

            def generate_audio() -> None:
                error: Exception | None = None
                stream = None
                try:
                    stream = backend.stream(req.input, cancelled)
                    for chunk in stream:
                        publish(chunk)
                except Exception as exc:
                    error = exc
                finally:
                    if stream is not None:
                        try:
                            stream.close()
                        except Exception as exc:
                            if error is None:
                                error = exc
                    if error is not None:
                        publish(error)
                    publish(stream_end)

            async def produce_audio() -> None:
                try:
                    async with generation_lock:
                        if cancelled.is_set() or await request.is_disconnected():
                            raise _SynthesisCancelled
                        worker = asyncio.create_task(asyncio.to_thread(generate_audio))
                        try:
                            await asyncio.shield(worker)
                        except asyncio.CancelledError:
                            cancelled.set()
                            await _await_cleanup(worker)
                            raise
                except (Exception, asyncio.CancelledError) as exc:
                    queue.put_nowait(exc)
                    queue.put_nowait(stream_end)

            producer = asyncio.create_task(produce_audio())
            try:
                first = await queue.get()
            except asyncio.CancelledError:
                cancelled.set()
                await _await_cleanup(producer)
                raise

            if isinstance(first, BaseException):
                await _await_cleanup(producer)
                if isinstance(first, _SynthesisCancelled):
                    raise HTTPException(status_code=499, detail="request cancelled")
                if isinstance(first, ValueError):
                    raise HTTPException(status_code=400, detail=str(first)) from first
                raise first

            async def stream_audio():
                item = first
                try:
                    while item is not stream_end:
                        if isinstance(item, BaseException):
                            raise item
                        yield item
                        item = await queue.get()
                finally:
                    cancelled.set()
                    await _await_cleanup(producer)

            return StreamingResponse(
                stream_audio(),
                media_type="audio/pcm",
                headers={
                    "x-audio-sample-rate": str(backend.sample_rate),
                    "x-audio-channels": "1",
                },
            )
        try:
            # Waiting for this lock is cancellable, unlike a worker blocked on
            # the model's thread lock. Re-check the connection after acquiring
            # it so abandoned queued sentences never enter Pocket generation.
            async with generation_lock:
                if await request.is_disconnected():
                    raise HTTPException(status_code=499, detail="request disconnected")
                audio_bytes = await loop.run_in_executor(
                    None,
                    backend.synthesize,
                    req.input,
                    req.response_format,
                    cancelled,
                )
        except asyncio.CancelledError:
            cancelled.set()
            raise
        except _SynthesisCancelled as exc:
            raise HTTPException(status_code=499, detail="request cancelled") from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        media_type = "audio/pcm" if req.response_format == "pcm" else "audio/wav"
        return Response(content=audio_bytes, media_type=media_type)

    return app, backend


async def _load_backend(
    backend: _PocketTTSBackend,
) -> None:
    """Initialize Pocket TTS without letting stuck native work block shutdown."""
    loop = asyncio.get_running_loop()
    loaded = loop.create_future()

    def _publish(error: BaseException | None) -> None:
        if loaded.done():
            return
        if error is None:
            loaded.set_result(None)
        else:
            loaded.set_exception(error)

    def _load() -> None:
        error: BaseException | None = None
        try:
            backend._ensure_loaded()
            backend.warmup()
        except BaseException as exc:
            error = exc
        try:
            loop.call_soon_threadsafe(_publish, error)
        except RuntimeError:
            # A startup timeout closes the loop while the daemon loader is
            # still unwinding. The process is already exiting in that case.
            pass

    threading.Thread(target=_load, name="pocket-model-loader", daemon=True).start()
    await loaded


async def _run(
    cfg: dict,
    yaml_dir: Path,
    ready_file: Path | None = None,
) -> None:
    import uvicorn

    if not cfg.get("voice"):
        logger.error("'voice' is required in config")
        sys.exit(1)

    model_cache = _resolve_model_cache(cfg, yaml_dir)
    cuda_vis = cfg.get("cuda_visible_devices")
    if cuda_vis is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(cuda_vis)
    os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")
    os.environ.setdefault("HF_XET_CACHE", str(model_cache / "pocket" / "xet"))
    os.environ.setdefault("HF_HOME", str(model_cache / "pocket" / "huggingface"))
    startup_timeout_s = _parse_startup_timeout(
        cfg.get("startup_timeout_s", _DEFAULT_STARTUP_TIMEOUT_S)
    )
    port = int(cfg.get("port", _DEFAULT_PORT))
    host = cfg.get("host", "0.0.0.0")

    family = socket.AF_INET6 if ":" in host else socket.AF_INET
    with socket.create_server((host, port), family=family) as listener:
        listener.setblocking(False)
        app, backend = _build_app(cfg, model_cache)
        config = uvicorn.Config(app, host=host, port=port, log_level="warning")
        server = uvicorn.Server(config)

        marker = None
        task = None
        try:
            try:
                async with asyncio.timeout(startup_timeout_s):
                    await _load_backend(backend)
                    task = asyncio.create_task(server.serve(sockets=[listener]))
                    while not server.started:
                        if task.done():
                            await task
                            if server.should_exit and not server.lifespan.should_exit:
                                return
                            raise RuntimeError("HTTP server stopped before becoming ready")
                        await asyncio.sleep(0.05)
            except TimeoutError as exc:
                if task is not None:
                    task.cancel()
                    with suppress(asyncio.CancelledError):
                        await task
                raise TimeoutError(
                    f"server did not become ready within {startup_timeout_s:g} seconds"
                ) from exc

            if not server.should_exit:
                if ready_file is not None:
                    marker = ready_file.open("x")
                logger.info("Ready at {}:{}", host, listener.getsockname()[1])
            await asyncio.shield(task)
        finally:
            try:
                if marker is not None:
                    with marker, suppress(FileNotFoundError):
                        if os.path.samestat(os.fstat(marker.fileno()), ready_file.lstat()):
                            ready_file.unlink()
            finally:
                if task is not None and not task.done():
                    server.should_exit = True
                    await task


def _validate_config(cfg: dict) -> None:
    require_strings(cfg, "language", "voice", "device")
    _validate_voice_and_device(cfg["voice"], cfg["device"])
    _parse_startup_timeout(cfg["startup_timeout_s"])


def _merge_config(defaults: dict, overrides: dict) -> dict:
    # Existing standalone configs select CPU when CUDA is unavailable.
    return defaults | {"device": "auto"} | overrides


def run() -> None:
    sys.stdout.reconfigure(line_buffering=True)
    sys.stderr.reconfigure(line_buffering=True)

    cfg, yaml_dir, ready_file = parse_cli(
        __file__, package_name=__package__, description=__doc__,
        merge=_merge_config, validate=_validate_config,
    )
    setup_logging("tts-pocket")

    # Uvicorn replays captured signals after shutdown. Keep TERM in Python so
    # cancellation unwinds the listener and readiness-file cleanup.
    previous = signal.signal(signal.SIGTERM, signal.default_int_handler)
    try:
        asyncio.run(_run(cfg, yaml_dir, ready_file=ready_file))
    except KeyboardInterrupt:
        pass
    except Exception as exc:
        raise SystemExit(f"[pocket_tts_server] {exc}") from None
    finally:
        signal.signal(signal.SIGTERM, previous)


if __name__ == "__main__":
    run()
