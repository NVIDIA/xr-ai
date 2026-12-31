# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
stt_server — OpenAI-compatible Speech-to-Text server.

Loads nvidia/parakeet-tdt-0.6b-v3 (NeMo ASR) in-process and serves an
OpenAI-compatible transcription API:

    POST /v1/audio/transcriptions   (multipart/form-data)
    GET  /v1/models

Uses packaged defaults with any settings specified by --config <path>.yaml.

Config keys
-----------
    model:             str    NeMo / HuggingFace model name (required)
    device:            str    "cuda" | "cpu" | "auto" (default: "auto")
    port:              int    HTTP port (default: 8103)
    host:              str    Bind address (default: "0.0.0.0")
    startup_timeout_s: float  Seconds allowed for a cold start (default: 600)
    model_cache:       str   NeMo + Hugging Face weight cache.
                              Explicit relative paths resolve beside this YAML.
                              Omitted cache inherits packaged ~/.cache/xr-ai/models
                              for both checkouts and installed wheels.
"""
import asyncio
import math
import os
import signal
import sys
import tempfile
import threading
import warnings
from contextlib import suppress
from pathlib import Path, PurePosixPath

# Silence verbose third-party startup chatter that floods the launcher's
# terminal and the per-run log file. Set before any import that pulls in
# NeMo (which reads NEMO_LOGGING_LEVEL at import time), numexpr (reads
# NUMEXPR_MAX_THREADS), or pydub (whose import-time ffmpeg probe emits a
# RuntimeWarning). Users can override any of these via the env.
os.environ.setdefault("NEMO_LOGGING_LEVEL",  "ERROR")
os.environ.setdefault("NUMEXPR_MAX_THREADS", "16")
warnings.filterwarnings(
    "ignore", message="Couldn't find ffmpeg or avconv", category=RuntimeWarning,
)

from loguru import logger
from _xr_ai_service_config import parse_cli, require_strings
from _xr_ai_service_config.listeners import bind_listeners
from xr_ai_logging import setup_logging

_DEFAULT_PORT              = 8103
_DEFAULT_STARTUP_TIMEOUT_S = 600.0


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
    p   = Path(raw)
    if not p.is_absolute():
        p = (yaml_dir / p).resolve()
    p.mkdir(parents=True, exist_ok=True)
    return p


def _cached_nemo_checkpoint(model_name: str) -> str | None:
    """Return the cached ``.nemo`` checkpoint of a Hub model, or ``None``.

    Makes no network request. With ``HF_HUB_OFFLINE`` set, an uncached
    checkpoint fails here with the model name instead of inside NeMo.
    """
    if "/" not in model_name:
        return None  # NGC catalog name, resolved by NeMo
    from huggingface_hub import constants, get_token, try_to_load_from_cache
    from huggingface_hub.utils import HFValidationError

    # NeMo's Hub loader uses the same file name. hf_hub_download is avoided
    # because even with local_files_only it can build request headers, which
    # some Hub releases resolve over the network.
    filename = PurePosixPath(model_name).name + ".nemo"
    try:
        path = try_to_load_from_cache(repo_id=model_name, filename=filename)
    except HFValidationError:
        return None  # not a Hub repository ID
    if isinstance(path, str):
        return path
    if constants.HF_HUB_OFFLINE:
        raise RuntimeError(
            f"{model_name} (revision main, file {filename}) is not cached "
            f"under {constants.HF_HUB_CACHE}, and HF_HUB_OFFLINE is set. "
            "Start once with network access to download it, or unset "
            "HF_HUB_OFFLINE."
        )
    if not get_token():
        raise RuntimeError(f"{model_name} is not cached. Export HF_TOKEN before downloading it.")
    return None


class _AsrBackend:
    """Thread-safe lazy loader for NeMo ASR models."""

    def __init__(self, model_name: str, device: str, model_cache: Path) -> None:
        self._model_name = model_name
        self._device     = device
        self._cache      = model_cache
        self._model      = None
        self._lock       = threading.Lock()

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        with self._lock:
            if self._model is not None:
                return
            import torch
            import nemo.collections.asr as nemo_asr

            device = self._device
            if device == "auto":
                device = "cuda" if torch.cuda.is_available() else "cpu"

            logger.info("Loading NeMo ASR {!r} on {}…", self._model_name, device)
            # Both loaders resolve the model subclass from the checkpoint.
            checkpoint = _cached_nemo_checkpoint(self._model_name)
            if checkpoint:
                logger.info("Restoring cached checkpoint {}", checkpoint)
                model = nemo_asr.models.ASRModel.restore_from(restore_path=checkpoint)
            else:
                model = nemo_asr.models.ASRModel.from_pretrained(self._model_name)
            model.eval()
            if device == "cuda":
                model = model.cuda()
            self._model = model
            logger.info("ASR model ready.")

    @property
    def ready(self) -> bool:
        return self._model is not None

    def transcribe(self, audio_path: str) -> str:
        """Synchronous. Call from a thread pool."""
        self._ensure_loaded()
        import torch
        # NeMo ASR .transcribe() is not re-entrant/thread-safe (shared model
        # buffers and, on CUDA, shared device state), and the endpoint
        # dispatches each request to a thread pool — serialize inference on the
        # shared model, mirroring the magpie TTS backend. _ensure_loaded() runs
        # BEFORE acquiring the lock because _lock is non-reentrant and
        # _ensure_loaded() takes it itself (the post-load fast path is lock-free).
        with self._lock:
            with torch.inference_mode():
                results = self._model.transcribe([audio_path], verbose=False)
        # NeMo returns a list of strings (or Hypothesis objects).
        if not results:
            return ""
        r = results[0]
        return str(r.text) if hasattr(r, "text") else str(r)


def _build_app(cfg: dict, model_cache: Path):
    from fastapi import FastAPI, File, Form, UploadFile
    from fastapi.responses import JSONResponse, PlainTextResponse

    model_name = cfg["model"]
    device     = cfg.get("device", "auto")

    backend = _AsrBackend(model_name, device, model_cache)

    app = FastAPI(title="STT Server", version="0.1.0")

    @app.get("/health")
    def health():
        if not backend.ready:
            from fastapi import HTTPException
            raise HTTPException(status_code=503, detail="model not loaded")
        return {"status": "ok"}

    @app.get("/v1/models")
    def list_models():
        return {
            "object": "list",
            "data": [{"id": model_name, "object": "model", "owned_by": "local"}],
        }

    @app.post("/v1/audio/transcriptions")
    async def transcribe(
        file:            UploadFile = File(...),
        response_format: str        = Form("json"),
        # model / language / temperature accepted for API compatibility but not used:
        # transcription uses the loaded model's deterministic decoding.
    ):
        from fastapi import HTTPException
        audio_bytes = await file.read()
        suffix      = Path(file.filename or "audio.wav").suffix or ".wav"
        loop        = asyncio.get_running_loop()

        def _run() -> str:
            tmp_path = None
            try:
                with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
                    tmp.write(audio_bytes)
                    tmp_path = tmp.name
                return backend.transcribe(tmp_path)
            finally:
                if tmp_path:
                    os.unlink(tmp_path)

        try:
            text = await loop.run_in_executor(None, _run)
        except Exception as exc:
            # Full detail goes to the server log only; the wire gets a stable
            # generic message so backend paths and runtime state don't leak.
            logger.exception("transcription failed: {}", exc)
            raise HTTPException(status_code=500, detail="transcription failed") from exc

        if response_format == "text":
            return PlainTextResponse(text)
        return JSONResponse({"text": text})

    return app, backend


async def _load_backend(backend: _AsrBackend) -> None:
    """Initialize Parakeet without letting stuck native work block shutdown."""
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
        except BaseException as exc:
            error = exc
        try:
            loop.call_soon_threadsafe(_publish, error)
        except RuntimeError:
            # A startup timeout closes the loop while the daemon loader is
            # still unwinding. The process is already exiting in that case.
            pass

    threading.Thread(target=_load, name="parakeet-model-loader", daemon=True).start()
    await loaded


async def _run(cfg: dict, yaml_dir: Path, ready_file: Path | None = None) -> None:
    import uvicorn

    if not cfg.get("model"):
        logger.error("'model' is required in config")
        sys.exit(1)

    # GPU selection — set before any CUDA init.
    cuda_vis = cfg.get("cuda_visible_devices")
    if cuda_vis is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(cuda_vis)

    model_cache = _resolve_model_cache(cfg, yaml_dir)

    # Direct NeMo and HuggingFace to the shared model directory.
    os.environ.setdefault("NEMO_CACHE_DIR", str(model_cache / "nemo"))
    os.environ.setdefault("HF_HOME", str(model_cache / "huggingface"))
    os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")

    port = int(cfg.get("port", _DEFAULT_PORT))
    host = cfg.get("host", "0.0.0.0")

    with bind_listeners(host, port) as listeners:
        app, backend = _build_app(cfg, model_cache)
        startup_timeout_s = _parse_startup_timeout(
            cfg.get("startup_timeout_s", _DEFAULT_STARTUP_TIMEOUT_S)
        )
        config = uvicorn.Config(app, host=host, port=port, log_level="warning")
        server = uvicorn.Server(config)

        marker = None
        task = None
        try:
            try:
                async with asyncio.timeout(startup_timeout_s):
                    await _load_backend(backend)
                    task = asyncio.create_task(server.serve(sockets=listeners))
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
                logger.info("Ready at {}:{}", host, listeners[0].getsockname()[1])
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
    require_strings(cfg, "model", "device")
    if cfg["device"] not in ("auto", "cpu", "cuda"):
        raise ValueError("device must be 'auto', 'cpu', or 'cuda'")
    _parse_startup_timeout(cfg["startup_timeout_s"])


def run() -> None:
    sys.stdout.reconfigure(line_buffering=True)
    sys.stderr.reconfigure(line_buffering=True)

    cfg, yaml_dir, ready_file = parse_cli(
        __file__, package_name=__package__, description=__doc__,
        validate=_validate_config,
    )
    setup_logging("stt")

    # Uvicorn replays captured signals after shutdown. Keep TERM in Python so
    # cancellation unwinds the listener and readiness-file cleanup.
    previous = signal.signal(signal.SIGTERM, signal.default_int_handler)
    try:
        asyncio.run(_run(cfg, yaml_dir, ready_file=ready_file))
    except KeyboardInterrupt:
        pass
    except (OSError, TimeoutError, ValueError) as exc:
        raise SystemExit(f"[stt_server] {exc}") from None
    finally:
        signal.signal(signal.SIGTERM, previous)


if __name__ == "__main__":
    run()
