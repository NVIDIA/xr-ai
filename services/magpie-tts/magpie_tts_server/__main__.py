# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
magpie_tts_server — OpenAI-compatible Text-to-Speech server.

Loads nvidia/magpie_tts_multilingual_357m (NeMo TTS) in-process and serves an
OpenAI-compatible speech API:

    POST /v1/audio/speech
    GET  /v1/models

Response formats: wav (default), pcm (raw signed-16-bit LE at sample_rate Hz)

Uses packaged defaults with any settings specified by --config <path>.yaml.

Config keys
-----------
    model:          str   NeMo TTS model name (required)
    model_revision: str   HuggingFace commit hash to pin (optional, HF models only).
                          The packaged pin applies only to the packaged model.
    device:         str   "cuda" | "cpu" | "auto" (default: "auto")
    port:           int   HTTP port (default: 8104)
    host:           str   Bind address (default: "0.0.0.0")
    sample_rate:    int   Output sample rate Hz (default: 22050)
    model_cache:    str   NeMo + Hugging Face weight cache.
                          Explicit relative paths resolve beside this YAML.
                          Omitted cache inherits packaged ~/.cache/xr-ai/models
                          for both checkouts and installed wheels.
"""
import asyncio
import io
import os
import signal
import sys
import threading
from contextlib import suppress
from pathlib import Path, PurePosixPath

from loguru import logger
from _xr_ai_service_config import parse_cli, require_strings
from _xr_ai_service_config.listeners import bind_listeners
from xr_ai_logging import setup_logging

_DEFAULT_PORT        = 8104
_DEFAULT_SAMPLE_RATE = 22050  # NeMo FastPitch/VITS native rate


def _resolve_model_cache(cfg: dict, yaml_dir: Path) -> Path:
    raw = cfg.get("model_cache", "../../models")
    p   = Path(raw)
    if not p.is_absolute():
        p = (yaml_dir / p).resolve()
    p.mkdir(parents=True, exist_ok=True)
    return p


def _cached_nemo_checkpoint(model_name: str, revision: str | None) -> str | None:
    """Return the cached ``.nemo`` checkpoint of a Hub model, or ``None``.

    Makes no network request. With ``HF_HUB_OFFLINE`` set, an uncached
    checkpoint fails here with the model and revision instead of inside NeMo.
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
        path = try_to_load_from_cache(
            repo_id=model_name, filename=filename, revision=revision
        )
    except HFValidationError:
        return None  # not a Hub repository ID
    if isinstance(path, str):
        return path
    if constants.HF_HUB_OFFLINE:
        raise RuntimeError(
            f"{model_name} (revision {revision or 'main'}, file {filename}) "
            f"is not cached under {constants.HF_HUB_CACHE}, and "
            "HF_HUB_OFFLINE is set. Start once with network access to "
            "download it, or unset HF_HUB_OFFLINE."
        )
    if not get_token():
        raise RuntimeError(f"{model_name} is not cached. Export HF_TOKEN before downloading it.")
    return None


class _TtsBackend:
    """Thread-safe lazy loader for NeMo TTS models."""

    def __init__(self, model_name: str, device: str, sample_rate: int,
                 model_cache: Path, revision: str | None = None) -> None:
        self._model_name = model_name
        self._device     = device
        self._sample_rate = sample_rate
        self._cache      = model_cache
        self._revision   = revision
        self._model      = None
        self._lock       = threading.Lock()

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        with self._lock:
            if self._model is not None:
                return
            import torch
            from nemo.collections.tts.models.magpietts import MagpieTTSModel

            device = self._device
            if device == "auto":
                device = "cuda" if torch.cuda.is_available() else "cpu"

            logger.info("Loading NeMo TTS {!r} on {}…", self._model_name, device)
            checkpoint = _cached_nemo_checkpoint(self._model_name, self._revision)
            if checkpoint:
                logger.info("Restoring cached checkpoint {}", checkpoint)
                model = MagpieTTSModel.restore_from(restore_path=checkpoint)
            elif self._revision and "/" in self._model_name:
                # Download a pinned revision from HuggingFace directly, then
                # restore from the cached .nemo file.  NeMo's from_pretrained()
                # always pulls HEAD, so we bypass it when a revision is pinned.
                import nemo
                from huggingface_hub import hf_hub_download
                from huggingface_hub import get_token as _get_hf_token

                nemo_filename = PurePosixPath(self._model_name).name + ".nemo"
                logger.info("Pinned HF revision {!r} — downloading {} …",
                            self._revision, nemo_filename)
                nemo_path = hf_hub_download(
                    repo_id=self._model_name,
                    filename=nemo_filename,
                    revision=self._revision,
                    library_name="nemo",
                    library_version=nemo.__version__,
                    token=_get_hf_token(),
                )
                logger.info("Restoring from {}", nemo_path)
                model = MagpieTTSModel.restore_from(restore_path=nemo_path)
            else:
                model = MagpieTTSModel.from_pretrained(self._model_name)
            model.eval()
            if device == "cuda":
                model = model.cuda()
            self._model = model
            logger.info("TTS model ready.")

    @property
    def ready(self) -> bool:
        return self._model is not None

    def synthesize(self, text: str) -> bytes:
        """Synthesize text → WAV bytes. Synchronous — call from a thread pool."""
        import io as _io
        import soundfile as sf
        import torch

        self._ensure_loaded()

        # Magpie TTS is not re-entrant — serialize all synthesis calls.
        with self._lock:
            with torch.inference_mode():
                # do_tts returns (audio, audio_len): audio shape (1, T), audio_len shape (1,)
                audio, audio_len = self._model.do_tts(text)

        length   = int(audio_len[0].item())
        audio_np = audio[0, :length].cpu().float().numpy()
        buf = _io.BytesIO()
        sf.write(buf, audio_np, self._sample_rate, format="WAV", subtype="PCM_16")
        return buf.getvalue()


def _build_app(cfg: dict, model_cache: Path):
    from fastapi import FastAPI
    from fastapi.responses import Response
    from pydantic import BaseModel

    model_name  = cfg["model"]
    device      = cfg.get("device", "auto")
    sample_rate = int(cfg.get("sample_rate", _DEFAULT_SAMPLE_RATE))
    revision    = cfg.get("model_revision") or None

    backend = _TtsBackend(model_name, device, sample_rate, model_cache, revision=revision)

    app = FastAPI(title="TTS Server", version="0.1.0")

    class SpeechRequest(BaseModel):
        model:           str   = model_name
        input:           str
        voice:           str   = "default"   # magpie is multilingual; voice ignored
        speed:           float = 1.0         # speed not yet supported
        response_format: str   = "wav"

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

    @app.post("/v1/audio/speech")
    async def synthesize(req: SpeechRequest):
        loop = asyncio.get_running_loop()
        wav_bytes = await loop.run_in_executor(None, backend.synthesize, req.input)

        if req.response_format == "pcm":
            import soundfile as sf
            audio, _ = sf.read(io.BytesIO(wav_bytes), dtype="int16")
            return Response(content=audio.tobytes(), media_type="audio/pcm")

        return Response(content=wav_bytes, media_type="audio/wav")

    return app, backend


async def _run(cfg: dict, yaml_dir: Path, ready_file: Path | None = None) -> None:
    import uvicorn

    if not cfg.get("model"):
        logger.error("'model' is required in config")
        sys.exit(1)

    model_cache = _resolve_model_cache(cfg, yaml_dir)

    os.environ.setdefault("NEMO_CACHE_DIR", str(model_cache / "nemo"))
    os.environ.setdefault("HF_HOME", str(model_cache / "huggingface"))
    os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")

    port = int(cfg.get("port", _DEFAULT_PORT))
    host = cfg.get("host", "0.0.0.0")

    with bind_listeners(host, port) as listeners:
        app, backend = _build_app(cfg, model_cache)
        # Before readiness the model loader may be blocked in native code.
        # Process termination releases the listener without waiting for Python's
        # default executor to join an uninterruptible load.
        previous_term = signal.signal(signal.SIGTERM, signal.SIG_DFL)
        previous_int = signal.signal(signal.SIGINT, signal.SIG_DFL)
        try:
            await asyncio.to_thread(backend._ensure_loaded)
        finally:
            signal.signal(signal.SIGINT, previous_int)
            signal.signal(signal.SIGTERM, previous_term)
        config = uvicorn.Config(app, host=host, port=port, log_level="warning")
        server = uvicorn.Server(config)

        marker = None
        task = asyncio.create_task(server.serve(sockets=listeners))
        try:
            while not server.started:
                if task.done():
                    await task
                    if server.should_exit and not server.lifespan.should_exit:
                        return
                    raise RuntimeError("HTTP server stopped before becoming ready")
                await asyncio.sleep(0.05)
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
                if not task.done():
                    server.should_exit = True
                    await task


def _merge_config(defaults: dict, overrides: dict) -> dict:
    config = defaults | overrides
    if config["model"] != defaults["model"] and "model_revision" not in overrides:
        config.pop("model_revision", None)
    return config


def _validate_config(cfg: dict) -> None:
    require_strings(cfg, "model", "device")
    if cfg["device"] not in ("auto", "cpu", "cuda"):
        raise ValueError("device must be 'auto', 'cpu', or 'cuda'")
    rate = cfg["sample_rate"]
    if isinstance(rate, str) and rate.isascii() and rate.isdecimal():
        rate = int(rate)
    if type(rate) is not int or rate <= 0:
        raise ValueError("sample_rate must be a positive integer")


def run() -> None:
    sys.stdout.reconfigure(line_buffering=True)
    sys.stderr.reconfigure(line_buffering=True)

    cfg, yaml_dir, ready_file = parse_cli(
        __file__, package_name=__package__, description=__doc__,
        merge=_merge_config,
        validate=_validate_config,
    )
    setup_logging("tts-magpie")

    # Uvicorn replays captured signals after shutdown. Keep TERM in Python so
    # cancellation unwinds the listener and readiness-file cleanup.
    previous = signal.signal(signal.SIGTERM, signal.default_int_handler)
    try:
        asyncio.run(_run(cfg, yaml_dir, ready_file=ready_file))
    except KeyboardInterrupt:
        pass
    except OSError as exc:
        raise SystemExit(f"[magpie_tts_server] {exc}") from None
    finally:
        signal.signal(signal.SIGTERM, previous)


if __name__ == "__main__":
    run()
