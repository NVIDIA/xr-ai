# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Private inference app for the OCR container; imported only by its tests."""
from __future__ import annotations

import asyncio
import base64
import binascii
import io
import math
import os
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, ConfigDict, Field

MODEL_ID = "nvidia/nemotron-ocr-v2"
MAX_IMAGE_BYTES = 10 * 1024 * 1024
# Upstream pads full-resolution FP16 RGB on CUDA before resizing. Cap that
# square (about 114 MiB for the padded tensor), not just the decoded area.
MAX_PADDED_IMAGE_PIXELS = 20_000_000


class ImageInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    type: Literal["image_url"]
    url: str = Field(max_length=4 * ((MAX_IMAGE_BYTES + 2) // 3) + 64)


class OCRRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    input: list[ImageInput] = Field(min_length=1, max_length=1)
    merge_levels: list[Literal["word", "sentence", "paragraph"]] = Field(
        default=["word"], min_length=1, max_length=1,
    )


def decode_image(url: str) -> Image.Image:
    """Decode bounded inline PNG/JPEG only; never fetch caller-controlled URLs."""
    header, separator, encoded = url.partition(",")
    if not separator or header not in {"data:image/png;base64", "data:image/jpeg;base64"}:
        raise HTTPException(422, "Use a base64 PNG or JPEG data URL")
    try:
        data = base64.b64decode(encoded, validate=True)
        if len(data) > MAX_IMAGE_BYTES:
            raise HTTPException(413, "Image exceeds 10 MiB")
        with Image.open(io.BytesIO(data)) as image:
            if max(image.size) ** 2 > MAX_PADDED_IMAGE_PIXELS:
                raise HTTPException(413, "Image padded-square area exceeds 20 million pixels")
            if image.format not in {"PNG", "JPEG"}:
                raise HTTPException(422, "Only PNG and JPEG images are supported")
            return image.convert("RGB")
    except (ValueError, binascii.Error, UnidentifiedImageError, OSError,
            Image.DecompressionBombError) as exc:
        raise HTTPException(422, "Invalid image") from exc


def _model_snapshot() -> str:
    from huggingface_hub import constants, get_token, snapshot_download
    from huggingface_hub.utils import LocalEntryNotFoundError

    revision = os.environ["OCR_MODEL_REVISION"]
    patterns = ["v2_multilingual/*"]
    try:
        snapshot = snapshot_download(
            MODEL_ID, revision=revision, allow_patterns=patterns, local_files_only=True,
        )
    except LocalEntryNotFoundError:
        pass
    else:
        # Older Hub versions accept any directory at the requested revision.
        if any(path.is_file() for path in (Path(snapshot) / "v2_multilingual").rglob("*")):
            return snapshot
    if constants.HF_HUB_OFFLINE:
        raise RuntimeError(f"{MODEL_ID} is not cached and HF_HUB_OFFLINE is set.")
    if not get_token():
        raise RuntimeError(f"{MODEL_ID} is not cached. Export HF_TOKEN before downloading it.")
    return snapshot_download(MODEL_ID, revision=revision, allow_patterns=patterns)


def load_model():
    import numpy as np
    import torch
    from nemotron_ocr.inference.pipeline_v2 import NemotronOCRV2

    if not torch.cuda.is_available():
        raise RuntimeError("Nemotron OCR requires a CUDA GPU")
    torch.set_num_threads(4)
    length = int(os.environ.get("OCR_INFER_LENGTH", "1024"))
    if length not in (640, 1024):
        raise ValueError("OCR_INFER_LENGTH must be 640 or 1024")
    snapshot = _model_snapshot()
    model = NemotronOCRV2(
        model_dir=f"{snapshot}/v2_multilingual", lang="multi", infer_length=length,
        detector_max_batch_size=1, recognizer_chunk_size=32, relational_chunk_size=32,
    )
    # Warm the detector before readiness; recognition buffers remain input-dependent.
    model(np.full((length, length, 3), 255, dtype=np.uint8), merge_level="word")
    torch.cuda.synchronize()
    return model


def transcribe(model, request: OCRRequest) -> dict:
    import numpy as np
    import torch

    image = decode_image(request.input[0].url)
    with torch.inference_mode():
        predictions = model(np.asarray(image), merge_level=request.merge_levels[0])
    detections = []
    for prediction in predictions:
        bounds = tuple(float(prediction[key]) for key in ("left", "right", "upper", "lower"))
        if not all(math.isfinite(value) for value in bounds):
            raise HTTPException(500, "OCR model returned non-finite bounding-box coordinates")
        # Detector boxes can cross image edges; normalize at the protocol boundary.
        # Validate before clipping so NaN/Inf cannot become plausible coordinates.
        left, right, upper, lower = (min(1.0, max(0.0, value)) for value in bounds)
        left, right = sorted((left, right))
        # Upstream's 'upper' is max-y and 'lower' is min-y.
        top, bottom = sorted((upper, lower))
        detections.append({
            "text_prediction": {
                "text": prediction["text"], "confidence": prediction["confidence"],
            },
            "bounding_box": {"points": [
                {"x": left, "y": top}, {"x": right, "y": top},
                {"x": right, "y": bottom}, {"x": left, "y": bottom},
            ]},
        })
    return {"model": MODEL_ID, "data": [{"index": 0, "text_detections": detections}]}


def build_app(loader=load_model, inference=transcribe) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app):
        app.state.model = await asyncio.to_thread(loader)
        yield
        del app.state.model

    app = FastAPI(lifespan=lifespan)
    busy = threading.Lock()

    @app.get("/v1/health/ready")
    def health():
        if not hasattr(app.state, "model"):
            raise HTTPException(503, "Model is loading")
        return {"ready": True}

    @app.post("/v1/ocr")
    def ocr(request: OCRRequest):
        # FastAPI runs sync endpoints in its thread pool. Keep ownership in
        # that thread so client cancellation cannot unlock an active GPU call.
        if not busy.acquire(blocking=False):
            raise HTTPException(503, "OCR is busy; retry later")
        try:
            return inference(app.state.model, request)
        finally:
            busy.release()

    return app


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(build_app(), host="0.0.0.0", port=8000, workers=1)
