"""FastAPI real-time inference server backed by ONNX Runtime."""

from __future__ import annotations

import json
import os
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from signbridge.common.landmarks import ROWS_PER_FRAME
from signbridge.features.extract import extract_features
from signbridge.features.preprocess import preprocess

MODEL_PATH = Path(os.getenv("SIGNBRIDGE_MODEL_PATH", "artifacts/models/convgru_fold0.onnx"))
LABEL_MAP_PATH = Path(
    os.getenv("SIGNBRIDGE_LABEL_MAP", "data/raw/sign_to_prediction_index_map.json")
)
MAX_LEN = int(os.getenv("SIGNBRIDGE_MAX_LEN", "64"))

_state: dict[str, Any] = {}


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits)
    exps: np.ndarray = np.exp(shifted)
    probs: np.ndarray = exps / np.sum(exps)
    return probs


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    if not MODEL_PATH.exists():
        raise RuntimeError(f"ONNX model not found at {MODEL_PATH}")
    if not LABEL_MAP_PATH.exists():
        raise RuntimeError(f"Label map not found at {LABEL_MAP_PATH}")

    with LABEL_MAP_PATH.open("r", encoding="utf-8") as f:
        sign_to_idx: dict[str, int] = json.load(f)
    idx_to_sign: dict[int, str] = {int(v): str(k) for k, v in sign_to_idx.items()}

    sess = ort.InferenceSession(str(MODEL_PATH), providers=["CPUExecutionProvider"])
    _state["session"] = sess
    _state["idx_to_sign"] = idx_to_sign
    yield
    _state.clear()


app = FastAPI(title="SignBridge Inference API", version="0.1.0", lifespan=lifespan)


class PredictRequest(BaseModel):
    landmarks: list[list[list[float | None]]] = Field(
        ...,
        description="Raw landmark sequence with shape (T, 543, 3); null values map to NaN.",
    )
    top_k: int = Field(default=5, ge=1, le=20)


class PredictionItem(BaseModel):
    sign: str
    probability: float


class PredictResponse(BaseModel):
    predictions: list[PredictionItem]
    latency_ms: float


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "model_loaded": "session" in _state,
        "model_path": str(MODEL_PATH),
    }


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest) -> PredictResponse:
    if "session" not in _state:
        raise HTTPException(status_code=503, detail="Model not loaded")

    raw = np.array(req.landmarks, dtype=np.float32)
    if raw.ndim != 3 or raw.shape[1] != ROWS_PER_FRAME or raw.shape[2] != 3:
        raise HTTPException(
            status_code=422,
            detail=(
                f"Expected shape (T, {ROWS_PER_FRAME}, 3), got {tuple(raw.shape)}"
            ),
        )

    t0 = time.perf_counter()
    seq, mask = preprocess(raw, max_len=MAX_LEN)
    feats = extract_features(seq, include_velocity=True)

    sess: ort.InferenceSession = _state["session"]
    logits = np.asarray(
        sess.run(
            ["logits"],
            {"features": feats[None, :, :], "mask": mask[None, :]},
        )[0][0],
        dtype=np.float32,
    )
    probs = _softmax(logits)
    top_idx = np.argsort(probs)[::-1][: req.top_k]

    idx_to_sign: dict[int, str] = _state["idx_to_sign"]
    preds = [
        PredictionItem(sign=idx_to_sign[int(i)], probability=float(probs[int(i)]))
        for i in top_idx
    ]
    latency_ms = (time.perf_counter() - t0) * 1000.0
    return PredictResponse(predictions=preds, latency_ms=latency_ms)