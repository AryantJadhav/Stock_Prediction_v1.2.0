"""HTTP inference interface consumed by the Spring Boot backend."""

from __future__ import annotations

import os
from functools import lru_cache

import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .features import CLASS_NAMES, Candle, closes_from_candles, gaf_channels
from .model import GafCnn

WINDOW_SIZE = 60
app = FastAPI(title="Branch A GAF-CNN", version="0.1.0")


class CandlePayload(BaseModel):
    timestamp: str = Field(min_length=1)
    close: float = Field(gt=0)


class PredictionRequest(BaseModel):
    symbol: str = Field(min_length=1, max_length=30)
    candles: list[CandlePayload]


@lru_cache(maxsize=1)
def load_model() -> tuple[GafCnn, dict]:
    path = os.environ.get("BRANCH_A_MODEL_PATH")
    if not path:
        raise RuntimeError("BRANCH_A_MODEL_PATH is not configured")
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if checkpoint.get("window_size") != WINDOW_SIZE:
        raise RuntimeError("model window size does not match the service window size")
    model = GafCnn()
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model, checkpoint


@app.get("/health")
def health() -> dict:
    try:
        _, metadata = load_model()
        return {"status": "ready", "model_version": metadata.get("model_version", "unknown")}
    except RuntimeError as error:
        return {"status": "not_ready", "reason": str(error)}


@app.post("/predict")
def predict(request: PredictionRequest) -> dict:
    try:
        closes = closes_from_candles(
            [Candle(timestamp=item.timestamp, close=item.close) for item in request.candles],
            expected_window=WINDOW_SIZE,
        )
        model, metadata = load_model()
    except (ValueError, RuntimeError) as error:
        raise HTTPException(status_code=422, detail=str(error)) from error

    image = torch.from_numpy(gaf_channels(closes)).unsqueeze(0)
    with torch.inference_mode():
        probabilities = torch.softmax(model(image), dim=1)[0].tolist()
    winning_class = int(torch.argmax(torch.tensor(probabilities)).item())
    return {
        "symbol": request.symbol.upper(),
        "window_end": request.candles[-1].timestamp,
        "horizon_minutes": metadata["horizon_minutes"],
        "direction": CLASS_NAMES[winning_class],
        "probabilities": dict(zip(CLASS_NAMES, probabilities)),
        "model_version": metadata["model_version"],
    }
