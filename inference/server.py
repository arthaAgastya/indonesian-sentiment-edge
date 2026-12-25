"""FastAPI inference server for Indonesian sentiment analysis (zero-CUDA)."""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any

from fastapi import FastAPI
from pydantic import BaseModel, Field

# Lazy imports inside functions to keep controller zero-CUDA
app = FastAPI(title="Indonesian Sentiment Edge", version="1.0.0")

SESSION = None
TOKENIZER = None


def _load_model():
    global SESSION, TOKENIZER
    if SESSION is not None:
        return
    import onnxruntime as ort
    from transformers import AutoTokenizer

    model_path = os.environ.get("MODEL_PATH", "models/edge/sentiment.onnx")
    SESSION = ort.InferenceSession(model_path)
    TOKENIZER = AutoTokenizer.from_pretrained(os.environ.get("TOKENIZER_PATH", "models/edge/tokenizer"))


class PredictRequest(BaseModel):
    text: str = Field(min_length=1, max_length=512)
    max_length: int = Field(default=128, ge=16, le=512)


class PredictResponse(BaseModel):
    label: str
    confidence: float
    latency_ms: float
    model_version: str = "1.0.0"


LABELS = ["negative", "neutral", "positive"]


@app.get("/health")
def health() -> dict[str, Any]:
    return {"status": "ok", "model_loaded": SESSION is not None, "version": "1.0.0"}


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest) -> PredictResponse:
    _load_model()
    start = time.time()
    import numpy as np

    inputs = TOKENIZER(
        req.text,
        return_tensors="np",
        padding=True,
        truncation=True,
        max_length=req.max_length,
    )
    ort_inputs = {k: v for k, v in inputs.items()}
    outputs = SESSION.run(None, ort_inputs)
    logits = outputs[0][0]
    probs = _softmax(logits)
    idx = int(probs.argmax())
    latency_ms = (time.time() - start) * 1000.0
    return PredictResponse(
        label=LABELS[idx],
        confidence=float(probs[idx]),
        latency_ms=round(latency_ms, 2),
    )


def _softmax(x):
    import numpy as np

    e = np.exp(x - np.max(x))
    return e / e.sum()


def main() -> None:
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", "8001")))


if __name__ == "__main__":
    main()
