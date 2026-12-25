"""Python client SDK for Indonesian sentiment analysis (zero-CUDA)."""

from __future__ import annotations

import os
import time
from typing import Any

import numpy as np


class SentimentClient:
    """Client for ONNX-based Indonesian sentiment analysis."""

    def __init__(
        self,
        model_path: str = "models/edge/sentiment.onnx",
        tokenizer_path: str = "models/edge/tokenizer",
    ):
        self._model_path = model_path
        self._tokenizer_path = tokenizer_path
        self._session = None
        self._tokenizer = None
        self._labels = ["negative", "neutral", "positive"]

    def _ensure_loaded(self):
        if self._session is not None:
            return
        import onnxruntime as ort
        from transformers import AutoTokenizer

        self._session = ort.InferenceSession(self._model_path)
        self._tokenizer = AutoTokenizer.from_pretrained(self._tokenizer_path)

    def predict(self, text: str, max_length: int = 128) -> dict[str, Any]:
        """Predict sentiment for a single text."""
        self._ensure_loaded()
        start = time.time()
        inputs = self._tokenizer(
            text,
            return_tensors="np",
            padding=True,
            truncation=True,
            max_length=max_length,
        )
        outputs = self._session.run(None, {k: v for k, v in inputs.items()})
        probs = self._softmax(outputs[0][0])
        idx = int(probs.argmax())
        latency_ms = (time.time() - start) * 1000.0
        return {
            "label": self._labels[idx],
            "confidence": float(probs[idx]),
            "latency_ms": round(latency_ms, 2),
        }

    def predict_batch(self, texts: list[str], max_length: int = 128) -> list[dict[str, Any]]:
        """Predict sentiment for a batch of texts."""
        return [self.predict(t, max_length) for t in texts]

    @staticmethod
    def _softmax(x):
        e = np.exp(x - np.max(x))
        return e / e.sum()

    def __repr__(self) -> str:
        return f"SentimentClient(model={self._model_path})"
