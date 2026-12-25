"""Tests for Indonesian sentiment edge (zero-CUDA)."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import pytest


def test_health_endpoint():
    from fastapi.testclient import TestClient
    from inference.server import app

    client = TestClient(app)
    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert data["version"] == "1.0.0"


def test_predict_request_validation():
    from fastapi.testclient import TestClient
    from inference.server import app

    client = TestClient(app)
    # Empty text should fail validation
    resp = client.post("/predict", json={"text": ""})
    assert resp.status_code == 422

    # Text too long should fail
    resp = client.post("/predict", json={"text": "a" * 513})
    assert resp.status_code == 422
