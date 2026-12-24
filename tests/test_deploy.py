"""Unit tests for signbridge.deploy (ONNX export and FastAPI server)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient

from signbridge.common.landmarks import ROWS_PER_FRAME
from signbridge.deploy import server
from signbridge.deploy.export_onnx import export_model
from signbridge.models.baseline import SignConvGRU


@pytest.fixture()
def exported_model_and_labels(tmp_path: Path) -> tuple[Path, Path]:
    ckpt_path = tmp_path / "model.pt"
    onnx_path = tmp_path / "model.onnx"
    label_map_path = tmp_path / "labels.json"

    torch.manual_seed(0)
    model = SignConvGRU(in_features=570, hidden_dim=32, num_classes=10)
    torch.save(model.state_dict(), ckpt_path)

    export_model(
        ckpt_path=ckpt_path,
        out_path=onnx_path,
        in_features=570,
        hidden_dim=32,
        num_classes=10,
        max_len=16,
    )

    label_map = {f"sign_{i}": i for i in range(10)}
    label_map_path.write_text(json.dumps(label_map), encoding="utf-8")
    return onnx_path, label_map_path


def test_export_onnx_creates_valid_file(exported_model_and_labels: tuple[Path, Path]) -> None:
    onnx_path, _ = exported_model_and_labels
    assert onnx_path.exists()
    assert onnx_path.stat().st_size > 0


def test_health_and_predict_endpoints(
    exported_model_and_labels: tuple[Path, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    onnx_path, label_map_path = exported_model_and_labels
    monkeypatch.setattr(server, "MODEL_PATH", onnx_path)
    monkeypatch.setattr(server, "LABEL_MAP_PATH", label_map_path)
    monkeypatch.setattr(server, "MAX_LEN", 16)

    rng = np.random.default_rng(7)
    raw = rng.normal(0.5, 0.1, size=(12, ROWS_PER_FRAME, 3)).astype(float)
    raw[:3, :5, :] = np.nan
    payload = {
        "landmarks": np.where(np.isnan(raw), None, raw).tolist(),
        "top_k": 3,
    }

    with TestClient(server.app) as client:
        health_resp = client.get("/health")
        assert health_resp.status_code == 200
        body = health_resp.json()
        assert body["status"] == "ok"
        assert body["model_loaded"] is True

        pred_resp = client.post("/predict", json=payload)
        assert pred_resp.status_code == 200
        pred_body = pred_resp.json()
        assert len(pred_body["predictions"]) == 3
        assert pred_body["latency_ms"] >= 0.0
        probs = [p["probability"] for p in pred_body["predictions"]]
        assert all(0.0 <= p <= 1.0 for p in probs)
        assert probs == sorted(probs, reverse=True)

        bad_resp = client.post("/predict", json={"landmarks": [[[0.0, 0.0, 0.0]]], "top_k": 3})
        assert bad_resp.status_code == 422