"""Phase 2 Verification Suite: PEMS-BAY (70/10/20) Multi-Horizon LSTM Prediction."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.main import app, service
from models.lstm_predictor import (
    HighwayPhase2LSTMInferenceService,
    TrafficSpeedLSTM,
    compute_forecast_metrics,
)


def test_phase2_configurable_lstm_architecture() -> None:
    for seq_len, n_sensors, n_layers, n_horizons in [(12, 16, 2, 4), (6, 8, 3, 2)]:
        model = TrafficSpeedLSTM(
            num_sensors=n_sensors,
            hidden_dim=32,
            num_layers=n_layers,
            num_horizons=n_horizons,
            dropout=0.15,
        )
        x = torch.randn(4, seq_len, n_sensors)
        out = model(x)
        assert out.shape == (4, n_sensors, n_horizons)


def test_phase2_zero_safe_mape_metrics() -> None:
    y_true = np.array([0.0, 0.2, 60.0, 70.0], dtype=np.float32)
    y_pred = np.array([0.5, 0.4, 58.0, 68.0], dtype=np.float32)
    m = compute_forecast_metrics(y_true, y_pred)
    assert np.isfinite(m["mae"]) and np.isfinite(m["rmse"]) and np.isfinite(m["mape"])
    assert m["near_zero_count"] == 2
    assert m["exact_zero_count"] == 1
    assert m["mape_nonzero"] is not None and m["mape_nonzero"] > 0.0


def test_phase2_artifacts_checkpoints_and_evaluation_metrics() -> None:
    ckpt_path = ROOT / "models" / "checkpoints" / "pems_bay_phase2_lstm.pt"
    cfg_path = ROOT / "data" / "metadata" / "pems_bay_phase2_lstm_config.json"
    scaler_path = ROOT / "data" / "metadata" / "pems_bay_phase2_lstm_scaler.json"
    hist_path = ROOT / "results" / "phase2_lstm_training_history.json"
    eval_path = ROOT / "results" / "phase2_lstm_evaluation.json"

    for p in (ckpt_path, cfg_path, scaler_path, hist_path, eval_path):
        assert p.is_file(), f"Missing Phase 2 artifact: {p}"

    for plot_stem in (
        "phase2_lstm_loss_curves",
        "phase2_lstm_actual_vs_predicted",
        "phase2_lstm_error_distribution",
    ):
        assert (ROOT / "plots" / f"{plot_stem}.png").is_file()
        assert (ROOT / "plots" / f"{plot_stem}.svg").is_file()

    ev = json.loads(eval_path.read_text(encoding="utf-8"))
    assert ev["split_info"]["raw_row_counts"] == {"train": 36481, "val": 5212, "test": 10423}
    assert ev["split_info"]["window_counts"] == {"train": 36458, "val": 5189, "test": 10400}
    assert [r["horizon_min"] for r in ev["test_metrics_mph"]] == [5, 15, 30, 60]
    assert [r["horizon_min"] for r in ev["validation_metrics_mph"]] == [5, 15, 30, 60]
    assert ev["validation_metrics_mph"] != ev["test_metrics_mph"]

    for row in ev["test_metrics_mph"]:
        for model_key in ("persistence", "historical_average", "lstm"):
            assert {"mae", "rmse", "mape", "r2"}.issubset(row[model_key].keys())
            assert row[model_key]["mae"] > 0.0


def test_phase2_inference_service_and_fastapi_endpoints() -> None:
    svc = HighwayPhase2LSTMInferenceService()
    sample = np.full((12, 16), 64.0, dtype=np.float32)
    out = svc.predict_from_history(sample)
    assert out["model"] == "Phase2_TrafficSpeedLSTM"
    assert out["horizonsMin"] == [5, 15, 30, 60]
    assert len(out["predictionsMph"]) == 16
    assert len(out["predictionsMph"][0]) == 4
    with pytest.raises(ValueError):
        svc.predict_from_history(np.zeros((8, 16), dtype=np.float32))

    try:
        with TestClient(app) as client:
            service._highway_lstm = None
            r = client.post("/api/forecast/highway", json={"history": [[63.5] * 16] * 12})
            assert r.status_code == 200
            body = r.json()
            assert body["model"] == "Phase2_TrafficSpeedLSTM"
            assert body["horizonsMin"] == [5, 15, 30, 60]

            r_ev = client.get("/api/forecast/highway/evaluation")
            assert r_ev.status_code == 200
            ev_body = r_ev.json()
            assert len(ev_body["evaluation"]["test_metrics_mph"]) == 4
    finally:
        service.controller.stop()
