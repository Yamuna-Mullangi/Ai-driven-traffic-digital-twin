"""Phase 5 verification suite for LSTM Traffic Forecasting (PEMS-BAY & SUMO)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient

from backend.main import app, service
from backend.rl_environment import SUMOLSTMInferenceService
from models.lstm_predictor import (
    HighwayLSTMInferenceService,
    ResidualTrafficLSTM,
    SUMOIntersectionLSTMForecaster,
    load_trained_sumo_lstm,
)


def test_lstm_input_output_dimensions_and_checkpoints() -> None:
    # PEMS-BAY model & pure state_dict + full bundle with scalers
    lstm = ResidualTrafficLSTM(num_sensors=16, hidden_dim=64, num_horizons=4)
    x_hw = torch.randn(4, 12, 16)
    out_hw = lstm(x_hw)
    assert out_hw.shape == (4, 16, 4)

    bundle = torch.load(
        ROOT / "models" / "checkpoints" / "pems_bay_lstm_bundle.pt",
        map_location="cpu",
        weights_only=False,
    )
    assert bundle["metadata"]["trained"] is True
    assert bundle["metadata"]["seed"] == 42
    assert bundle["train_mean"].shape == (1, 16)
    assert bundle["train_std"].shape == (1, 16)
    assert (ROOT / "data" / "metadata" / "pems_bay_lstm_config.json").is_file()

    # SUMO intersection LSTM model & checkpoint
    sumo_model, meta = load_trained_sumo_lstm(
        str(ROOT / "models" / "checkpoints" / "sumo_lstm_forecaster.pt"),
        require_trained=True,
    )
    assert sumo_model is not None and meta["trained"] is True
    assert int(meta["input_dim"]) == 7
    assert int(meta["num_horizons"]) == 3
    assert int(meta["target_dim"]) == 4
    assert (ROOT / "data" / "metadata" / "sumo_lstm_config.json").is_file()

    x_sumo = torch.randn(3, 6, 7)
    out_sumo = sumo_model(x_sumo)
    assert out_sumo.shape == (3, 3, 4)


def test_phase5_baselines_and_horizon_reports() -> None:
    pems_rep = json.loads((ROOT / "results" / "pems_bay_horizon_report.json").read_text(encoding="utf-8"))
    assert len(pems_rep["per_horizon_test_metrics_mph"]) == 4
    assert [r["horizon_min"] for r in pems_rep["per_horizon_test_metrics_mph"]] == [5, 15, 30, 60]
    for row in pems_rep["per_horizon_test_metrics_mph"]:
        for key in ("persistence", "ma6", "linear_ar", "residual_lstm", "gcn_lstm"):
            assert {"mae", "rmse", "mape", "r2"}.issubset(row[key].keys())

    sumo_rep = json.loads((ROOT / "results" / "sumo_lstm_validation.json").read_text(encoding="utf-8"))
    assert sumo_rep["trained"] is True
    assert sumo_rep["seed"] == 42
    assert len(sumo_rep["per_horizon_test_metrics"]) == 3
    assert [r["horizon_sec"] for r in sumo_rep["per_horizon_test_metrics"]] == [5, 15, 30]
    for key in ("persistence", "ma6", "linear_ar", "lstm"):
        assert {"mae", "rmse", "mape", "r2"}.issubset(sumo_rep["test_overall"][key].keys())
    assert set(sumo_rep["per_target_test_metrics"].keys()) == {
        "total_vehicles",
        "ns_queue",
        "ew_queue",
        "avg_speed_kmh",
    }

    exp_rep = json.loads((ROOT / "results" / "phase5_lstm_experiments.json").read_text(encoding="utf-8"))
    for fig_info in exp_rep["plot_files"].values():
        assert (ROOT / fig_info["png"]).is_file()
        assert (ROOT / fig_info["svg"]).is_file()


def test_standalone_highway_and_intersection_inference_services() -> None:
    hw = HighwayLSTMInferenceService()
    sample_hw = np.full((12, 16), 62.5, dtype=np.float32)
    res_hw = hw.predict_from_history(sample_hw)
    assert res_hw["dataset"] == "PEMS-BAY"
    assert res_hw["horizonsMin"] == [5, 15, 30, 60]
    assert len(res_hw["predictionsMph"]) == 16
    assert len(res_hw["predictionsMph"][0]) == 4
    with pytest.raises(ValueError):
        hw.predict_from_history(np.zeros((10, 16), dtype=np.float32))

    sumo_svc = SUMOLSTMInferenceService(require_trained=True)
    sample_sumo = np.array([[3.0, 2.0, 1.0, 0.0, 9.5, 1.0, 0.0]] * 6, dtype=np.float32)
    res_sumo = sumo_svc.predict_from_history(sample_sumo)
    assert res_sumo["source"] == "sumo_intersection_lstm"
    assert res_sumo["horizonsSec"] == [5, 15, 30]
    assert len(res_sumo["forecasts"]) == 3
    assert len(res_sumo["rlVector4d"]) == 4
    # Must reject PEMS-BAY or incompatible feature count
    with pytest.raises(ValueError):
        sumo_svc.predict_from_history(np.zeros((6, 16), dtype=np.float32))


def test_fastapi_forecast_endpoints() -> None:
    try:
        with TestClient(app) as client:
            r_int = client.post(
                "/api/forecast/intersection",
                json={"history": [[3.0, 2.0, 1.0, 0.0, 9.5, 1.0, 0.0]] * 6},
            )
            assert r_int.status_code == 200
            d_int = r_int.json()
            assert d_int["horizonsSec"] == [5, 15, 30]
            assert len(d_int["forecasts"]) == 3

            r_bad = client.post(
                "/api/forecast/intersection",
                json={"history": [[1.0] * 16] * 6},
            )
            assert r_bad.status_code == 422

            r_hw = client.post(
                "/api/forecast/highway",
                json={"history": [[63.0] * 16] * 12},
            )
            assert r_hw.status_code == 200
            d_hw = r_hw.json()
            assert d_hw["horizonsMin"] == [5, 15, 30, 60]
            assert len(d_hw["meanCorridorSpeedMph"]) == 4
    finally:
        service.controller.stop()
