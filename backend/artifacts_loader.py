"""Loads verified offline evaluation artifacts, dataset metadata, and held-out LSTM/GNN/RL reports for FastAPI."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT_DIR / "results"
DATA_DIR = ROOT_DIR / "data"


def _read_json(path: Path, default: Any = None) -> Any:
    if not path.exists():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return default


def _count_csv_rows(path: Path) -> int:
    if not path.exists():
        return 0
    try:
        with path.open("r", encoding="utf-8") as f:
            return max(0, sum(1 for _ in f) - 1)
    except Exception:
        return 0


def _sample_csv_rows(path: Path, limit: int = 3) -> tuple[List[str], List[Dict[str, Any]]]:
    if not path.exists():
        return [], []
    try:
        with path.open("r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            cols = list(reader.fieldnames or [])
            rows: List[Dict[str, Any]] = []
            for idx, row in enumerate(reader):
                if idx >= limit:
                    break
                rows.append(dict(row))
            return cols, rows
    except Exception:
        return [], []


def load_lstm_status(lstm_service: Any, live_rows: List[Dict[str, float]]) -> Dict[str, Any]:
    val_rep = _read_json(RESULTS_DIR / "sumo_lstm_validation.json", {}) or {}
    lh = val_rep.get("loss_history", {})
    tr_loss = lh.get("train_mse", [])
    va_loss = lh.get("val_mse", [])
    loss_history = [
        {"epoch": i + 1, "trainLoss": float(tr_loss[i]), "valLoss": float(va_loss[i])}
        for i in range(min(len(tr_loss), len(va_loss)))
    ]

    test_overall = val_rep.get("test_overall", {})
    lstm_m = test_overall.get("lstm", {})
    baseline_comparison = []
    for key, label in [
        ("persistence", "Persistence Baseline"),
        ("ma6", "Moving Average (MA-6)"),
        ("linear_ar", "Linear AR Baseline"),
        ("lstm", "PyTorch SUMO LSTM"),
    ]:
        row = test_overall.get(key)
        if row:
            baseline_comparison.append(
                {
                    "model": label,
                    "mae": float(row.get("mae", 0.0)),
                    "rmse": float(row.get("rmse", 0.0)),
                    "mape": float(row.get("mape", 0.0)),
                    "r2": float(row.get("r2", 0.0)),
                }
            )

    horizon_metrics = []
    for hm in val_rep.get("per_horizon_test_metrics", []):
        l_row = hm.get("lstm", {})
        p_row = hm.get("persistence", {})
        l_mae = float(l_row.get("mae", 0.0))
        p_mae = float(p_row.get("mae", 0.0))
        horizon_metrics.append(
            {
                "horizonMin": round(float(hm.get("horizon_sec", 5)) / 60.0, 2),
                "mae": l_mae,
                "rmse": float(l_row.get("rmse", 0.0)),
                "mape": float(l_row.get("mape", 0.0)),
                "r2": float(l_row.get("r2", 0.0)),
                "persistenceMae": p_mae,
                "persistenceRmse": float(p_row.get("rmse", 0.0)),
                "winner": "LSTM" if l_mae < p_mae else "Persistence" if p_mae < l_mae else "Tie",
            }
        )

    actual_vs_predicted: List[Dict[str, Any]] = []
    npz_path = DATA_DIR / "processed" / "sumo_lstm_windows.npz"
    if npz_path.exists() and getattr(lstm_service, "model", None) is not None and lstm_service.meta.get("trained"):
        try:
            z = np.load(npz_path)
            X_test = z["X_test"]
            y_test_raw = z["y_test_raw"]
            x_mean = z["x_mean"]
            y_mean = z["y_mean"]
            y_std = z["y_std"]
            import torch

            with torch.no_grad():
                pred_norm = lstm_service.model(torch.tensor(X_test, dtype=torch.float32)).numpy()
            pred_raw = np.clip(pred_norm * y_std + y_mean, 0.0, None)
            # Invert X last-step total_vehicles approx = ns_count + ew_count (cols 0+1 before normalization? X_test is normalized!)
            x_std = z["x_std"]
            X_raw = X_test * x_std + x_mean
            persist_tot = X_raw[:, -1, 0] + X_raw[:, -1, 1]
            for idx in range(len(X_test)):
                actual_vs_predicted.append(
                    {
                        "step": idx + 1,
                        "actual": round(float(y_test_raw[idx, 0, 0]), 2),
                        "predicted": round(float(pred_raw[idx, 0, 0]), 2),
                        "baselinePersistence": round(float(persist_tot[idx]), 2),
                    }
                )
        except Exception:
            pass

    return {
        "trained": bool(val_rep.get("trained", getattr(lstm_service, "meta", {}).get("trained", False))),
        "datasetSource": "SUMO TraCI Trajectory Dataset (data/processed/sumo_lstm_windows.npz)",
        "trainSamples": int(val_rep.get("train_samples", 0)),
        "valSamples": int(val_rep.get("val_samples", 0)),
        "testSamples": int(val_rep.get("test_samples", 0)),
        "epochsCompleted": len(loss_history),
        "finalTrainLoss": float(tr_loss[-1]) if tr_loss else None,
        "finalValLoss": float(va_loss[-1]) if va_loss else None,
        "lossHistory": loss_history,
        "metrics": {
            "mae": lstm_m.get("mae"),
            "rmse": lstm_m.get("rmse"),
            "mape": lstm_m.get("mape"),
            "r2": lstm_m.get("r2"),
        },
        "baselineComparison": baseline_comparison,
        "horizonMetrics": horizon_metrics,
        "actualVsPredicted": actual_vs_predicted,
        "liveForecasts": live_rows,
    }


def load_gnn_training_status() -> Dict[str, Any]:
    gnn_rep = _read_json(RESULTS_DIR / "sumo_gnn_validation.json", {}) or {}
    lh = gnn_rep.get("loss_history", {}).get("gnn", {})
    tr_rmse = lh.get("train_rmse", [])
    va_rmse = lh.get("val_rmse", [])
    loss_history = [
        {"epoch": i + 1, "trainMse": round(float(tr_rmse[i]) ** 2, 6), "valMse": round(float(va_rmse[i]) ** 2, 6)}
        for i in range(min(len(tr_rmse), len(va_rmse)))
    ]
    return {
        "trained": bool(gnn_rep.get("trained", False)),
        "epochsCompleted": len(loss_history),
        "samplesUsed": int(gnn_rep.get("samples", 0)),
        "initialValRmse": gnn_rep.get("untrained_val_rmse"),
        "finalValRmse": gnn_rep.get("trained_val_rmse"),
        "lossHistory": loss_history,
    }


def load_rl_training_status(last_inference_ms: float) -> Dict[str, Any]:
    dqn_hist = _read_json(RESULTS_DIR / "sumo_dqn_training_history.json", []) or []
    ppo_hist = _read_json(RESULTS_DIR / "sumo_ppo_training_history.json", []) or []
    full_hist = _read_json(RESULTS_DIR / "sumo_full_ppo_training_history.json", []) or []

    reward_history = []
    for row in full_hist[-40:]:
        reward_history.append(
            {
                "episode": int(row.get("episode", 0)),
                "controller": "gnn_ppo",
                "totalReward": float(row.get("total_reward", 0.0)),
                "avgWaitSec": float(row.get("avg_wait_sec", 0.0)),
                "avgQueue": float(row.get("avg_queue", 0.0)),
                "throughput": int(row.get("throughput", 0)),
                "co2Kg": 0.0,
            }
        )
    return {
        "dqnEpisodes": len(dqn_hist),
        "ppoEpisodes": len(ppo_hist),
        "gnnPpoEpisodes": len(full_hist),
        "activeAgentTrained": len(full_hist) > 0,
        "rewardHistory": reward_history,
        "lastInferenceMs": round(float(last_inference_ms), 3),
    }


def load_datasets_info() -> List[Dict[str, Any]]:
    pems_aligned = DATA_DIR / "metadata" / "pems_bay_sensors_aligned.csv"
    sumo_tel = DATA_DIR / "processed" / "sumo_intersection_telemetry.csv"
    weather_merged = DATA_DIR / "processed" / "microscopic_weather_merged.csv"

    p_cols, p_sample = _sample_csv_rows(pems_aligned, 2)
    s_cols, s_sample = _sample_csv_rows(sumo_tel, 2)
    w_cols, w_sample = _sample_csv_rows(weather_merged, 2)

    return [
        {
            "id": "dataset_a",
            "name": "Dataset A: PEMS-BAY Highway Sensors (5–60 min Forecast)",
            "purpose": "California PeMS Bay Area 325-sensor highway forecasting & 16-sensor spatial GNN validation (strictly decoupled from intersection RL).",
            "source": "data/processed/pems_bay_lstm_windows.npz & data/metadata/pems_bay_sensors_aligned.csv",
            "status": "active_generated",
            "filePath": "data/metadata/pems_bay_sensors_aligned.csv",
            "rowCount": _count_csv_rows(pems_aligned),
            "columns": p_cols,
            "sampleRows": p_sample,
        },
        {
            "id": "dataset_b",
            "name": "Dataset B: Native SUMO Intersection Telemetry",
            "purpose": "Short-horizon (5s/15s/30s) loop-detector queue, speed & phase forecasting for intersection J0.",
            "source": "Eclipse SUMO 1.27.1 + TraCI closed-loop simulation",
            "status": "download_ready",
            "filePath": "data/processed/sumo_intersection_telemetry.csv",
            "rowCount": _count_csv_rows(sumo_tel),
            "columns": s_cols,
            "sampleRows": s_sample,
        },
        {
            "id": "dataset_c",
            "name": "Dataset C: Microscopic Weather-Aligned Traffic Telemetry",
            "purpose": "Empirical speed/headway/weather alignment calibrating clear/rain/fog car-following & emissions.",
            "source": "data/processed/microscopic_weather_merged.csv",
            "status": "download_ready",
            "filePath": "data/processed/microscopic_weather_merged.csv",
            "rowCount": _count_csv_rows(weather_merged),
            "columns": w_cols,
            "sampleRows": w_sample,
        },
    ]


def load_scenarios_meta() -> List[Dict[str, Any]]:
    return [
        {"id": "normal", "label": "1. Normal Traffic", "demandMultiplier": 1.0, "nsEwRatio": 0.54, "weather": "clear", "emergencyAtSec": None, "pedestrianDemand": "low"},
        {"id": "peak", "label": "2. Peak Traffic", "demandMultiplier": 1.5, "nsEwRatio": 0.58, "weather": "clear", "emergencyAtSec": None, "pedestrianDemand": "medium"},
        {"id": "low", "label": "3. Low Traffic", "demandMultiplier": 0.65, "nsEwRatio": 0.5, "weather": "clear", "emergencyAtSec": None, "pedestrianDemand": "low"},
        {"id": "rain", "label": "4. Heavy Rain", "demandMultiplier": 1.15, "nsEwRatio": 0.54, "weather": "rain", "emergencyAtSec": None, "pedestrianDemand": "low"},
        {"id": "fog", "label": "5. Dense Fog", "demandMultiplier": 1.0, "nsEwRatio": 0.54, "weather": "fog", "emergencyAtSec": None, "pedestrianDemand": "low"},
        {"id": "emergency", "label": "6. Emergency Vehicle", "demandMultiplier": 1.1, "nsEwRatio": 0.55, "weather": "clear", "emergencyAtSec": 30, "pedestrianDemand": "low"},
        {"id": "peak_rain", "label": "7. Peak + Rain", "demandMultiplier": 1.5, "nsEwRatio": 0.58, "weather": "rain", "emergencyAtSec": None, "pedestrianDemand": "medium"},
        {"id": "peak_emergency", "label": "8. Peak + Emergency", "demandMultiplier": 1.5, "nsEwRatio": 0.6, "weather": "clear", "emergencyAtSec": 35, "pedestrianDemand": "medium"},
        {"id": "rain_emergency", "label": "9. Rain + Emergency", "demandMultiplier": 1.2, "nsEwRatio": 0.55, "weather": "rain", "emergencyAtSec": 35, "pedestrianDemand": "medium"},
    ]


def load_evaluation_artifacts() -> Dict[str, Any]:
    native_bench = _read_json(RESULTS_DIR / "native_sumo_benchmark.json", {}) or {}
    seeds = list(native_bench.get("seeds", []))
    bench_rows = []
    for item in native_bench.get("summary", []):
        bench_rows.append(
            {
                "controller": item.get("strategy", ""),
                "label": item.get("label", item.get("strategy", "")),
                "seeds": seeds,
                "waitingTimeMean": round(float(item.get("waiting_time_sec", {}).get("mean", 0.0)), 3),
                "waitingTimeStd": round(float(item.get("waiting_time_sec", {}).get("std", 0.0)), 3),
                "queueMean": round(float(item.get("queue_length", {}).get("mean", 0.0)), 3),
                "queueStd": round(float(item.get("queue_length", {}).get("std", 0.0)), 3),
                "throughputMean": round(float(item.get("throughput_veh", {}).get("mean", 0.0)), 1),
                "throughputStd": round(float(item.get("throughput_veh", {}).get("std", 0.0)), 1),
                "avgSpeedMean": round(float(item.get("avg_speed_kmh", {}).get("mean", 0.0)), 2),
                "avgSpeedStd": round(float(item.get("avg_speed_kmh", {}).get("std", 0.0)), 2),
                "travelTimeMean": round(float(item.get("travel_time_sec", {}).get("mean", 0.0)), 2),
                "co2KgMean": round(float(item.get("co2_kg", {}).get("mean", 0.0)), 3),
                "co2KgStd": round(float(item.get("co2_kg", {}).get("std", 0.0)), 3),
                "fuelLMean": round(float(item.get("fuel_l", {}).get("mean", 0.0)), 3),
                "emergencyDelayMean": round(float(item.get("ev_delay_sec", {}).get("mean", 0.0)), 2),
                "inferenceMsMean": round(float(item.get("inference_ms", {}).get("mean", 0.0)), 3),
            }
        )

    latest_ablation = _read_json(RESULTS_DIR / "latest_ablation.json", {}) or {}
    nine_matrix = _read_json(RESULTS_DIR / "all_9_scenarios_matrix.json", []) or []
    pems_report = _read_json(RESULTS_DIR / "pems_bay_horizon_report.json", {}) or {}
    phase2_lstm = _read_json(RESULTS_DIR / "phase2_lstm_evaluation.json", {}) or {}
    phase3_gnn = _read_json(RESULTS_DIR / "phase3_gnn_evaluation.json", {}) or {}
    phase9_rep = _read_json(RESULTS_DIR / "phase9_weather_emergency_results.json", {}) or {}
    sumo_lstm_val = _read_json(RESULTS_DIR / "sumo_lstm_validation.json", {}) or {}
    phase4_rl = _read_json(RESULTS_DIR / "phase4_rl_results.json", {}) or {}
    phase5_ablation = _read_json(RESULTS_DIR / "phase5_integrated_rl_results.json", {}) or {}
    phase6_scenarios = _read_json(RESULTS_DIR / "phase6_scenario_results.json", {}) or {}

    return {
        "benchmark": {
            "source": "results/native_sumo_benchmark.json (Eclipse SUMO TraCI, 5 seeds x 180s)",
            "rows": bench_rows,
            "stats": [],
        },
        "ablation": {
            "source": "results/latest_ablation.json",
            "rows": latest_ablation.get("rows", []),
        },
        "allNineScenarios": nine_matrix,
        "pemsBayHorizonReport": pems_report,
        "phase2LstmReport": phase2_lstm,
        "phase3GnnReport": phase3_gnn,
        "phase4RlReport": phase4_rl,
        "phase5AblationReport": phase5_ablation,
        "phase6ScenarioReport": phase6_scenarios,
        "weatherEmergencyReport": phase9_rep,
        "sumoLstmValidation": sumo_lstm_val,
    }
