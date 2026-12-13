"""Stage 3b / Phase 5 — SUMO Intersection Trajectory Collector & LSTM Forecaster Trainer.

Trains and tunes SUMOIntersectionLSTMForecaster strictly on chronological SUMO TraCI
intersection telemetry (never mixing PEMS-BAY highway features) with:
  - Chronological 70 / 15 / 15 splits across contiguous regimes
  - Scalers fit strictly on the training split (zero future leakage)
  - Baselines: Persistence, Moving Average (MA-6), and Ridge Linear AR-6
  - Early stopping with patience, hyperparameter comparison on validation MSE
  - Per-horizon (+5s, +15s, +30s) & per-target metrics + near-zero MAPE diagnostics
  - Saved checkpoint + scalers + JSON configuration + loss history
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.linear_model import Ridge

from backend.sumo_controller import SUMOTraCIController
from models.lstm_predictor import SUMOIntersectionLSTMForecaster, compute_forecast_metrics

HORIZON_STEPS = [1, 3, 6]  # +5s, +15s, +30s at 5s sampling interval
HORIZON_SECONDS = [5, 15, 30]
FEAT_COLS = ["ns_count", "ew_count", "ns_queue", "ew_queue", "avg_speed_mps", "phase_ns", "weather_code"]
TGT_COLS = ["total_vehicles", "ns_queue", "ew_queue", "avg_speed_kmh"]


def extract_lstm_feature_row(frame: Dict) -> List[float]:
    app = frame["approaches"]
    ns_cnt = float(app["N"]["count"] + app["S"]["count"])
    ew_cnt = float(app["E"]["count"] + app["W"]["count"])
    ns_q = float(app["N"]["queue"] + app["S"]["queue"])
    ew_q = float(app["E"]["queue"] + app["W"]["queue"])
    avg_spd_mps = float(np.mean([app[a]["avg_speed"] for a in ("N", "S", "E", "W")]))
    phase_ns = 1.0 if frame["signal"]["nsColor"] == "green" else 0.0
    w_code = float(frame["weatherCode"])
    return [ns_cnt, ew_cnt, ns_q, ew_q, avg_spd_mps, phase_ns, w_code]


def extract_lstm_target_row(frame: Dict) -> List[float]:
    app = frame["approaches"]
    tot_veh = float(sum(app[a]["count"] for a in ("N", "S", "E", "W")))
    ns_q = float(app["N"]["queue"] + app["S"]["queue"])
    ew_q = float(app["E"]["queue"] + app["W"]["queue"])
    avg_spd_kmh = float(frame["summary"]["avgSpeedKmh"])
    return [tot_veh, ns_q, ew_q, avg_spd_kmh]


def collect_sumo_trajectories(
    duration_per_regime_sec: int = 360,
    sample_interval_sec: float = 5.0,
    seed: int = 42,
) -> pd.DataFrame:
    """Runs real SUMO + TraCI across multiple weather & demand regimes to gather trajectories."""
    regimes = [
        ("clear", 1.00),
        ("rain", 1.25),
        ("fog", 0.90),
        ("clear", 1.45),
        ("rain", 0.75),
        ("clear", 1.15),
    ]
    rows: List[Dict[str, float]] = []
    steps_per_regime = int(duration_per_regime_sec * 10)
    sample_every = max(10, int(sample_interval_sec * 10))

    for r_idx, (weather, scale) in enumerate(regimes):
        ctrl = SUMOTraCIController(
            seed=seed + r_idx * 31,
            demand_scale=scale,
            require_trained_gnn=False,
        )
        ctrl.start()
        ctrl.apply_weather(weather)
        for s in range(steps_per_regime):
            frame = ctrl.step()
            if s > 0 and s % sample_every == 0:
                app = frame["approaches"]
                ns_q = app["N"]["queue"] + app["S"]["queue"]
                ew_q = app["E"]["queue"] + app["W"]["queue"]
                cur_q = ns_q if frame["signal"]["nsColor"] == "green" else ew_q
                opp_q = ew_q if frame["signal"]["nsColor"] == "green" else ns_q
                if ctrl.can_switch_phase() and (opp_q > cur_q + 1 or (cur_q == 0 and opp_q > 0)):
                    ctrl.request_phase_switch()

                feat = extract_lstm_feature_row(frame)
                tgt = extract_lstm_target_row(frame)
                rows.append(
                    {
                        "regime_idx": float(r_idx),
                        "sim_time": float(frame["simTime"]),
                        "ns_count": feat[0],
                        "ew_count": feat[1],
                        "ns_queue": feat[2],
                        "ew_queue": feat[3],
                        "avg_speed_mps": feat[4],
                        "phase_ns": feat[5],
                        "weather_code": feat[6],
                        "total_vehicles": tgt[0],
                        "avg_speed_kmh": tgt[3],
                    }
                )
        ctrl.close()

    df = pd.DataFrame(rows)
    os.makedirs("data", exist_ok=True)
    df.to_csv("data/sumo_lstm_trajectories.csv", index=False)
    return df


def train_sumo_lstm(
    epochs: int = 120,
    seq_len: int = 6,
    duration_per_regime_sec: int = 360,
    seed: int = 42,
    csv_path: Optional[str] = "data/sumo_lstm_trajectories.csv",
    force_collect: bool = False,
    patience: int = 15,
) -> Dict[str, Any]:
    torch.manual_seed(seed)
    np.random.seed(seed)

    if not force_collect and csv_path and os.path.exists(csv_path):
        df = pd.read_csv(csv_path)
    else:
        df = collect_sumo_trajectories(duration_per_regime_sec=duration_per_regime_sec, seed=seed)

    # Chronological sliding windows within each regime, split 70/15/15 chronologically
    raw_windows_x: List[np.ndarray] = []
    raw_windows_y: List[np.ndarray] = []
    max_h = max(HORIZON_STEPS)

    for _, grp in df.groupby("regime_idx", sort=False):
        X_raw = grp[FEAT_COLS].values.astype(np.float32)
        Y_raw = grp[TGT_COLS].values.astype(np.float32)
        for t in range(seq_len, len(grp) - max_h):
            raw_windows_x.append(X_raw[t - seq_len : t])
            raw_windows_y.append(np.stack([Y_raw[t + h - 1] for h in HORIZON_STEPS], axis=0))

    X_all = np.array(raw_windows_x, dtype=np.float32)  # (N, 6, 7)
    Y_all = np.array(raw_windows_y, dtype=np.float32)  # (N, 3, 4)
    n = len(X_all)
    tr_end = int(n * 0.70)
    va_end = int(n * 0.85)

    # Fit normalization strictly on training split (zero future leakage)
    x_mean = X_all[:tr_end].mean(axis=(0, 1), keepdims=True)
    x_std = X_all[:tr_end].std(axis=(0, 1), keepdims=True) + 1e-6
    y_mean = Y_all[:tr_end].mean(axis=(0, 1), keepdims=True)
    y_std = Y_all[:tr_end].std(axis=(0, 1), keepdims=True) + 1e-6

    Xn = (X_all - x_mean) / x_std
    Yn = (Y_all - y_mean) / y_std

    X_tr, Y_tr = torch.tensor(Xn[:tr_end]), torch.tensor(Yn[:tr_end])
    X_va, Y_va = torch.tensor(Xn[tr_end:va_end]), torch.tensor(Yn[tr_end:va_end])
    X_te, Y_te_raw = torch.tensor(Xn[va_end:]), Y_all[va_end:]

    # Tuning grid evaluated strictly on validation MSE (normalized space)
    candidates = [
        {"hidden_dim": 48, "lr": 1e-3, "weight_decay": 1e-4},
        {"hidden_dim": 48, "lr": 3e-3, "weight_decay": 1e-4},
        {"hidden_dim": 64, "lr": 2e-3, "weight_decay": 2e-4},
    ]

    loss_fn = nn.MSELoss()
    tuning_trials: List[Dict[str, Any]] = []
    best_overall_val = float("inf")
    best_model: Optional[SUMOIntersectionLSTMForecaster] = None
    best_cfg: Dict[str, Any] = {}
    best_history: Dict[str, List[float]] = {"train_mse": [], "val_mse": []}

    for idx_c, cfg in enumerate(candidates):
        torch.manual_seed(seed + idx_c)
        cand_model = SUMOIntersectionLSTMForecaster(
            input_dim=len(FEAT_COLS),
            hidden_dim=cfg["hidden_dim"],
            num_layers=2,
            num_horizons=len(HORIZON_STEPS),
            target_dim=len(TGT_COLS),
        )
        opt = torch.optim.Adam(cand_model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=6)

        best_val = float("inf")
        best_ep = 0
        best_state = {k: v.clone() for k, v in cand_model.state_dict().items()}
        no_imp = 0
        tr_curve: List[float] = []
        va_curve: List[float] = []

        for ep in range(1, epochs + 1):
            cand_model.train()
            perm = torch.randperm(len(X_tr))
            ep_losses: List[float] = []
            for i in range(0, len(X_tr), 32):
                idx = perm[i : i + 32]
                opt.zero_grad()
                loss = loss_fn(cand_model(X_tr[idx]), Y_tr[idx])
                loss.backward()
                nn.utils.clip_grad_norm_(cand_model.parameters(), 1.0)
                opt.step()
                ep_losses.append(float(loss.item()))

            cand_model.eval()
            with torch.no_grad():
                val_loss = float(loss_fn(cand_model(X_va), Y_va).item())
            train_loss = float(np.mean(ep_losses))
            tr_curve.append(round(train_loss, 5))
            va_curve.append(round(val_loss, 5))
            sched.step(val_loss)

            if val_loss < best_val - 1e-4:
                best_val = val_loss
                best_ep = ep
                best_state = {k: v.clone() for k, v in cand_model.state_dict().items()}
                no_imp = 0
            else:
                no_imp += 1
            if no_imp >= patience:
                break

        cand_model.load_state_dict(best_state)
        tuning_trials.append(
            {
                **cfg,
                "best_epoch": best_ep,
                "epochs_ran": len(tr_curve),
                "best_val_mse_norm": round(best_val, 5),
            }
        )
        if best_val < best_overall_val:
            best_overall_val = best_val
            best_model = cand_model
            best_cfg = {**cfg, "best_epoch": best_ep, "epochs_ran": len(tr_curve), "patience": patience}
            best_history = {"train_mse": tr_curve, "val_mse": va_curve}

    assert best_model is not None
    best_model.eval()
    with torch.no_grad():
        pred_norm = best_model(X_te).numpy()
    pred_raw = np.clip(pred_norm * y_std + y_mean, 0.0, None)

    # Baselines on held-out test split
    x_te_raw = X_all[va_end:]
    last_tot = x_te_raw[:, -1, 0] + x_te_raw[:, -1, 1]
    last_nsq = x_te_raw[:, -1, 2]
    last_ewq = x_te_raw[:, -1, 3]
    last_spd = x_te_raw[:, -1, 4] * 3.6
    last_vec = np.stack([last_tot, last_nsq, last_ewq, last_spd], axis=-1)
    pers_pred = np.repeat(last_vec[:, None, :], len(HORIZON_STEPS), axis=1)

    ma_tot = (x_te_raw[:, :, 0] + x_te_raw[:, :, 1]).mean(axis=1)
    ma_nsq = x_te_raw[:, :, 2].mean(axis=1)
    ma_ewq = x_te_raw[:, :, 3].mean(axis=1)
    ma_spd = (x_te_raw[:, :, 4] * 3.6).mean(axis=1)
    ma_vec = np.stack([ma_tot, ma_nsq, ma_ewq, ma_spd], axis=-1)
    ma6_pred = np.repeat(ma_vec[:, None, :], len(HORIZON_STEPS), axis=1)

    # Linear AR-6 (Ridge fit strictly on X_tr -> Y_tr)
    ridge = Ridge(alpha=5.0, random_state=seed)
    ridge.fit(Xn[:tr_end].reshape(tr_end, -1), Yn[:tr_end].reshape(tr_end, -1))
    ridge_norm = ridge.predict(Xn[va_end:].reshape(len(X_te), -1)).reshape(len(X_te), len(HORIZON_STEPS), len(TGT_COLS))
    ridge_pred = np.clip(ridge_norm * y_std + y_mean, 0.0, None)

    overall_lstm = compute_forecast_metrics(Y_te_raw, pred_raw)
    overall_pers = compute_forecast_metrics(Y_te_raw, pers_pred)
    overall_ma6 = compute_forecast_metrics(Y_te_raw, ma6_pred)
    overall_ridge = compute_forecast_metrics(Y_te_raw, ridge_pred)

    per_horizon = []
    for h_idx, h_sec in enumerate(HORIZON_SECONDS):
        per_horizon.append(
            {
                "horizon_sec": h_sec,
                "lstm": compute_forecast_metrics(Y_te_raw[:, h_idx, :], pred_raw[:, h_idx, :]),
                "persistence": compute_forecast_metrics(Y_te_raw[:, h_idx, :], pers_pred[:, h_idx, :]),
                "ma6": compute_forecast_metrics(Y_te_raw[:, h_idx, :], ma6_pred[:, h_idx, :]),
                "linear_ar": compute_forecast_metrics(Y_te_raw[:, h_idx, :], ridge_pred[:, h_idx, :]),
            }
        )

    per_target = {}
    for t_idx, t_name in enumerate(TGT_COLS):
        per_target[t_name] = {
            "lstm": compute_forecast_metrics(Y_te_raw[:, :, t_idx], pred_raw[:, :, t_idx]),
            "persistence": compute_forecast_metrics(Y_te_raw[:, :, t_idx], pers_pred[:, :, t_idx]),
            "ma6": compute_forecast_metrics(Y_te_raw[:, :, t_idx], ma6_pred[:, :, t_idx]),
            "linear_ar": compute_forecast_metrics(Y_te_raw[:, :, t_idx], ridge_pred[:, :, t_idx]),
        }

    metadata: Dict[str, Any] = {
        "trained": True,
        "source": "native_sumo_traci",
        "feature_columns": FEAT_COLS,
        "target_columns": TGT_COLS,
        "samples_total": n,
        "train_samples": tr_end,
        "val_samples": va_end - tr_end,
        "test_samples": n - va_end,
        "seq_len": seq_len,
        "input_dim": len(FEAT_COLS),
        "hidden_dim": int(best_cfg["hidden_dim"]),
        "num_layers": 2,
        "num_horizons": len(HORIZON_STEPS),
        "target_dim": len(TGT_COLS),
        "horizons_sec": HORIZON_SECONDS,
        "seed": seed,
        "best_config": best_cfg,
        "tuning_trials": tuning_trials,
        "best_val_mse_norm": round(best_overall_val, 5),
        "loss_history": best_history,
        "test_overall": {
            "lstm": overall_lstm,
            "persistence": overall_pers,
            "ma6": overall_ma6,
            "linear_ar": overall_ridge,
        },
        "per_horizon_test_metrics": per_horizon,
        "per_target_test_metrics": per_target,
    }

    os.makedirs("models/checkpoints", exist_ok=True)
    os.makedirs("data/metadata", exist_ok=True)
    os.makedirs("results", exist_ok=True)
    torch.save(
        {
            "state_dict": best_model.state_dict(),
            "metadata": metadata,
            "x_mean": x_mean,
            "x_std": x_std,
            "y_mean": y_mean,
            "y_std": y_std,
        },
        "models/checkpoints/sumo_lstm_forecaster.pt",
    )
    with open("data/metadata/sumo_lstm_config.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "feature_columns": FEAT_COLS,
                "target_columns": TGT_COLS,
                "horizons_sec": HORIZON_SECONDS,
                "seq_len": seq_len,
                "seed": seed,
                "best_config": best_cfg,
                "tuning_trials": tuning_trials,
                "x_mean": np.round(x_mean.reshape(-1), 6).tolist(),
                "x_std": np.round(x_std.reshape(-1), 6).tolist(),
                "y_mean": np.round(y_mean.reshape(-1), 6).tolist(),
                "y_std": np.round(y_std.reshape(-1), 6).tolist(),
            },
            f,
            indent=2,
        )
    with open("results/sumo_lstm_validation.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print("=== SUMO Intersection LSTM Forecaster (Held-Out Test Split) ===", flush=True)
    print(f"  Samples (Train/Val/Test): {tr_end}/{va_end - tr_end}/{n - va_end} | Best: {best_cfg}", flush=True)
    print(f"  Overall Persistence : MAE={overall_pers['mae']:.4f} | RMSE={overall_pers['rmse']:.4f} | R2={overall_pers['r2']:.4f}", flush=True)
    print(f"  Overall MA-6        : MAE={overall_ma6['mae']:.4f} | RMSE={overall_ma6['rmse']:.4f} | R2={overall_ma6['r2']:.4f}", flush=True)
    print(f"  Overall Linear AR-6 : MAE={overall_ridge['mae']:.4f} | RMSE={overall_ridge['rmse']:.4f} | R2={overall_ridge['r2']:.4f}", flush=True)
    print(f"  Overall SUMO LSTM   : MAE={overall_lstm['mae']:.4f} | RMSE={overall_lstm['rmse']:.4f} | R2={overall_lstm['r2']:.4f}", flush=True)
    return {
        "metadata": metadata,
        "Y_te_raw": Y_te_raw,
        "pers_pred": pers_pred,
        "ma6_pred": ma6_pred,
        "ridge_pred": ridge_pred,
        "pred_raw": pred_raw,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--duration", type=int, default=360)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--csv", default="data/sumo_lstm_trajectories.csv")
    parser.add_argument("--collect", action="store_true")
    args = parser.parse_args()
    train_sumo_lstm(
        epochs=args.epochs,
        duration_per_regime_sec=args.duration,
        seed=args.seed,
        csv_path=args.csv,
        force_collect=args.collect,
    )
