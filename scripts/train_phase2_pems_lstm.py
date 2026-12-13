"""Phase 2: Reproducible Multi-Horizon LSTM Traffic Speed Prediction on PEMS-BAY (70/10/20).

Consumes the strictly leakage-free Phase 1 70/10/20 datasets:
  - data/processed/phase1_pems_bay_windows.npz
  - data/processed/phase1_pems_bay_splits.npz

Compares on identical validation and held-out test splits:
  1. Persistence baseline
  2. Historical Average (HA) baseline (train-only time-of-day 5-min slot average)
  3. Configurable 2-layer PyTorch LSTM + Dropout + FC head (Adam + MSELoss + ReduceLROnPlateau + Early Stopping)

Saves:
  - models/checkpoints/pems_bay_phase2_lstm.pt
  - data/metadata/pems_bay_phase2_lstm_config.json
  - data/metadata/pems_bay_phase2_lstm_scaler.json
  - results/phase2_lstm_training_history.json
  - results/phase2_lstm_evaluation.json
  - plots/phase2_lstm_loss_curves.{png,svg}
  - plots/phase2_lstm_actual_vs_predicted.{png,svg}
  - plots/phase2_lstm_error_distribution.{png,svg}
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from models.lstm_predictor import TrafficSpeedLSTM, compute_forecast_metrics

DATA_DIR = ROOT_DIR / "data"
PROCESSED_DIR = DATA_DIR / "processed"
METADATA_DIR = DATA_DIR / "metadata"
CKPT_DIR = ROOT_DIR / "models" / "checkpoints"
RESULTS_DIR = ROOT_DIR / "results"
PLOTS_DIR = ROOT_DIR / "plots"

HORIZON_STEPS = [1, 3, 6, 12]
HORIZON_MINUTES = [5, 15, 30, 60]


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _compute_train_historical_average(
    ts_train_str: np.ndarray,
    X_train_raw: np.ndarray,
    ts_eval_str: np.ndarray,
    seq_len: int,
    horizon_steps: List[int],
    num_sensors: int,
) -> np.ndarray:
    """Fits per-(day_of_week, 5min_slot) Historical Average strictly on 70% train slice."""
    ts_tr = pd.to_datetime(ts_train_str)
    slot_tr = ts_tr.dayofweek * 288 + (ts_tr.hour * 12 + ts_tr.minute // 5)
    vals_tr = X_train_raw[:, :num_sensors].astype(np.float64)

    df_tr = pd.DataFrame(vals_tr)
    df_tr["slot"] = slot_tr.to_numpy()
    slot_means = df_tr.groupby("slot").mean()
    global_tr_mean = vals_tr.mean(axis=0)

    # Map each evaluation timestamp to its target future horizon slot using train-only table
    ts_ev = pd.to_datetime(ts_eval_str)
    slot_ev = (ts_ev.dayofweek * 288 + (ts_ev.hour * 12 + ts_ev.minute // 5)).to_numpy()

    max_h = max(horizon_steps)
    n_win = len(ts_eval_str) - seq_len - max_h + 1
    out = np.zeros((n_win, num_sensors, len(horizon_steps)), dtype=np.float32)

    lookup = {int(k): row.to_numpy(dtype=np.float32) for k, row in slot_means.iterrows()}
    for i, t in enumerate(range(seq_len, len(ts_eval_str) - max_h + 1)):
        for h_idx, h in enumerate(horizon_steps):
            s = int(slot_ev[t + h - 1])
            out[i, :, h_idx] = lookup.get(s, global_tr_mean.astype(np.float32))
    return out


def _build_configurable_windows(
    splits_npz: Any,
    seq_len: int,
    horizon_steps: List[int],
    num_sensors: int,
) -> Dict[str, Any]:
    """Builds chronological intra-split windows if custom seq_len/horizons requested."""
    tr_n = splits_npz["X_train_norm"][:, :num_sensors].astype(np.float32)
    va_n = splits_npz["X_val_norm"][:, :num_sensors].astype(np.float32)
    te_n = splits_npz["X_test_norm"][:, :num_sensors].astype(np.float32)

    tr_r = splits_npz["X_train_raw"][:, :num_sensors].astype(np.float32)
    va_r = splits_npz["X_val_raw"][:, :num_sensors].astype(np.float32)
    te_r = splits_npz["X_test_raw"][:, :num_sensors].astype(np.float32)

    max_h = max(horizon_steps)

    def _win(n_arr: np.ndarray, r_arr: np.ndarray):
        xs, yn, yr = [], [], []
        for t in range(seq_len, len(n_arr) - max_h + 1):
            xs.append(n_arr[t - seq_len : t, :])
            yn.append(np.stack([n_arr[t + h - 1, :] for h in horizon_steps], axis=-1))
            yr.append(np.stack([r_arr[t + h - 1, :] for h in horizon_steps], axis=-1))
        return np.array(xs, dtype=np.float32), np.array(yn, dtype=np.float32), np.array(yr, dtype=np.float32)

    X_tr, y_tr, y_tr_raw = _win(tr_n, tr_r)
    X_va, y_va, y_va_raw = _win(va_n, va_r)
    X_te, y_te, y_te_raw = _win(te_n, te_r)
    return {
        "X_train": X_tr,
        "y_train": y_tr,
        "y_train_raw": y_tr_raw,
        "X_val": X_va,
        "y_val": y_va,
        "y_val_raw": y_va_raw,
        "X_test": X_te,
        "y_test": y_te,
        "y_test_raw": y_te_raw,
        "train_mean": splits_npz["train_mean"][:, :num_sensors].astype(np.float32),
        "train_std": splits_npz["train_std"][:, :num_sensors].astype(np.float32),
        "sensor_ids": [int(s) for s in splits_npz["sensor_ids"][:num_sensors]],
    }


def _evaluate_predictions(
    y_true_mph: np.ndarray,
    preds_dict: Dict[str, np.ndarray],
    horizons_min: List[int],
) -> List[Dict[str, Any]]:
    rows = []
    for h_idx, h_min in enumerate(horizons_min):
        yt = y_true_mph[:, :, h_idx]
        entry: Dict[str, Any] = {"horizon_min": int(h_min)}
        for name, pred in preds_dict.items():
            yp = pred[:, :, h_idx]
            m = compute_forecast_metrics(yt, yp)
            abs_err = np.abs(yt - yp).reshape(-1)
            entry[name] = {
                "mae": m["mae"],
                "rmse": m["rmse"],
                "mape": m["mape"],
                "mape_nonzero": m["mape_nonzero"],
                "near_zero_count": m["near_zero_count"],
                "r2": m["r2"],
                "p50_abs_err": round(float(np.percentile(abs_err, 50)), 4),
                "p95_abs_err": round(float(np.percentile(abs_err, 95)), 4),
            }
        entry["best_model_by_mae"] = min(preds_dict.keys(), key=lambda k: entry[k]["mae"])
        rows.append(entry)
    return rows


def train_phase2_pems_lstm(
    seq_len: int = 12,
    horizons_min: List[int] = HORIZON_MINUTES,
    num_sensors: int = 16,
    epochs: int = 35,
    batch_size: int = 128,
    patience: int = 7,
    seed: int = 42,
) -> Dict[str, Any]:
    _set_seed(seed)
    horizon_steps = [max(1, h // 5) for h in horizons_min]

    splits_npz = np.load(PROCESSED_DIR / "phase1_pems_bay_splits.npz")
    data = _build_configurable_windows(splits_npz, seq_len=seq_len, horizon_steps=horizon_steps, num_sensors=num_sensors)

    X_train_np, y_train_np = data["X_train"], data["y_train"]
    X_val_np, y_val_np, y_val_raw = data["X_val"], data["y_val"], data["y_val_raw"]
    X_test_np, y_test_raw = data["X_test"], data["y_test_raw"]
    train_mean, train_std = data["train_mean"], data["train_std"]
    sensor_ids = data["sensor_ids"]

    def denorm(arr_norm: np.ndarray) -> np.ndarray:
        return np.clip(arr_norm * train_std[:, :, None] + train_mean[:, :, None], 0.0, None)

    # Baselines (fit strictly on train split where applicable)
    x_val_raw = X_val_np * train_std[None, :, :] + train_mean[None, :, :]
    x_test_raw = X_test_np * train_std[None, :, :] + train_mean[None, :, :]

    pers_val = np.repeat(x_val_raw[:, -1:, :].transpose(0, 2, 1), len(horizon_steps), axis=-1)
    pers_test = np.repeat(x_test_raw[:, -1:, :].transpose(0, 2, 1), len(horizon_steps), axis=-1)

    ha_val = _compute_train_historical_average(
        splits_npz["ts_train"], splits_npz["X_train_raw"], splits_npz["ts_val"], seq_len, horizon_steps, num_sensors
    )
    ha_test = _compute_train_historical_average(
        splits_npz["ts_train"], splits_npz["X_train_raw"], splits_npz["ts_test"], seq_len, horizon_steps, num_sensors
    )

    # Candidate hyperparameter configurations starting with 2-layer LSTM (evaluated strictly on val MSE)
    candidates = [
        {"hidden_dim": 64, "num_layers": 2, "dropout": 0.15, "lr": 1e-3},
        {"hidden_dim": 96, "num_layers": 2, "dropout": 0.20, "lr": 1e-3},
        {"hidden_dim": 64, "num_layers": 3, "dropout": 0.20, "lr": 1e-3},
    ]

    X_train_t = torch.tensor(X_train_np, dtype=torch.float32)
    y_train_t = torch.tensor(y_train_np, dtype=torch.float32)
    X_val_t = torch.tensor(X_val_np, dtype=torch.float32)
    y_val_t = torch.tensor(y_val_np, dtype=torch.float32)
    X_test_t = torch.tensor(X_test_np, dtype=torch.float32)

    mse_loss = nn.MSELoss()
    tuning_logs: List[Dict[str, Any]] = []
    best_overall_val = float("inf")
    best_model: TrafficSpeedLSTM | None = None
    best_cfg: Dict[str, Any] = {}
    best_history: Dict[str, List[float]] = {}

    for idx, cfg in enumerate(candidates):
        _set_seed(seed + idx)
        model = TrafficSpeedLSTM(
            num_sensors=num_sensors,
            hidden_dim=cfg["hidden_dim"],
            num_layers=cfg["num_layers"],
            num_horizons=len(horizon_steps),
            dropout=cfg["dropout"],
        )
        optimizer = torch.optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=1e-5)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=3)

        best_val = float("inf")
        best_ep = 0
        best_state = {k: v.clone() for k, v in model.state_dict().items()}
        no_imp = 0
        tr_hist: List[float] = []
        va_hist: List[float] = []
        lr_hist: List[float] = []

        for ep in range(1, epochs + 1):
            model.train()
            perm = torch.randperm(len(X_train_t))
            ep_losses = []
            for start in range(0, len(X_train_t), batch_size):
                b_idx = perm[start : start + batch_size]
                optimizer.zero_grad()
                loss = mse_loss(model(X_train_t[b_idx]), y_train_t[b_idx])
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                ep_losses.append(float(loss.item()))

            model.eval()
            with torch.no_grad():
                val_mse = float(mse_loss(model(X_val_t), y_val_t).item())

            tr_mse = float(np.mean(ep_losses))
            tr_hist.append(round(tr_mse, 6))
            va_hist.append(round(val_mse, 6))
            lr_hist.append(float(optimizer.param_groups[0]["lr"]))
            scheduler.step(val_mse)

            if val_mse < best_val - 1e-5:
                best_val = val_mse
                best_ep = ep
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
                no_imp = 0
            else:
                no_imp += 1

            if ep % 5 == 0 or ep == epochs or no_imp >= patience:
                print(
                    f"[Phase2 LSTM h={cfg['hidden_dim']} L={cfg['num_layers']}] Ep {ep:02d}/{epochs} | "
                    f"train_mse={tr_mse:.5f} | val_mse={val_mse:.5f} | lr={lr_hist[-1]:.1e}",
                    flush=True,
                )
            if no_imp >= patience:
                print(f"  Early stopped at epoch {ep} (best_epoch={best_ep}, best_val_mse={best_val:.5f})", flush=True)
                break

        model.load_state_dict(best_state)
        trial_rec = {
            **cfg,
            "best_epoch": best_ep,
            "epochs_ran": len(tr_hist),
            "best_val_mse_norm": round(best_val, 6),
        }
        tuning_logs.append(trial_rec)

        if best_val < best_overall_val:
            best_overall_val = best_val
            best_model = model
            best_cfg = {**trial_rec, "seq_len": seq_len, "horizons_min": horizons_min, "num_sensors": num_sensors, "seed": seed, "optimizer": "Adam", "loss_fn": "MSELoss", "batch_size": batch_size, "patience": patience}
            best_history = {"train_mse_norm": tr_hist, "val_mse_norm": va_hist, "learning_rate": lr_hist}

    assert best_model is not None
    best_model.eval()
    with torch.no_grad():
        lstm_val = denorm(best_model(X_val_t).numpy())
        lstm_test = denorm(best_model(X_test_t).numpy())

    val_metrics = _evaluate_predictions(
        y_val_raw,
        {"persistence": pers_val, "historical_average": ha_val, "lstm": lstm_val},
        horizons_min,
    )
    test_metrics = _evaluate_predictions(
        y_test_raw,
        {"persistence": pers_test, "historical_average": ha_test, "lstm": lstm_test},
        horizons_min,
    )

    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    METADATA_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    split_info = {
        "policy": "70/10/20 strict chronological",
        "window_counts": {
            "train": int(len(X_train_np)),
            "val": int(len(X_val_np)),
            "test": int(len(X_test_np)),
        },
        "raw_row_counts": {
            "train": int(len(splits_npz["ts_train"])),
            "val": int(len(splits_npz["ts_val"])),
            "test": int(len(splits_npz["ts_test"])),
        },
        "train_range": [str(splits_npz["ts_train"][0]), str(splits_npz["ts_train"][-1])],
        "val_range": [str(splits_npz["ts_val"][0]), str(splits_npz["ts_val"][-1])],
        "test_range": [str(splits_npz["ts_test"][0]), str(splits_npz["ts_test"][-1])],
    }

    ckpt_meta = {
        "trained": True,
        "dataset": "PEMS-BAY (70/10/20)",
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        **best_cfg,
        "split_info": split_info,
    }
    torch.save(
        {
            "state_dict": best_model.state_dict(),
            "metadata": ckpt_meta,
            "train_mean": train_mean,
            "train_std": train_std,
            "sensor_ids": sensor_ids,
            "horizons_min": horizons_min,
        },
        CKPT_DIR / "pems_bay_phase2_lstm.pt",
    )

    (METADATA_DIR / "pems_bay_phase2_lstm_config.json").write_text(json.dumps(ckpt_meta, indent=2), encoding="utf-8")
    (METADATA_DIR / "pems_bay_phase2_lstm_scaler.json").write_text(
        json.dumps(
            {
                "dataset": "PEMS-BAY (fit strictly on 70% train split)",
                "sensor_ids": sensor_ids,
                "train_mean_mph": [round(float(v), 4) for v in train_mean.squeeze(0)],
                "train_std_mph": [round(float(v), 4) for v in train_std.squeeze(0)],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    (RESULTS_DIR / "phase2_lstm_training_history.json").write_text(
        json.dumps({"best_config": best_cfg, "tuning_trials": tuning_logs, "history": best_history}, indent=2),
        encoding="utf-8",
    )

    eval_payload = {
        "dataset": "PEMS-BAY (70/10/20 Chronological Split)",
        "checkpoint": "models/checkpoints/pems_bay_phase2_lstm.pt",
        "split_info": split_info,
        "best_config": best_cfg,
        "tuning_trials": tuning_logs,
        "validation_metrics_mph": val_metrics,
        "test_metrics_mph": test_metrics,
    }
    (RESULTS_DIR / "phase2_lstm_evaluation.json").write_text(json.dumps(eval_payload, indent=2), encoding="utf-8")

    # Task 4 Plots: Loss curves, Actual vs Predicted, Error distribution
    _save_phase2_plots(best_history, y_test_raw, pers_test, ha_test, lstm_test, horizons_min, tuning_logs)

    print("=== Phase 2 PEMS-BAY Held-Out TEST Evaluation (70/10/20 Split, mph) ===")
    for r in test_metrics:
        print(
            f"  +{r['horizon_min']:2d}m | Persist MAE={r['persistence']['mae']:.4f} RMSE={r['persistence']['rmse']:.4f} MAPE={r['persistence']['mape']:.2f}% | "
            f"HA MAE={r['historical_average']['mae']:.4f} RMSE={r['historical_average']['rmse']:.4f} MAPE={r['historical_average']['mape']:.2f}% | "
            f"LSTM MAE={r['lstm']['mae']:.4f} RMSE={r['lstm']['rmse']:.4f} MAPE={r['lstm']['mape']:.2f}% R2={r['lstm']['r2']:.4f}"
        )
    return eval_payload


def _save_phase2_plots(
    history: Dict[str, List[float]],
    y_true: np.ndarray,
    pers_pred: np.ndarray,
    ha_pred: np.ndarray,
    lstm_pred: np.ndarray,
    horizons_min: List[int],
    tuning_logs: List[Dict[str, Any]],
) -> None:
    # 1. Loss curves
    fig, ax = plt.subplots(figsize=(8, 4.5))
    eps = range(1, len(history["train_mse_norm"]) + 1)
    ax.plot(eps, history["train_mse_norm"], label="Train MSE (norm)", color="#1d4ed8", linewidth=2)
    ax.plot(eps, history["val_mse_norm"], label="Validation MSE (norm)", color="#dc2626", linewidth=2)
    ax.set_title("Phase 2 TrafficSpeedLSTM Training & Validation Loss (PEMS-BAY 70/10/20)")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("MSE Loss (Standardized)")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "phase2_lstm_loss_curves.png", dpi=200)
    fig.savefig(PLOTS_DIR / "phase2_lstm_loss_curves.svg")
    plt.close(fig)

    # 2. Actual vs Predicted (sensor 0, 2-day test window = 576 steps)
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.5), sharex=True)
    sl = slice(0, min(576, len(y_true)))
    steps = np.arange(sl.stop) * 5.0 / 60.0  # hours
    for ax, (h_idx, h_min) in zip(axes.flat, enumerate(horizons_min)):
        ax.plot(steps, y_true[sl, 0, h_idx], label="Actual (mph)", color="#0f172a", linewidth=1.4)
        ax.plot(steps, lstm_pred[sl, 0, h_idx], label="LSTM", color="#2563eb", linewidth=1.3)
        ax.plot(steps, ha_pred[sl, 0, h_idx], label="Historical Avg", color="#d97706", linestyle="--", linewidth=1.0, alpha=0.85)
        ax.set_title(f"+{h_min} min Horizon (Test Sensor 400001)")
        ax.set_ylabel("Speed (mph)")
        ax.grid(alpha=0.25)
        if h_idx == 0:
            ax.legend(fontsize=8)
    axes[1, 0].set_xlabel("Test Elapsed Time (hours)")
    axes[1, 1].set_xlabel("Test Elapsed Time (hours)")
    fig.suptitle("Phase 2 Actual vs. Predicted Speeds on Held-Out Test Split", fontsize=12)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "phase2_lstm_actual_vs_predicted.png", dpi=200)
    fig.savefig(PLOTS_DIR / "phase2_lstm_actual_vs_predicted.svg")
    plt.close(fig)

    # 3. Error Distribution (Residuals histogram + horizon comparison)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8))
    residuals_15m = (y_true[:, :, 1] - lstm_pred[:, :, 1]).reshape(-1)
    clipped_res = np.clip(residuals_15m, -20.0, 20.0)
    ax1.hist(clipped_res, bins=60, color="#2563eb", alpha=0.8, edgecolor="white")
    ax1.axvline(0.0, color="#dc2626", linestyle="--", linewidth=1.3)
    ax1.set_title("+15 min Prediction Error Distribution (Actual - Pred)")
    ax1.set_xlabel("Error (mph, clipped to [-20, 20])")
    ax1.set_ylabel("Frequency")
    ax1.grid(alpha=0.25)

    abs_err_by_h = [np.abs(y_true[:, :, i] - lstm_pred[:, :, i]).reshape(-1) for i in range(len(horizons_min))]
    ax2.boxplot(abs_err_by_h, tick_labels=[f"+{h}m" for h in horizons_min], showfliers=False)
    ax2.set_title("Absolute Error Distribution by Horizon (Outliers Hidden)")
    ax2.set_xlabel("Forecast Horizon")
    ax2.set_ylabel("Absolute Error (mph)")
    ax2.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "phase2_lstm_error_distribution.png", dpi=200)
    fig.savefig(PLOTS_DIR / "phase2_lstm_error_distribution.svg")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seq-len", type=int, default=12)
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--patience", type=int, default=7)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    train_phase2_pems_lstm(
        seq_len=args.seq_len,
        epochs=args.epochs,
        batch_size=args.batch_size,
        patience=args.patience,
        seed=args.seed,
    )
