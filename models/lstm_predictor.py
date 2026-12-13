"""Multi-Horizon Traffic Forecasting (PEMS-BAY Highway & SUMO Intersection).

Evaluates Persistence, Moving Average (MA-6), Linear Autoregressive (Ridge AR),
Residual LSTM, and Corridor GCN-LSTM independently across horizons on strict
chronological splits with train-only scalers, early stopping, validation-only
hyperparameter tuning, checkpoint+scaler persistence, and inference services.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import numpy as np
import torch
import torch.nn as nn
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from models.gnn_encoder import CorridorGCNLSTM


class ResidualTrafficLSTM(nn.Module):
    """Per-sensor residual LSTM predicting speed deltas across [5, 15, 30, 60] min."""

    def __init__(self, num_sensors: int = 16, hidden_dim: int = 64, num_horizons: int = 4):
        super().__init__()
        self.num_sensors = num_sensors
        self.hidden_dim = hidden_dim
        self.num_horizons = num_horizons
        self.lstm = nn.LSTM(num_sensors, hidden_dim, num_layers=2, batch_first=True, dropout=0.15)
        self.head = nn.Linear(hidden_dim, num_sensors * num_horizons)
        # Zero-init readout so model starts near persistence and learns genuine temporal dynamics
        nn.init.zeros_(self.head.bias)
        nn.init.normal_(self.head.weight, std=0.01)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, N) -> out: (B, N, H)
        out, _ = self.lstm(x)
        delta = self.head(out[:, -1, :]).reshape(x.shape[0], self.num_sensors, self.num_horizons)
        last_obs = x[:, -1, :].unsqueeze(-1)
        return last_obs + delta


class TrafficSpeedLSTM(nn.Module):
    """Configurable multi-layer LSTM + Dropout + FC regressor for traffic speed horizons."""

    def __init__(
        self,
        num_sensors: int = 16,
        hidden_dim: int = 64,
        num_layers: int = 2,
        num_horizons: int = 4,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.num_sensors = num_sensors
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.num_horizons = num_horizons
        self.dropout_p = dropout
        self.lstm = nn.LSTM(
            input_size=num_sensors,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim, num_sensors * num_horizons)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, N) -> out: (B, N, H)
        seq_out, _ = self.lstm(x)
        feat = self.drop(seq_out[:, -1, :])
        return self.fc(feat).reshape(x.shape[0], self.num_sensors, self.num_horizons)


def compute_forecast_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, Any]:
    """Computes MAE, RMSE, stabilized MAPE, strict non-zero MAPE, and R2."""
    yt = y_true.reshape(-1).astype(np.float64)
    yp = y_pred.reshape(-1).astype(np.float64)
    mae = float(mean_absolute_error(yt, yp))
    rmse = float(np.sqrt(mean_squared_error(yt, yp)))
    # Stabilized denominator prevents division-by-zero blowup when actuals -> 0
    mape_clipped = float(np.mean(np.abs((yt - yp) / np.clip(np.abs(yt), 1.0, None))) * 100.0)
    nz_mask = np.abs(yt) >= 1.0
    near_zero_count = int((~nz_mask).sum())
    exact_zero_count = int((np.abs(yt) < 1e-6).sum())
    if np.any(nz_mask):
        mape_nonzero: Optional[float] = round(
            float(np.mean(np.abs((yt[nz_mask] - yp[nz_mask]) / np.abs(yt[nz_mask]))) * 100.0),
            2,
        )
    else:
        mape_nonzero = None
    r2 = float(r2_score(yt, yp))
    return {
        "mae": round(mae, 4),
        "rmse": round(rmse, 4),
        "mape": round(mape_clipped, 2),
        "mape_nonzero": mape_nonzero,
        "near_zero_count": near_zero_count,
        "exact_zero_count": exact_zero_count,
        "total_points": int(yt.size),
        "r2": round(r2, 4),
    }


def _metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    m = compute_forecast_metrics(y_true, y_pred)
    return {"mae": m["mae"], "rmse": m["rmse"], "mape": m["mape"], "r2": m["r2"]}


def _fit_ridge_baseline(
    X_train_np: np.ndarray,
    y_train_np: np.ndarray,
    X_test_np: np.ndarray,
    train_mean: np.ndarray,
    train_std: np.ndarray,
    num_sensors: int,
    num_horizons: int,
    alpha: float = 10.0,
) -> np.ndarray:
    """Fits Ridge AR strictly on chronological train split and returns raw mph predictions."""
    n_tr = X_train_np.shape[0]
    n_te = X_test_np.shape[0]
    X_tr_flat = X_train_np.reshape(n_tr, -1)
    y_tr_flat = y_train_np.reshape(n_tr, -1)
    X_te_flat = X_test_np.reshape(n_te, -1)

    ridge = Ridge(alpha=alpha, random_state=42)
    ridge.fit(X_tr_flat, y_tr_flat)
    pred_norm = ridge.predict(X_te_flat).reshape(n_te, num_sensors, num_horizons)
    return pred_norm * train_std[:, :, None] + train_mean[:, :, None]


def train_and_evaluate(
    data_path: str,
    epochs: int = 35,
    lr: float = 1e-3,
    batch_size: int = 128,
    seed: int = 42,
    patience: int = 7,
    tune_lrs: Tuple[float, ...] = (1e-3, 2e-3),
) -> Dict[str, Any]:
    torch.manual_seed(seed)
    np.random.seed(seed)

    loaded = np.load(data_path)
    X_train_np = loaded["X_train"].astype(np.float32)
    y_train_np = loaded["y_train"].astype(np.float32)
    X_val_np = loaded["X_val"].astype(np.float32)
    y_val_np = loaded["y_val"].astype(np.float32)
    X_test_np = loaded["X_test"].astype(np.float32)
    y_test_raw = loaded["y_test_raw"].astype(np.float32)  # (B, N, H) in mph
    train_mean = loaded["train_mean"].astype(np.float32)  # (1, N)
    train_std = loaded["train_std"].astype(np.float32)    # (1, N)
    norm_adj = torch.tensor(loaded["norm_adj"], dtype=torch.float32)
    horizons_min = [int(h) for h in loaded["horizons_min"]]
    sensor_ids = [int(s) for s in loaded["sensor_ids"]] if "sensor_ids" in loaded else list(range(X_train_np.shape[-1]))

    X_train = torch.tensor(X_train_np, dtype=torch.float32)
    y_train = torch.tensor(y_train_np, dtype=torch.float32)
    X_val = torch.tensor(X_val_np, dtype=torch.float32)
    y_val = torch.tensor(y_val_np, dtype=torch.float32)
    X_test = torch.tensor(X_test_np, dtype=torch.float32)

    num_sensors = X_train.shape[-1]
    seq_len = X_train.shape[1]
    num_horizons = y_train.shape[-1]

    def denorm(arr_norm: np.ndarray) -> np.ndarray:
        return arr_norm * train_std[:, :, None] + train_mean[:, :, None]

    # 1. Non-neural baselines evaluated strictly on held-out test split (in mph)
    x_test_raw = X_test_np * train_std[None, :, :] + train_mean[None, :, :]
    persistence_pred = np.repeat(x_test_raw[:, -1:, :].transpose(0, 2, 1), num_horizons, axis=-1)
    ma6_pred = np.repeat(x_test_raw[:, -6:, :].mean(axis=1, keepdims=True).transpose(0, 2, 1), num_horizons, axis=-1)
    ridge_pred = _fit_ridge_baseline(
        X_train_np, y_train_np, X_test_np, train_mean, train_std, num_sensors, num_horizons, alpha=10.0
    )

    # 2. Train & tune ResidualTrafficLSTM (hidden_dim=64 preserved for compatibility) with early stopping
    loss_fn = nn.L1Loss()
    tuning_trials: List[Dict[str, Any]] = []
    best_overall_val = float("inf")
    best_lstm_model: Optional[ResidualTrafficLSTM] = None
    best_lstm_history: Dict[str, List[float]] = {"train_l1": [], "val_l1": []}
    best_lstm_cfg: Dict[str, Any] = {}

    for cand_idx, cand_lr in enumerate(tune_lrs):
        torch.manual_seed(seed + cand_idx)
        cand_model = ResidualTrafficLSTM(num_sensors=num_sensors, hidden_dim=64, num_horizons=num_horizons)
        opt_lstm = torch.optim.Adam(cand_model.parameters(), lr=cand_lr, weight_decay=1e-5)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(opt_lstm, mode="min", factor=0.5, patience=3)

        best_val = float("inf")
        best_state = {k: v.clone() for k, v in cand_model.state_dict().items()}
        best_ep = 0
        no_improve = 0
        tr_curve: List[float] = []
        va_curve: List[float] = []

        for ep in range(1, epochs + 1):
            cand_model.train()
            perm = torch.randperm(len(X_train))
            ep_losses: List[float] = []
            for i in range(0, len(X_train), batch_size):
                idx = perm[i : i + batch_size]
                opt_lstm.zero_grad()
                loss = loss_fn(cand_model(X_train[idx]), y_train[idx])
                loss.backward()
                nn.utils.clip_grad_norm_(cand_model.parameters(), 1.0)
                opt_lstm.step()
                ep_losses.append(float(loss.item()))

            cand_model.eval()
            with torch.no_grad():
                val_loss = float(loss_fn(cand_model(X_val), y_val).item())
            train_loss = float(np.mean(ep_losses))
            tr_curve.append(round(train_loss, 5))
            va_curve.append(round(val_loss, 5))
            scheduler.step(val_loss)

            if val_loss < best_val - 1e-4:
                best_val = val_loss
                best_ep = ep
                best_state = {k: v.clone() for k, v in cand_model.state_dict().items()}
                no_improve = 0
            else:
                no_improve += 1

            if ep % 5 == 0 or ep == epochs or no_improve >= patience:
                print(
                    f"  [PEMS-BAY LSTM lr={cand_lr}] Epoch {ep:02d}/{epochs} | train_l1={train_loss:.4f} | val_l1={val_loss:.4f}",
                    flush=True,
                )
            if no_improve >= patience:
                print(f"  [PEMS-BAY LSTM lr={cand_lr}] Early stop at epoch {ep} (best={best_ep}, val_l1={best_val:.4f})", flush=True)
                break

        cand_model.load_state_dict(best_state)
        tuning_trials.append(
            {
                "lr": cand_lr,
                "hidden_dim": 64,
                "num_layers": 2,
                "best_epoch": best_ep,
                "epochs_ran": len(tr_curve),
                "best_val_l1_norm": round(best_val, 5),
            }
        )
        if best_val < best_overall_val:
            best_overall_val = best_val
            best_lstm_model = cand_model
            best_lstm_history = {"train_l1": tr_curve, "val_l1": va_curve}
            best_lstm_cfg = {
                "lr": cand_lr,
                "hidden_dim": 64,
                "num_layers": 2,
                "dropout": 0.15,
                "batch_size": batch_size,
                "patience": patience,
                "best_epoch": best_ep,
                "epochs_ran": len(tr_curve),
                "best_val_l1_norm": round(best_val, 5),
            }

    assert best_lstm_model is not None
    best_lstm_model.eval()
    with torch.no_grad():
        lstm_test_pred = denorm(best_lstm_model(X_test).numpy())

    # 3. Train Corridor GCN-LSTM (hidden_dim=32 preserved for compatibility) with early stopping
    torch.manual_seed(seed)
    gcn_lstm = CorridorGCNLSTM(num_nodes=num_sensors, hidden_dim=32, horizons=num_horizons)
    opt_gcn = torch.optim.Adam(gcn_lstm.parameters(), lr=lr, weight_decay=1e-5)
    gcn_sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt_gcn, mode="min", factor=0.5, patience=3)
    best_gcn_val = float("inf")
    best_gcn_ep = 0
    best_gcn_state = {k: v.clone() for k, v in gcn_lstm.state_dict().items()}
    gcn_tr_curve: List[float] = []
    gcn_va_curve: List[float] = []
    no_imp_gcn = 0

    for ep in range(1, epochs + 1):
        gcn_lstm.train()
        perm = torch.randperm(len(X_train))
        ep_losses = []
        for i in range(0, len(X_train), batch_size):
            idx = perm[i : i + batch_size]
            opt_gcn.zero_grad()
            loss = loss_fn(gcn_lstm(X_train[idx], norm_adj), y_train[idx])
            loss.backward()
            nn.utils.clip_grad_norm_(gcn_lstm.parameters(), 1.0)
            opt_gcn.step()
            ep_losses.append(float(loss.item()))

        gcn_lstm.eval()
        with torch.no_grad():
            val_losses = [
                float(loss_fn(gcn_lstm(X_val[vi : vi + batch_size * 2], norm_adj), y_val[vi : vi + batch_size * 2]).item())
                for vi in range(0, len(X_val), batch_size * 2)
            ]
            val_loss = float(np.mean(val_losses))
        train_loss = float(np.mean(ep_losses))
        gcn_tr_curve.append(round(train_loss, 5))
        gcn_va_curve.append(round(val_loss, 5))
        gcn_sched.step(val_loss)

        if val_loss < best_gcn_val - 1e-4:
            best_gcn_val = val_loss
            best_gcn_ep = ep
            best_gcn_state = {k: v.clone() for k, v in gcn_lstm.state_dict().items()}
            no_imp_gcn = 0
        else:
            no_imp_gcn += 1

        if ep % 5 == 0 or ep == epochs or no_imp_gcn >= patience:
            print(
                f"  [PEMS-BAY GCN-LSTM] Epoch {ep:02d}/{epochs} | train_l1={train_loss:.4f} | val_l1={val_loss:.4f}",
                flush=True,
            )
        if no_imp_gcn >= patience:
            print(f"  [PEMS-BAY GCN-LSTM] Early stop at epoch {ep} (best={best_gcn_ep}, val_l1={best_gcn_val:.4f})", flush=True)
            break

    gcn_lstm.load_state_dict(best_gcn_state)
    gcn_lstm.eval()
    with torch.no_grad():
        preds_list = [gcn_lstm(X_test[ti : ti + batch_size * 2], norm_adj).numpy() for ti in range(0, len(X_test), batch_size * 2)]
        gcn_test_pred = denorm(np.concatenate(preds_list, axis=0))

    # 4. Per-Horizon Evaluation (5, 15, 30, 60 min)
    per_horizon = []
    hybrid_selector = {}
    for h_idx, h_min in enumerate(horizons_min):
        yt_h = y_test_raw[:, :, h_idx]
        m_pers = compute_forecast_metrics(yt_h, persistence_pred[:, :, h_idx])
        m_ma6 = compute_forecast_metrics(yt_h, ma6_pred[:, :, h_idx])
        m_ridge = compute_forecast_metrics(yt_h, ridge_pred[:, :, h_idx])
        m_lstm = compute_forecast_metrics(yt_h, lstm_test_pred[:, :, h_idx])
        m_gcn = compute_forecast_metrics(yt_h, gcn_test_pred[:, :, h_idx])

        candidates = {
            "persistence": m_pers["mae"],
            "ma6": m_ma6["mae"],
            "linear_ar": m_ridge["mae"],
            "residual_lstm": m_lstm["mae"],
            "gcn_lstm": m_gcn["mae"],
        }
        winner = min(candidates, key=candidates.get)
        hybrid_selector[f"{h_min}m"] = winner

        per_horizon.append(
            {
                "horizon_min": h_min,
                "persistence": {k: m_pers[k] for k in ("mae", "rmse", "mape", "r2")},
                "ma6": {k: m_ma6[k] for k in ("mae", "rmse", "mape", "r2")},
                "linear_ar": {k: m_ridge[k] for k in ("mae", "rmse", "mape", "r2")},
                "residual_lstm": {k: m_lstm[k] for k in ("mae", "rmse", "mape", "r2")},
                "gcn_lstm": {k: m_gcn[k] for k in ("mae", "rmse", "mape", "r2")},
                "mape_diagnostics": {
                    "near_zero_count": m_lstm["near_zero_count"],
                    "exact_zero_count": m_lstm["exact_zero_count"],
                    "total_points": m_lstm["total_points"],
                    "lstm_mape_nonzero": m_lstm["mape_nonzero"],
                },
                "best_model_by_mae": winner,
            }
        )

    os.makedirs("models/checkpoints", exist_ok=True)
    os.makedirs("data/metadata", exist_ok=True)
    os.makedirs("results", exist_ok=True)

    # Save pure state_dicts to keep existing weights_only=True loader tests intact
    torch.save(best_lstm_model.state_dict(), "models/checkpoints/pems_bay_lstm.pt")
    torch.save(gcn_lstm.state_dict(), "models/checkpoints/pems_bay_gcn_lstm.pt")

    # Save full self-contained bundle with scalers, config, tuning, and loss curves
    bundle_meta = {
        "trained": True,
        "dataset": "PEMS-BAY",
        "num_sensors": num_sensors,
        "seq_len": seq_len,
        "num_horizons": num_horizons,
        "horizons_min": horizons_min,
        "sensor_ids": sensor_ids,
        "seed": seed,
        "splits": {"train": int(len(X_train)), "val": int(len(X_val)), "test": int(len(X_test))},
        "best_config": best_lstm_cfg,
        "tuning_trials": tuning_trials,
        "gcn_lstm_config": {
            "lr": lr,
            "hidden_dim": 32,
            "best_epoch": best_gcn_ep,
            "epochs_ran": len(gcn_tr_curve),
            "best_val_l1_norm": round(best_gcn_val, 5),
        },
        "loss_history": {
            "residual_lstm": best_lstm_history,
            "gcn_lstm": {"train_l1": gcn_tr_curve, "val_l1": gcn_va_curve},
        },
    }
    torch.save(
        {
            "state_dict": best_lstm_model.state_dict(),
            "metadata": bundle_meta,
            "train_mean": train_mean,
            "train_std": train_std,
            "sensor_ids": sensor_ids,
            "horizons_min": horizons_min,
        },
        "models/checkpoints/pems_bay_lstm_bundle.pt",
    )
    with open("data/metadata/pems_bay_lstm_config.json", "w", encoding="utf-8") as f:
        json.dump(bundle_meta, f, indent=2)

    report = {
        "dataset": "PEMS-BAY (Highway Speed Sensors — strictly separated from SUMO intersection control)",
        "num_sensors": num_sensors,
        "seq_len": seq_len,
        "horizons_min": horizons_min,
        "seed": seed,
        "splits": bundle_meta["splits"],
        "best_lstm_config": best_lstm_cfg,
        "tuning_trials": tuning_trials,
        "loss_history": bundle_meta["loss_history"],
        "per_horizon_test_metrics_mph": per_horizon,
        "recommended_horizon_aware_selector": hybrid_selector,
    }
    with open("results/pems_bay_horizon_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("=== Multi-Horizon PEMS-BAY Evaluation (Held-Out Test Split, mph) ===", flush=True)
    for row in per_horizon:
        print(
            f"  +{row['horizon_min']:2d}m | Persist={row['persistence']['mae']:.4f} | "
            f"MA6={row['ma6']['mae']:.4f} | Ridge={row['linear_ar']['mae']:.4f} | "
            f"LSTM={row['residual_lstm']['mae']:.4f} | GCN-LSTM={row['gcn_lstm']['mae']:.4f} | "
            f"Winner: {row['best_model_by_mae']}",
            flush=True,
        )
    return {
        "report": report,
        "y_test_raw": y_test_raw,
        "persistence_pred": persistence_pred,
        "ma6_pred": ma6_pred,
        "ridge_pred": ridge_pred,
        "lstm_test_pred": lstm_test_pred,
        "gcn_test_pred": gcn_test_pred,
    }


class HighwayLSTMInferenceService:
    """Standalone inference service for PEMS-BAY multi-horizon highway speed forecasting."""

    def __init__(
        self,
        bundle_path: str = "models/checkpoints/pems_bay_lstm_bundle.pt",
        state_dict_fallback: str = "models/checkpoints/pems_bay_lstm.pt",
        npz_fallback: str = "data/processed/pems_bay_lstm_windows.npz",
    ) -> None:
        self.meta: Dict[str, Any] = {}
        if os.path.exists(bundle_path):
            payload = torch.load(bundle_path, map_location="cpu", weights_only=False)
            self.meta = dict(payload.get("metadata", {}))
            self.train_mean = np.asarray(payload["train_mean"], dtype=np.float32)
            self.train_std = np.asarray(payload["train_std"], dtype=np.float32)
            self.sensor_ids = [int(s) for s in payload.get("sensor_ids", list(range(16)))]
            self.horizons_min = [int(h) for h in payload.get("horizons_min", [5, 15, 30, 60])]
            num_sensors = int(self.meta.get("num_sensors", self.train_mean.shape[-1]))
            hidden_dim = int(self.meta.get("best_config", {}).get("hidden_dim", 64))
            self.model = ResidualTrafficLSTM(
                num_sensors=num_sensors,
                hidden_dim=hidden_dim,
                num_horizons=len(self.horizons_min),
            )
            self.model.load_state_dict(payload["state_dict"])
        elif os.path.exists(state_dict_fallback) and os.path.exists(npz_fallback):
            loaded = np.load(npz_fallback)
            self.train_mean = loaded["train_mean"].astype(np.float32)
            self.train_std = loaded["train_std"].astype(np.float32)
            self.sensor_ids = [int(s) for s in loaded["sensor_ids"]]
            self.horizons_min = [int(h) for h in loaded["horizons_min"]]
            self.model = ResidualTrafficLSTM(
                num_sensors=int(self.train_mean.shape[-1]),
                hidden_dim=64,
                num_horizons=len(self.horizons_min),
            )
            sd = torch.load(state_dict_fallback, map_location="cpu", weights_only=True)
            self.model.load_state_dict(sd)
            self.meta = {"trained": True, "source": "state_dict_fallback"}
        else:
            raise FileNotFoundError(
                f"Neither bundle '{bundle_path}' nor fallback checkpoint/scalers found."
            )
        self.model.eval()
        self.seq_len = int(self.meta.get("seq_len", 12))
        self.num_sensors = int(self.train_mean.shape[-1])

    def predict_from_history(self, speed_history_mph: Any) -> Dict[str, Any]:
        """Predicts [5, 15, 30, 60] min sensor speeds from (12, 16) or (B, 12, 16) mph history."""
        t0 = time.perf_counter()
        arr = np.asarray(speed_history_mph, dtype=np.float32)
        if arr.ndim == 2:
            arr = arr[None, :, :]
        if arr.ndim != 3 or arr.shape[1] != self.seq_len or arr.shape[2] != self.num_sensors:
            raise ValueError(
                f"Expected history shape (T={self.seq_len}, N={self.num_sensors}) or (B, {self.seq_len}, {self.num_sensors}); got {tuple(arr.shape)}"
            )

        x_norm = (arr - self.train_mean[None, :, :]) / self.train_std[None, :, :]
        with torch.no_grad():
            pred_norm = self.model(torch.tensor(x_norm, dtype=torch.float32)).numpy()
        pred_mph = np.clip(pred_norm * self.train_std[:, :, None] + self.train_mean[:, :, None], 0.0, None)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        return {
            "dataset": "PEMS-BAY",
            "horizonsMin": self.horizons_min,
            "sensorIds": self.sensor_ids,
            "predictionsMph": np.round(pred_mph[0], 2).tolist() if pred_mph.shape[0] == 1 else np.round(pred_mph, 2).tolist(),
            "meanCorridorSpeedMph": [round(float(pred_mph[0, :, i].mean()), 2) for i in range(len(self.horizons_min))],
            "inferenceTimeMs": round(elapsed_ms, 3),
        }


class HighwayPhase2LSTMInferenceService:
    """Phase 2 prediction service loading trained 70/10/20 `TrafficSpeedLSTM` checkpoint."""

    def __init__(
        self,
        checkpoint_path: str = "models/checkpoints/pems_bay_phase2_lstm.pt",
    ) -> None:
        if not os.path.exists(checkpoint_path):
            raise FileNotFoundError(
                f"Trained Phase 2 PEMS-BAY LSTM checkpoint not found at '{checkpoint_path}'. "
                "Run `python scripts/train_phase2_pems_lstm.py` first."
            )
        payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        self.meta: Dict[str, Any] = dict(payload.get("metadata", {}))
        if not self.meta.get("trained", False):
            raise RuntimeError(f"Checkpoint '{checkpoint_path}' is not marked as trained.")

        self.train_mean = np.asarray(payload["train_mean"], dtype=np.float32)
        self.train_std = np.asarray(payload["train_std"], dtype=np.float32)
        self.sensor_ids = [int(s) for s in payload["sensor_ids"]]
        self.horizons_min = [int(h) for h in payload["horizons_min"]]
        self.seq_len = int(self.meta["seq_len"])
        self.num_sensors = int(self.meta["num_sensors"])

        self.model = TrafficSpeedLSTM(
            num_sensors=self.num_sensors,
            hidden_dim=int(self.meta["hidden_dim"]),
            num_layers=int(self.meta["num_layers"]),
            num_horizons=len(self.horizons_min),
            dropout=float(self.meta.get("dropout", 0.2)),
        )
        self.model.load_state_dict(payload["state_dict"])
        self.model.eval()
        self.checkpoint_path = checkpoint_path

    def predict_from_history(self, speed_history_mph: Any) -> Dict[str, Any]:
        """Predicts configured future speed horizons from (seq_len, num_sensors) mph history."""
        t0 = time.perf_counter()
        arr = np.asarray(speed_history_mph, dtype=np.float32)
        if arr.ndim == 2:
            arr = arr[None, :, :]
        if arr.ndim != 3 or arr.shape[1] != self.seq_len or arr.shape[2] != self.num_sensors:
            raise ValueError(
                f"Expected history shape (T={self.seq_len}, N={self.num_sensors}) or (B, {self.seq_len}, {self.num_sensors}); got {tuple(arr.shape)}"
            )
        if not np.isfinite(arr).all():
            raise ValueError("Input speed_history_mph contains NaN or Inf values.")

        x_norm = (arr - self.train_mean[None, :, :]) / self.train_std[None, :, :]
        with torch.no_grad():
            pred_norm = self.model(torch.tensor(x_norm, dtype=torch.float32)).numpy()
        pred_mph = np.clip(pred_norm * self.train_std[:, :, None] + self.train_mean[:, :, None], 0.0, None)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        return {
            "model": "Phase2_TrafficSpeedLSTM",
            "checkpoint": self.checkpoint_path,
            "dataset": "PEMS-BAY (70/10/20)",
            "seqLen": self.seq_len,
            "horizonsMin": self.horizons_min,
            "sensorIds": self.sensor_ids,
            "predictionsMph": np.round(pred_mph[0], 2).tolist() if pred_mph.shape[0] == 1 else np.round(pred_mph, 2).tolist(),
            "meanCorridorSpeedMph": [round(float(pred_mph[0, :, i].mean()), 2) for i in range(len(self.horizons_min))],
            "inferenceTimeMs": round(elapsed_ms, 3),
        }


class SUMOIntersectionLSTMForecaster(nn.Module):
    """Multi-horizon PyTorch LSTM trained on SUMO intersection telemetry.

    Input sequence features (7 dims per 5s step):
      [ns_count, ew_count, ns_queue, ew_queue, avg_speed_mps, phase_ns_flag, weather_code]

    Outputs (num_horizons=3 -> +5s, +15s, +30s; 4 targets per horizon):
      [total_vehicles, ns_queue, ew_queue, avg_speed_kmh]
    """

    def __init__(
        self,
        input_dim: int = 7,
        hidden_dim: int = 48,
        num_layers: int = 2,
        num_horizons: int = 3,
        target_dim: int = 4,
    ) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.num_horizons = num_horizons
        self.target_dim = target_dim
        self.lstm = nn.LSTM(
            input_dim,
            hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=0.1 if num_layers > 1 else 0.0,
        )
        self.head = nn.Linear(hidden_dim, num_horizons * target_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        pred = self.head(out[:, -1, :])
        return pred.reshape(x.shape[0], self.num_horizons, self.target_dim)


def load_trained_sumo_lstm(
    checkpoint_path: str = "models/checkpoints/sumo_lstm_forecaster.pt",
    require_trained: bool = False,
) -> Tuple[Optional[SUMOIntersectionLSTMForecaster], Dict[str, object]]:
    """Loads a validated trained SUMO LSTM forecaster checkpoint + train scaler."""
    if not os.path.exists(checkpoint_path):
        if require_trained:
            raise FileNotFoundError(
                f"Trained SUMO LSTM checkpoint not found at '{checkpoint_path}'. "
                "Run `python scripts/train_sumo_lstm.py` first."
            )
        return None, {"trained": False, "checkpoint": None}

    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    meta = dict(payload.get("metadata", {}))
    if require_trained and not meta.get("trained", False):
        raise RuntimeError(f"Checkpoint '{checkpoint_path}' is not marked as trained.")

    model = SUMOIntersectionLSTMForecaster(
        input_dim=int(meta.get("input_dim", 7)),
        hidden_dim=int(meta.get("hidden_dim", 48)),
        num_layers=int(meta.get("num_layers", 2)),
        num_horizons=int(meta.get("num_horizons", 3)),
        target_dim=int(meta.get("target_dim", 4)),
    )
    model.load_state_dict(payload["state_dict"])
    model.eval()
    meta["x_mean"] = payload["x_mean"]
    meta["x_std"] = payload["x_std"]
    meta["y_mean"] = payload["y_mean"]
    meta["y_std"] = payload["y_std"]
    return model, meta


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/processed/pems_bay_lstm_windows.npz", help="Path to preprocessed PEMS-BAY .npz")
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--patience", type=int, default=7)
    args = parser.parse_args()
    train_and_evaluate(
        args.data,
        epochs=args.epochs,
        batch_size=args.batch_size,
        seed=args.seed,
        patience=args.patience,
    )
