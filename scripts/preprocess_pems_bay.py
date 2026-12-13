"""Strict Chronological Preprocessing Pipeline for PEMS-BAY (Zenodo 4264445).

Explicitly separated from SUMO intersection control:
- Purpose: highway traffic-speed forecasting & spatio-temporal corridor modeling.
- Horizons: 5 min (1 step), 15 min (3 steps), 30 min (6 steps), and 60 min (12 steps).
- Zero future leakage: causal forward-fill only, scaler fit strictly on 70% train split.
"""

from __future__ import annotations

import argparse
import os
import numpy as np
import pandas as pd

PEMS_HORIZON_STEPS = [1, 3, 6, 12]  # 5 min, 15 min, 30 min, 60 min at 5-min intervals
PEMS_HORIZON_MINUTES = [5, 15, 30, 60]


def preprocess_pems_bay(
    input_path: str,
    output_path: str,
    seq_len: int = 12,
    num_sensors: int = 16,
) -> None:
    if input_path.endswith(".h5"):
        df = pd.read_hdf(input_path)
    else:
        df = pd.read_csv(input_path, index_col=0)

    # Strictly causal forward fill (no backward fill from future into train/test!)
    df = df.ffill().fillna(df.iloc[:1].mean())
    values = df.values[:, :num_sensors].astype(np.float32)

    n_total = len(values)
    train_end = int(n_total * 0.70)
    val_end = int(n_total * 0.85)

    # Fit normalization strictly on training split only
    train_mean = values[:train_end].mean(axis=0, keepdims=True)
    train_std = values[:train_end].std(axis=0, keepdims=True) + 1e-6
    norm = (values - train_mean) / train_std

    # Distance-free correlation adjacency built strictly on training split
    corr = np.corrcoef(values[:train_end].T)
    corr = np.nan_to_num(corr, nan=0.0)
    adj = np.where(corr > 0.55, corr, 0.0).astype(np.float32)
    np.fill_diagonal(adj, 1.0)
    deg = adj.sum(axis=1)
    d_inv_sqrt = np.diag(1.0 / np.sqrt(np.clip(deg, 1e-6, None)))
    norm_adj = (d_inv_sqrt @ adj @ d_inv_sqrt).astype(np.float32)

    max_h = max(PEMS_HORIZON_STEPS)

    def build_windows(start_idx: int, end_idx: int):
        xs, ys_raw, ys_norm = [], [], []
        for t in range(start_idx + seq_len, end_idx - max_h):
            xs.append(norm[t - seq_len : t, :])  # (seq_len, num_sensors)
            ys_norm.append(np.stack([norm[t + h - 1, :] for h in PEMS_HORIZON_STEPS], axis=-1))  # (N, 4)
            ys_raw.append(np.stack([values[t + h - 1, :] for h in PEMS_HORIZON_STEPS], axis=-1))  # (N, 4)
        return (
            np.array(xs, dtype=np.float32),
            np.array(ys_norm, dtype=np.float32),
            np.array(ys_raw, dtype=np.float32),
        )

    X_train, y_train_norm, y_train_raw = build_windows(0, train_end)
    X_val, y_val_norm, y_val_raw = build_windows(train_end, val_end)
    X_test, y_test_norm, y_test_raw = build_windows(val_end, n_total)

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    np.savez(
        output_path,
        X_train=X_train,
        y_train=y_train_norm,
        y_train_raw=y_train_raw,
        X_val=X_val,
        y_val=y_val_norm,
        y_val_raw=y_val_raw,
        X_test=X_test,
        y_test=y_test_norm,
        y_test_raw=y_test_raw,
        train_mean=train_mean,
        train_std=train_std,
        norm_adj=norm_adj,
        horizons_min=np.array(PEMS_HORIZON_MINUTES, dtype=np.int32),
    )
    print(
        f"Saved chronological PEMS-BAY splits ({num_sensors} sensors, horizons={PEMS_HORIZON_MINUTES}m) -> {output_path} | "
        f"train={len(X_train)}, val={len(X_val)}, test={len(X_test)}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Path to pems-bay.h5 or .csv")
    parser.add_argument("--output", default="data/pems_bay_processed.npz")
    parser.add_argument("--seq-len", type=int, default=12)
    parser.add_argument("--sensors", type=int, default=16)
    args = parser.parse_args()
    preprocess_pems_bay(args.input, args.output, seq_len=args.seq_len, num_sensors=args.sensors)
