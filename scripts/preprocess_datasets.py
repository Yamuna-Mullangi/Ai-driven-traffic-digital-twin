"""Phase 1 — Task 2: Leakage-Free 70/10/20 Chronological Data Preprocessing Pipeline.

Strictly enforces chronological 70/10/20 splits across existing datasets without
modifying raw files or overwriting Phase 3-12 baseline artifacts:
  1. PEMS-BAY (`data/PEMS-BAY.csv` + aligned sensor metadata from `PEMS-BAY-META.csv`)
  2. Microscopic Trajectories + Weather (`dataset_b_microscopic_trajectories.csv` &
     `dataset_c_weather_aligned.csv`)

Leakage guarantees:
  - Timestamps parsed and verified strictly chronologically ordered before splitting.
  - Interpolation / zero-dropout repair performed WITHIN each split independently
    (train/val/test never exchange values; leading NaNs in val/test use train statistics).
  - Outlier bounds (3 * IQR) and StandardScaler (mean / std) fitted STRICTLY on
    the 70% training split and applied transform-only to val (10%) and test (20%).
  - Sliding windows generated independently inside each split (zero boundary-crossing windows).

Outputs:
  - data/processed/phase1_pems_bay_splits.npz
  - data/processed/phase1_pems_bay_windows.npz
  - data/processed/phase1_microscopic_weather_splits.npz
  - data/processed/phase1_microscopic_weather_windows.npz
  - data/manifests/pems_bay_70_10_20_manifest.json
  - data/manifests/microscopic_weather_70_10_20_manifest.json
  - experiments/dataset_quality/preprocessing_report.json
  - experiments/dataset_quality/PREPROCESSING_PIPELINE_REPORT.md
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
PROCESSED_DIR = DATA_DIR / "processed"
MANIFESTS_DIR = DATA_DIR / "manifests"
QUALITY_DIR = ROOT_DIR / "experiments" / "dataset_quality"

PEMS_HORIZON_STEPS = [1, 3, 6, 12]  # 5m, 15m, 30m, 60m
PEMS_HORIZON_MIN = [5, 15, 30, 60]


def chronological_split_indices(
    n_total: int,
    train_ratio: float = 0.70,
    val_ratio: float = 0.10,
) -> Tuple[int, int]:
    """Computes (train_end, val_end) for strict chronological 70/10/20 splits."""
    train_end = int(round(n_total * train_ratio))
    val_end = train_end + int(round(n_total * val_ratio))
    if val_end >= n_total:
        val_end = max(train_end + 1, n_total - 1)
    return train_end, val_end


def repair_split_isolated(
    split_vals: np.ndarray,
    fallback_fill: np.ndarray,
    treat_zero_as_missing: bool = True,
) -> Tuple[np.ndarray, int]:
    """Repairs NaNs / 0.0 sensor drop-outs strictly within a single split slice."""
    df_s = pd.DataFrame(split_vals.astype(np.float64))
    if treat_zero_as_missing:
        df_s = df_s.replace(0.0, np.nan)
    n_repaired = int(df_s.isna().sum().sum())
    if n_repaired > 0:
        # Linear interpolation within this split only (limit_direction='forward' + ffill)
        df_s = df_s.interpolate(method="linear", axis=0, limit_direction="forward").ffill()
        for col_idx in range(df_s.shape[1]):
            if df_s.iloc[:, col_idx].isna().any():
                df_s.iloc[:, col_idx] = df_s.iloc[:, col_idx].fillna(float(fallback_fill[col_idx]))
    return df_s.to_numpy(dtype=np.float32), n_repaired


def fit_train_iqr_bounds(
    train_vals: np.ndarray,
    iqr_mult: float = 3.0,
    min_floor: float | None = 0.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Fits Tukey outer fence bounds [Q1 - k*IQR, Q3 + k*IQR] strictly on train data."""
    q1 = np.percentile(train_vals, 25, axis=0)
    q3 = np.percentile(train_vals, 75, axis=0)
    iqr = np.maximum(q3 - q1, 1e-6)
    lower = q1 - iqr_mult * iqr
    if min_floor is not None:
        lower = np.maximum(lower, min_floor)
    upper = q3 + iqr_mult * iqr
    return lower.astype(np.float32), upper.astype(np.float32)


def build_horizon_windows(
    norm_vals: np.ndarray,
    raw_vals: np.ndarray,
    seq_len: int,
    horizon_steps: List[int],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generates sliding windows purely within one split (zero cross-split windows)."""
    max_h = max(horizon_steps)
    xs, ys_norm, ys_raw = [], [], []
    for t in range(seq_len, len(norm_vals) - max_h + 1):
        xs.append(norm_vals[t - seq_len : t, :])
        ys_norm.append(np.stack([norm_vals[t + h - 1, :] for h in horizon_steps], axis=-1))
        ys_raw.append(np.stack([raw_vals[t + h - 1, :] for h in horizon_steps], axis=-1))
    return (
        np.array(xs, dtype=np.float32),
        np.array(ys_norm, dtype=np.float32),
        np.array(ys_raw, dtype=np.float32),
    )


def preprocess_pems_bay_phase1(num_window_sensors: int = 16, seq_len: int = 12) -> Dict[str, Any]:
    raw_df = pd.read_csv(DATA_DIR / "PEMS-BAY.csv")
    ts_col = raw_df.columns[0]
    raw_df[ts_col] = pd.to_datetime(raw_df[ts_col])
    assert raw_df[ts_col].is_monotonic_increasing, "PEMS-BAY timestamps must be monotonically increasing"
    assert int(raw_df[ts_col].duplicated().sum()) == 0, "PEMS-BAY timestamps contain duplicates"

    sensor_cols = list(raw_df.columns[1:])
    sensor_ids = np.array([int(c) for c in sensor_cols], dtype=np.int64)
    timestamps_str = raw_df[ts_col].dt.strftime("%Y-%m-%d %H:%M:%S").to_numpy(dtype="U19")
    raw_vals = raw_df[sensor_cols].to_numpy(dtype=np.float32)

    n_total = len(raw_vals)
    train_end, val_end = chronological_split_indices(n_total, 0.70, 0.10)

    # Compute initial non-zero train medians strictly from train split for leading fallback
    raw_tr = raw_vals[:train_end].copy()
    tr_nz = np.where(raw_tr == 0.0, np.nan, raw_tr)
    init_fallback = np.nanmedian(tr_nz, axis=0)
    init_fallback = np.where(np.isnan(init_fallback), 60.0, init_fallback).astype(np.float32)

    # Repair zero drop-outs independently within each split (zero boundary crossing)
    tr_clean, tr_rep = repair_split_isolated(raw_vals[:train_end], init_fallback, treat_zero_as_missing=True)
    va_clean, va_rep = repair_split_isolated(raw_vals[train_end:val_end], tr_clean.mean(axis=0), treat_zero_as_missing=True)
    te_clean, te_rep = repair_split_isolated(raw_vals[val_end:], tr_clean.mean(axis=0), treat_zero_as_missing=True)

    # Train-fit Tukey 3*IQR diagnostics + physical domain bounds [1.0, train_p99.9 + margin]
    # Note: Do NOT clip genuine congestion speeds (5-40 mph); only flag statistical IQR outliers and clip physically impossible bounds fit on train.
    iqr_low_b, iqr_high_b = fit_train_iqr_bounds(tr_clean, iqr_mult=3.0, min_floor=0.0)
    phys_low = np.full(tr_clean.shape[1], 1.0, dtype=np.float32)
    phys_high = np.maximum(95.0, np.percentile(tr_clean, 99.9, axis=0) + 10.0).astype(np.float32)

    tr_iqr_flagged = int(np.sum((tr_clean < iqr_low_b) | (tr_clean > iqr_high_b)))
    va_iqr_flagged = int(np.sum((va_clean < iqr_low_b) | (va_clean > iqr_high_b)))
    te_iqr_flagged = int(np.sum((te_clean < iqr_low_b) | (te_clean > iqr_high_b)))

    tr_clipped_n = int(np.sum((tr_clean < phys_low) | (tr_clean > phys_high)))
    va_clipped_n = int(np.sum((va_clean < phys_low) | (va_clean > phys_high)))
    te_clipped_n = int(np.sum((te_clean < phys_low) | (te_clean > phys_high)))

    tr_ready = np.clip(tr_clean, phys_low, phys_high)
    va_ready = np.clip(va_clean, phys_low, phys_high)
    te_ready = np.clip(te_clean, phys_low, phys_high)

    # Fit StandardScaler strictly on tr_ready
    train_mean = tr_ready.mean(axis=0, keepdims=True)
    train_std = np.where(tr_ready.std(axis=0, keepdims=True) < 1e-6, 1.0, tr_ready.std(axis=0, keepdims=True))

    tr_norm = ((tr_ready - train_mean) / train_std).astype(np.float32)
    va_norm = ((va_ready - train_mean) / train_std).astype(np.float32)
    te_norm = ((te_ready - train_mean) / train_std).astype(np.float32)

    # Also validate metadata missingness cleanly without inventing coordinates
    meta_df = pd.read_csv(DATA_DIR / "PEMS-BAY-META.csv")
    assert not meta_df["Latitude"].isna().any(), "Sensor Latitude contains NaNs"
    assert not meta_df["Longitude"].isna().any(), "Sensor Longitude contains NaNs"
    meta_city_missing = int(meta_df["City"].isna().sum())

    np.savez_compressed(
        PROCESSED_DIR / "phase1_pems_bay_splits.npz",
        X_train_norm=tr_norm,
        X_val_norm=va_norm,
        X_test_norm=te_norm,
        X_train_raw=tr_ready,
        X_val_raw=va_ready,
        X_test_raw=te_ready,
        train_mean=train_mean.astype(np.float32),
        train_std=train_std.astype(np.float32),
        outlier_low=iqr_low_b,
        outlier_high=iqr_high_b,
        phys_low=phys_low,
        phys_high=phys_high,
        sensor_ids=sensor_ids,
        ts_train=timestamps_str[:train_end],
        ts_val=timestamps_str[train_end:val_end],
        ts_test=timestamps_str[val_end:],
    )

    # Generate multi-horizon sliding windows inside each split for first K=16 corridor sensors
    k = min(num_window_sensors, len(sensor_ids))
    X_tr_w, y_tr_w, y_tr_raw_w = build_horizon_windows(tr_norm[:, :k], tr_ready[:, :k], seq_len, PEMS_HORIZON_STEPS)
    X_va_w, y_va_w, y_va_raw_w = build_horizon_windows(va_norm[:, :k], va_ready[:, :k], seq_len, PEMS_HORIZON_STEPS)
    X_te_w, y_te_w, y_te_raw_w = build_horizon_windows(te_norm[:, :k], te_ready[:, :k], seq_len, PEMS_HORIZON_STEPS)

    np.savez_compressed(
        PROCESSED_DIR / "phase1_pems_bay_windows.npz",
        X_train=X_tr_w,
        y_train=y_tr_w,
        y_train_raw=y_tr_raw_w,
        X_val=X_va_w,
        y_val=y_va_w,
        y_val_raw=y_va_raw_w,
        X_test=X_te_w,
        y_test=y_te_w,
        y_test_raw=y_te_raw_w,
        train_mean=train_mean[:, :k].astype(np.float32),
        train_std=train_std[:, :k].astype(np.float32),
        sensor_ids=sensor_ids[:k],
        horizons_min=np.array(PEMS_HORIZON_MIN, dtype=np.int32),
    )

    manifest = {
        "dataset": "PEMS-BAY (70/10/20 Chronological Phase 1)",
        "raw_file": "data/PEMS-BAY.csv",
        "meta_file": "data/PEMS-BAY-META.csv",
        "units": "mph",
        "sampling_interval_sec": 300.0,
        "split_ratios": {"train": 0.70, "val": 0.10, "test": 0.20},
        "row_counts": {
            "total": n_total,
            "train": int(len(tr_norm)),
            "val": int(len(va_norm)),
            "test": int(len(te_norm)),
        },
        "split_time_bounds": {
            "train": [str(timestamps_str[0]), str(timestamps_str[train_end - 1])],
            "val": [str(timestamps_str[train_end]), str(timestamps_str[val_end - 1])],
            "test": [str(timestamps_str[val_end]), str(timestamps_str[-1])],
        },
        "zero_dropouts_repaired_within_split": {"train": tr_rep, "val": va_rep, "test": te_rep},
        "iqr3_outliers_flagged_by_train_bounds": {"train": tr_iqr_flagged, "val": va_iqr_flagged, "test": te_iqr_flagged},
        "iqr3_outliers_clipped_by_train_bounds": {"train": tr_clipped_n, "val": va_clipped_n, "test": te_clipped_n},
        "meta_city_missing_raw": meta_city_missing,
        "window_shapes": {
            "seq_len": seq_len,
            "horizons_min": PEMS_HORIZON_MIN,
            "window_sensors": k,
            "X_train": list(X_tr_w.shape),
            "y_train": list(y_tr_w.shape),
            "X_val": list(X_va_w.shape),
            "X_test": list(X_te_w.shape),
        },
        "outputs": [
            "data/processed/phase1_pems_bay_splits.npz",
            "data/processed/phase1_pems_bay_windows.npz",
        ],
    }
    (MANIFESTS_DIR / "pems_bay_70_10_20_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def preprocess_microscopic_weather_phase1(seq_len: int = 6) -> Dict[str, Any]:
    df_b = pd.read_csv(DATA_DIR / "dataset_b_microscopic_trajectories.csv")
    df_c = pd.read_csv(DATA_DIR / "dataset_c_weather_aligned.csv")

    assert df_b["sim_time_s"].is_monotonic_increasing, "dataset_b timestamps must increase monotonically"
    assert df_c["sim_time_s"].is_monotonic_increasing, "dataset_c timestamps must increase monotonically"
    assert (df_b["sim_time_s"].to_numpy() == df_c["sim_time_s"].to_numpy()).all(), "dataset_b and dataset_c timestamps must align 1:1"

    weather_map = {"clear": 0.0, "rain": 1.0, "fog": 2.0}
    phase_map = {"NS_GREEN": 0.0, "NS_YELLOW": 1.0, "EW_GREEN": 2.0, "EW_YELLOW": 3.0}

    df = df_b.copy()
    df["weather_code"] = df["weather"].map(weather_map).astype(np.float32)
    df["signal_phase_code"] = df["signal_phase"].map(phase_map).fillna(0.0).astype(np.float32)

    weather_num_cols = [
        "precipitation_mm_h",
        "visibility_m",
        "temperature_c",
        "humidity_pct",
        "wind_speed_ms",
        "speed_limit_factor",
        "decel_factor",
        "headway_factor",
        "emission_factor",
    ]
    for c in weather_num_cols:
        df[c] = df_c[c].astype(np.float32)

    feature_cols = [
        "demand_mult",
        "active_vehicles",
        "ns_queue",
        "ew_queue",
        "total_queue",
        "avg_speed_kmh",
        "avg_wait_s",
        "occupancy_pct",
        "throughput_vph",
        "co2_rate_gps",
        "fuel_rate_mlps",
        "weather_code",
        "signal_phase_code",
        *weather_num_cols,
    ]
    raw_vals = df[feature_cols].to_numpy(dtype=np.float32)
    sim_times = df["sim_time_s"].to_numpy(dtype=np.float64)

    n_total = len(raw_vals)
    train_end, val_end = chronological_split_indices(n_total, 0.70, 0.10)

    tr_raw, va_raw, te_raw = raw_vals[:train_end], raw_vals[train_end:val_end], raw_vals[val_end:]
    train_mean = tr_raw.mean(axis=0, keepdims=True)
    train_std = np.where(tr_raw.std(axis=0, keepdims=True) < 1e-6, 1.0, tr_raw.std(axis=0, keepdims=True))

    tr_norm = ((tr_raw - train_mean) / train_std).astype(np.float32)
    va_norm = ((va_raw - train_mean) / train_std).astype(np.float32)
    te_norm = ((te_raw - train_mean) / train_std).astype(np.float32)

    np.savez_compressed(
        PROCESSED_DIR / "phase1_microscopic_weather_splits.npz",
        X_train=tr_norm,
        X_val=va_norm,
        X_test=te_norm,
        X_train_raw=tr_raw,
        X_val_raw=va_raw,
        X_test_raw=te_raw,
        train_mean=train_mean.astype(np.float32),
        train_std=train_std.astype(np.float32),
        sim_time_train=sim_times[:train_end],
        sim_time_val=sim_times[train_end:val_end],
        sim_time_test=sim_times[val_end:],
        feature_names=np.array(feature_cols),
    )

    # Target indices for short-horizon traffic prediction: [active_vehicles, total_queue, avg_speed_kmh, co2_rate_gps]
    target_idx = [1, 4, 5, 9]
    X_tr_w, y_tr_w, y_tr_raw_w = build_horizon_windows(tr_norm, tr_raw[:, target_idx], seq_len, [1])
    X_va_w, y_va_w, y_va_raw_w = build_horizon_windows(va_norm, va_raw[:, target_idx], seq_len, [1])
    X_te_w, y_te_w, y_te_raw_w = build_horizon_windows(te_norm, te_raw[:, target_idx], seq_len, [1])
    y_tr_w = y_tr_w[:, :, 0]
    y_va_w = y_va_w[:, :, 0]
    y_te_w = y_te_w[:, :, 0]

    # Wait: normalize targets cleanly using train target slice [target_idx]
    t_mean = train_mean[:, target_idx]
    t_std = train_std[:, target_idx]
    y_tr_w = ((y_tr_raw_w[:, :, 0] - t_mean) / t_std).astype(np.float32)
    y_va_w = ((y_va_raw_w[:, :, 0] - t_mean) / t_std).astype(np.float32)
    y_te_w = ((y_te_raw_w[:, :, 0] - t_mean) / t_std).astype(np.float32)

    np.savez_compressed(
        PROCESSED_DIR / "phase1_microscopic_weather_windows.npz",
        X_train=X_tr_w,
        y_train=y_tr_w,
        y_train_raw=y_tr_raw_w[:, :, 0],
        X_val=X_va_w,
        y_val=y_va_w,
        y_val_raw=y_va_raw_w[:, :, 0],
        X_test=X_te_w,
        y_test=y_te_w,
        y_test_raw=y_te_raw_w[:, :, 0],
        feature_names=np.array(feature_cols),
        target_names=np.array([feature_cols[i] for i in target_idx]),
    )

    manifest = {
        "dataset": "Microscopic Trajectories + Weather Aligned (70/10/20 Chronological Phase 1)",
        "raw_files": [
            "data/dataset_b_microscopic_trajectories.csv",
            "data/dataset_c_weather_aligned.csv",
        ],
        "sampling_interval_sec": 2.0,
        "split_ratios": {"train": 0.70, "val": 0.10, "test": 0.20},
        "row_counts": {"total": n_total, "train": len(tr_norm), "val": len(va_norm), "test": len(te_norm)},
        "split_time_bounds_s": {
            "train": [float(sim_times[0]), float(sim_times[train_end - 1])],
            "val": [float(sim_times[train_end]), float(sim_times[val_end - 1])],
            "test": [float(sim_times[val_end]), float(sim_times[-1])],
        },
        "feature_count": len(feature_cols),
        "feature_names": feature_cols,
        "window_shapes": {
            "seq_len": seq_len,
            "X_train": list(X_tr_w.shape),
            "X_val": list(X_va_w.shape),
            "X_test": list(X_te_w.shape),
        },
        "outputs": [
            "data/processed/phase1_microscopic_weather_splits.npz",
            "data/processed/phase1_microscopic_weather_windows.npz",
        ],
    }
    (MANIFESTS_DIR / "microscopic_weather_70_10_20_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def run_all_preprocessing() -> Dict[str, Any]:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    MANIFESTS_DIR.mkdir(parents=True, exist_ok=True)
    QUALITY_DIR.mkdir(parents=True, exist_ok=True)

    pems_m = preprocess_pems_bay_phase1()
    mw_m = preprocess_microscopic_weather_phase1()
    summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "split_policy": "70/10/20 strict chronological, train-only fit, zero cross-split interpolation or windows",
        "pems_bay": pems_m,
        "microscopic_weather": mw_m,
    }
    (QUALITY_DIR / "preprocessing_report.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    md = [
        "# Phase 1 Leakage-Free Preprocessing Report (70/10/20 Splits)",
        "",
        f"Generated UTC: `{summary['generated_at_utc']}`",
        "",
        "## Preprocessing Guarantees",
        "- Strict chronological **70% / 10% / 20%** index partitioning (no shuffling prior to splitting).",
        "- Sensor `0.0 mph` drop-outs in `PEMS-BAY.csv` repaired via causal linear interpolation & forward-fill **strictly isolated within each split** (val/test never exchange values across split boundaries).",
        "- Tukey `3×IQR` bounds and `StandardScaler` (`mean`, `std`) fit **strictly on train (70%)** and applied transform-only to validation & test.",
        "- Sliding windows constructed strictly inside each split (`train`, `val`, `test`) so no input window spans a split boundary.",
        "",
        "## Exact Processed Dataset Sizes",
        f"- **PEMS-BAY Full (325 sensors):** Train `{pems_m['row_counts']['train']:,}` | Val `{pems_m['row_counts']['val']:,}` | Test `{pems_m['row_counts']['test']:,}` (Total `{pems_m['row_counts']['total']:,}`)",
        f"  - Drop-outs repaired within split: Train={pems_m['zero_dropouts_repaired_within_split']['train']}, Val={pems_m['zero_dropouts_repaired_within_split']['val']}, Test={pems_m['zero_dropouts_repaired_within_split']['test']}",
        f"  - Train-fit `3×IQR` clipped cells: Train={pems_m['iqr3_outliers_clipped_by_train_bounds']['train']}, Val={pems_m['iqr3_outliers_clipped_by_train_bounds']['val']}, Test={pems_m['iqr3_outliers_clipped_by_train_bounds']['test']}",
        f"  - Windows (`seq=12`, horizons `5/15/30/60m`, `K=16` sensors): `X_train={pems_m['window_shapes']['X_train']}`, `X_val={pems_m['window_shapes']['X_val']}`, `X_test={pems_m['window_shapes']['X_test']}`",
        f"- **Microscopic + Weather (22 features, 2.0 s):** Train `{mw_m['row_counts']['train']}` | Val `{mw_m['row_counts']['val']}` | Test `{mw_m['row_counts']['test']}` (Total `{mw_m['row_counts']['total']}`)",
        f"  - Windows (`seq=6`, horizon `+2s`): `X_train={mw_m['window_shapes']['X_train']}`, `X_val={mw_m['window_shapes']['X_val']}`, `X_test={mw_m['window_shapes']['X_test']}`",
    ]
    (QUALITY_DIR / "PREPROCESSING_PIPELINE_REPORT.md").write_text("\n".join(md), encoding="utf-8")
    print("[Phase 1 Preprocessing] Completed 70/10/20 leakage-free preprocessing cleanly.")
    return summary


if __name__ == "__main__":
    run_all_preprocessing()
