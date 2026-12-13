"""Phase 3 — Reproducible Data Preprocessing, Feature Engineering & Schema Separation.

Uses ONLY existing verified datasets in `data/` without downloading duplicates or
modifying original raw files:
  1. PEMS-BAY (`data/PEMS-BAY.csv` + `data/PEMS-BAY-META.csv`)
  2. Microscopic Trajectories + Weather (`data/dataset_b_microscopic_trajectories.csv` + `data/dataset_c_weather_aligned.csv`)
  3. Native Eclipse SUMO + TraCI Intersection & Vehicle Telemetry (collected live via TraCI)

Enforces strict chronological 70/15/15 splits, train-only normalization scalers,
exact sensor metadata alignment, spatial Haversine GNN graph construction, and zero leakage.
"""

from __future__ import annotations

import json
import math
import os
import sys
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

from backend.sumo_controller import SUMOTraCIController
from models.gnn_encoder import SUMO_NODE_ORDER, build_sumo_normalized_adjacency

PROCESSED_DIR = ROOT_DIR / "data" / "processed"
METADATA_DIR = ROOT_DIR / "data" / "metadata"
PLOTS_DIR = ROOT_DIR / "plots"


def _haversine_km_matrix(lats: np.ndarray, lons: np.ndarray) -> np.ndarray:
    """Computes pairwise great-circle distance (km) for (N,) lat/lon arrays."""
    r = 6371.0
    lat_r = np.radians(lats)[:, None]
    lon_r = np.radians(lons)[:, None]
    dlat = lat_r - lat_r.T
    dlon = lon_r - lon_r.T
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat_r) * np.cos(lat_r.T) * (np.sin(dlon / 2.0) ** 2)
    return 2.0 * r * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def preprocess_pems_bay_all() -> Dict[str, Any]:
    raw_csv = ROOT_DIR / "data" / "PEMS-BAY.csv"
    meta_csv = ROOT_DIR / "data" / "PEMS-BAY-META.csv"

    df = pd.read_csv(raw_csv, index_col=0)
    df.index = pd.to_datetime(df.index)

    # Deduplicate and sort chronologically if needed (verify exact counts first)
    dup_ts_count = int(df.index.duplicated().sum())
    if dup_ts_count > 0:
        df = df[~df.index.duplicated(keep="first")]
    was_monotonic = bool(df.index.is_monotonic_increasing)
    if not was_monotonic:
        df = df.sort_index()

    diffs = df.index.to_series().diff().dropna()
    irregular_gaps = {
        str(ts): str(delta)
        for ts, delta in diffs[diffs != pd.Timedelta("5min")].items()
    }

    raw_na_count = int(df.isna().sum().sum())
    zero_count = int((df == 0.0).sum().sum())
    sensors_with_zeros = int(((df == 0.0).sum(axis=0) > 0).sum())
    zeros_per_sensor = (df == 0.0).sum(axis=0).to_dict()

    # Causal sensor drop-out repair: treat exact 0.0 speed drop-outs & NaNs via forward fill only
    # (never backward-fill across future timesteps; any leading NaN uses row-0 spatial median).
    clean_df = df.replace(0.0, np.nan).ffill()
    if clean_df.isna().any().any():
        first_row_median = float(clean_df.iloc[0].median())
        clean_df = clean_df.fillna(first_row_median)

    values = clean_df.values.astype(np.float32)  # (52116, 325)
    n_total, n_sensors = values.shape
    train_end = int(n_total * 0.70)
    val_end = int(n_total * 0.85)

    # Align PEMS-BAY-META strictly to PEMS-BAY.csv sensor column ordering
    csv_sensor_ids = [int(c) for c in clean_df.columns]
    meta_raw = pd.read_csv(meta_csv)
    dup_meta_ids = int(meta_raw["sensor_id"].duplicated().sum())
    meta_aligned = meta_raw.set_index("sensor_id").loc[csv_sensor_ids].reset_index()
    meta_aligned["City"] = meta_aligned["City"].fillna(-1).astype(int)

    # Fit standardization scaler strictly on training split [0:train_end]
    train_vals = values[:train_end]
    train_mean = train_vals.mean(axis=0, keepdims=True)
    train_std = np.where(train_vals.std(axis=0, keepdims=True) < 1e-6, 1.0, train_vals.std(axis=0, keepdims=True))
    norm_vals = ((values - train_mean) / train_std).astype(np.float32)

    meta_aligned["train_mean_mph"] = np.round(train_mean.squeeze(0), 4)
    meta_aligned["train_std_mph"] = np.round(train_std.squeeze(0), 4)
    meta_aligned["zero_readings_repaired"] = [int(zeros_per_sensor[str(sid)]) for sid in csv_sensor_ids]
    meta_aligned.to_csv(METADATA_DIR / "pems_bay_sensors_aligned.csv", index=False)

    # Save full 325-sensor chronological splits
    np.save(PROCESSED_DIR / "pems_bay_train_norm.npy", norm_vals[:train_end])
    np.save(PROCESSED_DIR / "pems_bay_val_norm.npy", norm_vals[train_end:val_end])
    np.save(PROCESSED_DIR / "pems_bay_test_norm.npy", norm_vals[val_end:])

    np.savez(
        METADATA_DIR / "pems_bay_scaler.npz",
        sensor_ids=np.array(csv_sensor_ids, dtype=np.int64),
        train_mean=train_mean.astype(np.float32),
        train_std=train_std.astype(np.float32),
    )
    with open(METADATA_DIR / "pems_bay_scaler.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "dataset": "PEMS-BAY",
                "num_sensors": n_sensors,
                "fit_split": f"[0:{train_end}] ({df.index[0]} -> {df.index[train_end - 1]})",
                "sensor_ids_first_16": csv_sensor_ids[:16],
                "mean_mph_summary": {
                    "min": round(float(train_mean.min()), 4),
                    "max": round(float(train_mean.max()), 4),
                    "global_mean": round(float(train_mean.mean()), 4),
                },
                "std_mph_summary": {
                    "min": round(float(train_std.min()), 4),
                    "max": round(float(train_std.max()), 4),
                    "global_mean": round(float(train_std.mean()), 4),
                },
            },
            f,
            indent=2,
        )

    # Build verified spatial sensor graph (325x325) from Haversine distances in PEMS-BAY-META
    lats = meta_aligned["Latitude"].values.astype(np.float64)
    lons = meta_aligned["Longitude"].values.astype(np.float64)
    dist_km = _haversine_km_matrix(lats, lons)
    sigma_km = 3.5
    radius_km = 8.0
    adj_spatial = np.exp(-((dist_km / sigma_km) ** 2)).astype(np.float32)
    adj_spatial[dist_km > radius_km] = 0.0
    # Boost same-freeway directional connectivity
    fwys = meta_aligned["Fwy"].to_numpy()
    dirs = np.asarray(meta_aligned["Dir"].tolist())
    same_corridor = (fwys[:, None] == fwys[None, :]) & (dirs[:, None] == dirs[None, :])
    adj_spatial = np.where(same_corridor & (dist_km <= 12.0), np.maximum(adj_spatial, 0.25), adj_spatial)
    np.fill_diagonal(adj_spatial, 1.0)
    deg = adj_spatial.sum(axis=1)
    d_inv_sqrt = np.diag(1.0 / np.sqrt(np.clip(deg, 1e-6, None)))
    norm_adj_325 = (d_inv_sqrt @ adj_spatial @ d_inv_sqrt).astype(np.float32)

    # Static spatial node features (325, 5): [lat_norm, lon_norm, abs_pm_norm, length_norm, lanes_norm]
    static_raw = meta_aligned[["Latitude", "Longitude", "Abs_PM", "Length", "Lanes"]].values.astype(np.float32)
    st_mean = static_raw.mean(axis=0, keepdims=True)
    st_std = np.where(static_raw.std(axis=0, keepdims=True) < 1e-6, 1.0, static_raw.std(axis=0, keepdims=True))
    node_static_norm = ((static_raw - st_mean) / st_std).astype(np.float32)

    np.savez(
        PROCESSED_DIR / "pems_bay_gnn_graph_325.npz",
        sensor_ids=np.array(csv_sensor_ids, dtype=np.int64),
        dist_km=dist_km.astype(np.float32),
        adj_spatial=adj_spatial,
        norm_adj=norm_adj_325,
        node_static_features=node_static_norm,
    )
    n_edges = int((adj_spatial > 0).sum() - n_sensors)
    with open(METADATA_DIR / "pems_bay_gnn_metadata.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "num_nodes": n_sensors,
                "directed_nonzero_edges_excl_self": n_edges,
                "avg_degree_excl_self": round(n_edges / n_sensors, 2),
                "sigma_km": sigma_km,
                "radius_km": radius_km,
                "static_feature_names": ["Latitude_norm", "Longitude_norm", "Abs_PM_norm", "Length_norm", "Lanes_norm"],
                "sensor_order_matches_pems_csv": True,
            },
            f,
            indent=2,
        )

    # Multi-horizon LSTM sliding-window dataset (16-sensor subset matching models/lstm_predictor.py)
    seq_len = 12
    horizons_steps = [1, 3, 6, 12]
    horizons_min = [5, 15, 30, 60]
    k_sub = 16
    max_h = max(horizons_steps)
    vals_sub_raw = values[:, :k_sub]
    vals_sub_norm = norm_vals[:, :k_sub]
    adj_sub = adj_spatial[:k_sub, :k_sub].copy()
    deg_sub = adj_sub.sum(axis=1)
    d_sub_inv = np.diag(1.0 / np.sqrt(np.clip(deg_sub, 1e-6, None)))
    norm_adj_sub = (d_sub_inv @ adj_sub @ d_sub_inv).astype(np.float32)

    def _build_windows(start_i: int, end_i: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        xs, ys_n, ys_r = [], [], []
        for t in range(start_i + seq_len, end_i - max_h):
            xs.append(vals_sub_norm[t - seq_len : t, :])
            ys_n.append(np.stack([vals_sub_norm[t + h - 1, :] for h in horizons_steps], axis=-1))
            ys_r.append(np.stack([vals_sub_raw[t + h - 1, :] for h in horizons_steps], axis=-1))
        return (
            np.array(xs, dtype=np.float32),
            np.array(ys_n, dtype=np.float32),
            np.array(ys_r, dtype=np.float32),
        )

    X_tr, y_tr, y_tr_r = _build_windows(0, train_end)
    X_va, y_va, y_va_r = _build_windows(train_end, val_end)
    X_te, y_te, y_te_r = _build_windows(val_end, n_total)

    np.savez(
        PROCESSED_DIR / "pems_bay_lstm_windows.npz",
        X_train=X_tr,
        y_train=y_tr,
        y_train_raw=y_tr_r,
        X_val=X_va,
        y_val=y_va,
        y_val_raw=y_va_r,
        X_test=X_te,
        y_test=y_te,
        y_test_raw=y_te_r,
        train_mean=train_mean[:, :k_sub],
        train_std=train_std[:, :k_sub],
        norm_adj=norm_adj_sub,
        sensor_ids=np.array(csv_sensor_ids[:k_sub], dtype=np.int64),
        horizons_min=np.array(horizons_min, dtype=np.int32),
    )

    return {
        "raw_shape": [n_total, n_sensors],
        "time_range": [str(df.index.min()), str(df.index.max())],
        "sampling_interval": "5 min (52,114 steps) + 1 DST gap (01:05:00 at 2017-03-12 03:00:00)",
        "irregular_gaps": irregular_gaps,
        "duplicate_timestamps": dup_ts_count,
        "duplicate_meta_sensor_ids": dup_meta_ids,
        "raw_missing_values": raw_na_count,
        "zero_speed_anomalies_repaired": zero_count,
        "sensors_with_zero_anomalies": sensors_with_zeros,
        "meta_order_reindexed_to_csv": True,
        "splits_rows": {"train": train_end, "val": val_end - train_end, "test": n_total - val_end},
        "splits_dates": {
            "train": [str(df.index[0]), str(df.index[train_end - 1])],
            "val": [str(df.index[train_end]), str(df.index[val_end - 1])],
            "test": [str(df.index[val_end]), str(df.index[-1])],
        },
        "lstm_window_shapes": {
            "X_train": list(X_tr.shape),
            "y_train": list(y_tr.shape),
            "X_val": list(X_va.shape),
            "y_val": list(y_va.shape),
            "X_test": list(X_te.shape),
            "y_test": list(y_te.shape),
        },
        "gnn_graph_shape": {"adj_spatial": [n_sensors, n_sensors], "edges_excl_self": n_edges},
        "train_mean_global_mph": round(float(train_mean.mean()), 4),
        "train_std_global_mph": round(float(train_std.mean()), 4),
    }


def preprocess_microscopic_and_weather() -> Dict[str, Any]:
    b_path = ROOT_DIR / "data" / "dataset_b_microscopic_trajectories.csv"
    c_path = ROOT_DIR / "data" / "dataset_c_weather_aligned.csv"

    df_b = pd.read_csv(b_path)
    df_c = pd.read_csv(c_path)

    # Validate timestamps & sorting
    df_b = df_b.drop_duplicates(subset=["sim_time_s"]).sort_values("sim_time_s").reset_index(drop=True)
    df_c = df_c.drop_duplicates(subset=["sim_time_s"]).sort_values("sim_time_s").reset_index(drop=True)
    ts_exact_match = bool((df_b["sim_time_s"] == df_c["sim_time_s"]).all())
    weather_exact_match = bool((df_b["weather"] == df_c["condition"]).all())

    merged = pd.merge(df_b, df_c, on="sim_time_s", how="inner")
    # Reproducible numeric feature engineering
    weather_code_map = {"clear": 0.0, "rain": 0.5, "fog": 1.0}
    phase_ns_map = {"NS_GREEN": 1.0, "NS_YELLOW": 0.5, "EW_GREEN": 0.0, "EW_YELLOW": 0.0}
    merged["weather_code"] = merged["condition"].map(weather_code_map).astype(np.float32)
    merged["phase_ns_code"] = merged["signal_phase"].map(phase_ns_map).fillna(0.0).astype(np.float32)
    merged["queue_imbalance"] = (merged["ns_queue"] - merged["ew_queue"]).astype(np.float32)
    merged["effective_speed_mps"] = (merged["avg_speed_kmh"] / 3.6).astype(np.float32)

    merged.to_csv(PROCESSED_DIR / "microscopic_weather_merged.csv", index=False)

    num_cols = [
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
        "precipitation_mm_h",
        "visibility_m",
        "temperature_c",
        "humidity_pct",
        "wind_speed_ms",
        "speed_limit_factor",
        "decel_factor",
        "headway_factor",
        "emission_factor",
        "weather_code",
        "phase_ns_code",
        "queue_imbalance",
    ]
    mat = merged[num_cols].values.astype(np.float32)
    n = len(mat)
    tr_end = int(n * 0.70)
    va_end = int(n * 0.85)

    mu = mat[:tr_end].mean(axis=0, keepdims=True)
    sd = np.where(mat[:tr_end].std(axis=0, keepdims=True) < 1e-6, 1.0, mat[:tr_end].std(axis=0, keepdims=True))
    mat_norm = ((mat - mu) / sd).astype(np.float32)

    np.savez(
        PROCESSED_DIR / "microscopic_weather_splits.npz",
        X_train=mat_norm[:tr_end],
        X_val=mat_norm[tr_end:va_end],
        X_test=mat_norm[va_end:],
        sim_time_train=merged["sim_time_s"].values[:tr_end],
        sim_time_val=merged["sim_time_s"].values[tr_end:va_end],
        sim_time_test=merged["sim_time_s"].values[va_end:],
        feature_names=np.array(num_cols),
    )
    with open(METADATA_DIR / "microscopic_weather_scaler.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "feature_names": num_cols,
                "train_mean": [round(float(v), 5) for v in mu.squeeze(0)],
                "train_std": [round(float(v), 5) for v in sd.squeeze(0)],
                "splits": {"train": tr_end, "val": va_end - tr_end, "test": n - va_end},
            },
            f,
            indent=2,
        )

    return {
        "rows_merged": n,
        "columns_merged": int(merged.shape[1]),
        "ts_exact_match": ts_exact_match,
        "weather_exact_match": weather_exact_match,
        "sampling_interval_s": 2.0,
        "time_range_s": [float(merged["sim_time_s"].min()), float(merged["sim_time_s"].max())],
        "weather_distribution": merged["condition"].value_counts().to_dict(),
        "splits": {"train": tr_end, "val": va_end - tr_end, "test": n - va_end},
    }


def collect_and_preprocess_sumo_telemetry(seed: int = 42) -> Dict[str, Any]:
    """Collects genuine SUMO + TraCI intersection and microscopic vehicle telemetry,
    then constructs separate SUMO LSTM & 5-node GNN preprocessed datasets."""
    regimes = [
        ("R0_clear_normal", "clear", 1.00),
        ("R1_rain_moderate", "rain", 1.20),
        ("R2_fog_cautious", "fog", 0.90),
        ("R3_clear_peak", "clear", 1.45),
    ]
    duration_sec = 240
    steps = duration_sec * 10
    veh_sample_every = 20  # every 2.0s for microscopic vehicle trajectories
    int_sample_every = 50  # every 5.0s for intersection LSTM/GNN state

    vehicle_rows: List[Dict[str, Any]] = []
    intersection_rows: List[Dict[str, Any]] = []
    gnn_x_list: List[np.ndarray] = []
    gnn_y_list: List[np.ndarray] = []

    for r_idx, (r_name, weather, scale) in enumerate(regimes):
        ctrl = SUMOTraCIController(seed=seed + r_idx * 29, demand_scale=scale, require_trained_gnn=False)
        ctrl.start()
        ctrl.apply_weather(weather)
        prev_gnn_x: np.ndarray | None = None

        try:
            for s in range(steps):
                frame = ctrl.step()
                if s > 0 and s % int_sample_every == 0:
                    app = frame["approaches"]
                    ns_q = app["N"]["queue"] + app["S"]["queue"]
                    ew_q = app["E"]["queue"] + app["W"]["queue"]
                    cur_q = ns_q if frame["signal"]["nsColor"] == "green" else ew_q
                    opp_q = ew_q if frame["signal"]["nsColor"] == "green" else ns_q
                    if ctrl.can_switch_phase() and (opp_q > cur_q + 1 or (cur_q == 0 and opp_q > 0)):
                        ctrl.request_phase_switch()

                    intersection_rows.append(
                        {
                            "regime_id": r_idx,
                            "regime_name": r_name,
                            "sim_time_s": float(frame["simTime"]),
                            "weather": weather,
                            "weather_code": float(frame["weatherCode"]),
                            "demand_scale": scale,
                            "ns_count": int(app["N"]["vehicleCount"] + app["S"]["vehicleCount"]),
                            "ew_count": int(app["E"]["vehicleCount"] + app["W"]["vehicleCount"]),
                            "active_vehicles": int(frame["summary"]["activeVehicles"]),
                            "ns_queue": int(ns_q),
                            "ew_queue": int(ew_q),
                            "total_queue": int(frame["summary"]["totalQueue"]),
                            "avg_speed_mps": round(float(np.mean([app[a]["avg_speed"] for a in ("N", "S", "E", "W")])), 4),
                            "avg_speed_kmh": float(frame["summary"]["avgSpeedKmh"]),
                            "avg_wait_s": float(frame["summary"]["avgWaitingTimeSec"]),
                            "phase_ns": 1.0 if frame["signal"]["nsColor"] == "green" else 0.0,
                            "signal_phase": str(frame["signal"]["phase"]),
                            "co2_rate_gps": float(frame["emissions"]["co2RateGps"]),
                            "fuel_rate_mlps": float(frame["emissions"]["fuelRateMlps"]),
                            "throughput_total": int(frame["throughputTotal"]),
                        }
                    )

                    cur_gnn_x = np.array(frame["graphNodeFeatures"], dtype=np.float32)
                    cur_q_target = np.array(
                        [
                            min(1.0, app["N"]["queue"] / 10.0),
                            min(1.0, app["S"]["queue"] / 10.0),
                            min(1.0, app["E"]["queue"] / 10.0),
                            min(1.0, app["W"]["queue"] / 10.0),
                        ],
                        dtype=np.float32,
                    )
                    if prev_gnn_x is not None:
                        gnn_x_list.append(prev_gnn_x)
                        gnn_y_list.append(cur_q_target)
                    prev_gnn_x = cur_gnn_x

                if s % veh_sample_every == 0:
                    for v in frame["vehicles"]:
                        vehicle_rows.append(
                            {
                                "regime_id": r_idx,
                                "regime_name": r_name,
                                "sim_time_s": float(frame["simTime"]),
                                "vehicle_id": str(v["id"]),
                                "vehicle_type": str(v["type"]),
                                "approach": str(v["approach"]),
                                "road_id": str(v["roadId"]),
                                "lane_index": int(v["lane"]),
                                "x_m": float(v["x"]),
                                "z_m": float(v["z"]),
                                "heading_rad": float(v["heading"]),
                                "speed_mps": float(v["speed"]),
                                "acceleration_mps2": float(v["acceleration"]),
                                "waiting_time_s": float(v["waitingTime"]),
                                "distance_to_stop_line_m": float(v["distanceToStopLine"]),
                                "co2_rate_gps": float(v["co2RateGps"]),
                                "fuel_rate_mlps": float(v["fuelRateMlps"]),
                                "weather": weather,
                            }
                        )
        finally:
            ctrl.close()

    veh_df = pd.DataFrame(vehicle_rows)
    int_df = pd.DataFrame(intersection_rows)
    veh_df.to_csv(PROCESSED_DIR / "sumo_vehicle_trajectories.csv", index=False)
    int_df.to_csv(PROCESSED_DIR / "sumo_intersection_telemetry.csv", index=False)

    # Build SUMO LSTM sliding-window dataset (seq_len=6, horizons=[5, 15, 30]s)
    feat_cols = ["ns_count", "ew_count", "ns_queue", "ew_queue", "avg_speed_mps", "phase_ns", "weather_code"]
    tgt_cols = ["active_vehicles", "ns_queue", "ew_queue", "avg_speed_kmh"]
    seq_len = 6
    h_steps = [1, 3, 6]
    max_h = max(h_steps)
    win_x, win_y = [], []
    for _, grp in int_df.groupby("regime_id", sort=False):
        xr = grp[feat_cols].values.astype(np.float32)
        yr = grp[tgt_cols].values.astype(np.float32)
        for t in range(seq_len, len(grp) - max_h):
            win_x.append(xr[t - seq_len : t])
            win_y.append(np.stack([yr[t + h - 1] for h in h_steps], axis=0))

    X_sumo = np.array(win_x, dtype=np.float32)
    Y_sumo = np.array(win_y, dtype=np.float32)
    n_s = len(X_sumo)
    s_tr = int(n_s * 0.70)
    s_va = int(n_s * 0.85)

    sx_mu = X_sumo[:s_tr].mean(axis=(0, 1), keepdims=True)
    sx_sd = np.where(X_sumo[:s_tr].std(axis=(0, 1), keepdims=True) < 1e-6, 1.0, X_sumo[:s_tr].std(axis=(0, 1), keepdims=True))
    sy_mu = Y_sumo[:s_tr].mean(axis=(0, 1), keepdims=True)
    sy_sd = np.where(Y_sumo[:s_tr].std(axis=(0, 1), keepdims=True) < 1e-6, 1.0, Y_sumo[:s_tr].std(axis=(0, 1), keepdims=True))

    X_sumo_n = ((X_sumo - sx_mu) / sx_sd).astype(np.float32)
    Y_sumo_n = ((Y_sumo - sy_mu) / sy_sd).astype(np.float32)

    np.savez(
        PROCESSED_DIR / "sumo_lstm_windows.npz",
        X_train=X_sumo_n[:s_tr],
        y_train=Y_sumo_n[:s_tr],
        y_train_raw=Y_sumo[:s_tr],
        X_val=X_sumo_n[s_tr:s_va],
        y_val=Y_sumo_n[s_tr:s_va],
        y_val_raw=Y_sumo[s_tr:s_va],
        X_test=X_sumo_n[s_va:],
        y_test=Y_sumo_n[s_va:],
        y_test_raw=Y_sumo[s_va:],
        x_mean=sx_mu,
        x_std=sx_sd,
        y_mean=sy_mu,
        y_std=sy_sd,
        horizons_sec=np.array([5, 15, 30], dtype=np.int32),
    )
    with open(METADATA_DIR / "sumo_lstm_scaler.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "input_features": feat_cols,
                "target_features": tgt_cols,
                "horizons_sec": [5, 15, 30],
                "x_mean": [round(float(v), 4) for v in sx_mu.reshape(-1)],
                "x_std": [round(float(v), 4) for v in sx_sd.reshape(-1)],
                "y_mean": [round(float(v), 4) for v in sy_mu.reshape(-1)],
                "y_std": [round(float(v), 4) for v in sy_sd.reshape(-1)],
                "splits": {"train": s_tr, "val": s_va - s_tr, "test": n_s - s_va},
            },
            f,
            indent=2,
        )

    # Save 5-node SUMO intersection GNN snapshots
    gx = np.array(gnn_x_list, dtype=np.float32)
    gy = np.array(gnn_y_list, dtype=np.float32)
    ng = len(gx)
    g_tr = int(ng * 0.70)
    g_va = int(ng * 0.85)
    norm_adj_5 = build_sumo_normalized_adjacency().numpy()
    adj_5 = np.eye(5, dtype=np.float32)
    for i in (1, 2, 3, 4):
        adj_5[0, i] = adj_5[i, 0] = 1.0
    adj_5[1, 2] = adj_5[2, 1] = 0.35
    adj_5[3, 4] = adj_5[4, 3] = 0.35

    np.savez(
        PROCESSED_DIR / "sumo_gnn_snapshots.npz",
        X_train=gx[:g_tr],
        y_train=gy[:g_tr],
        X_val=gx[g_tr:g_va],
        y_val=gy[g_tr:g_va],
        X_test=gx[g_va:],
        y_test=gy[g_va:],
        adj=adj_5,
        norm_adj=norm_adj_5,
        node_order=np.array(SUMO_NODE_ORDER),
    )
    with open(METADATA_DIR / "sumo_gnn_graph.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "node_order": SUMO_NODE_ORDER,
                "node_feature_names": [
                    "veh_count_norm",
                    "queue_norm",
                    "avg_speed_norm",
                    "avg_wait_norm",
                    "green_signal_flag",
                ],
                "target_names": ["next_N_queue_norm", "next_S_queue_norm", "next_E_queue_norm", "next_W_queue_norm"],
                "adjacency": adj_5.tolist(),
                "splits": {"train": g_tr, "val": g_va - g_tr, "test": ng - g_va},
            },
            f,
            indent=2,
        )

    # Save explicit separate SUMO telemetry schema
    with open(METADATA_DIR / "sumo_telemetry_schema.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "schema_name": "NexusTwin_SUMO_TraCI_Intersection_Telemetry_v1",
                "separation_guarantee": "Strictly separated from PEMS-BAY highway speed sensors; collected exclusively from Eclipse SUMO 1.27.1 via TraCI.",
                "intersection_telemetry_columns": list(int_df.columns),
                "vehicle_trajectory_columns": list(veh_df.columns),
                "vehicle_row_count": int(len(veh_df)),
                "unique_vehicle_ids": int(veh_df["vehicle_id"].nunique()),
                "intersection_row_count": int(len(int_df)),
            },
            f,
            indent=2,
        )

    return {
        "vehicle_trajectories_shape": list(veh_df.shape),
        "unique_vehicles": int(veh_df["vehicle_id"].nunique()),
        "intersection_telemetry_shape": list(int_df.shape),
        "sumo_lstm_windows": {"X_train": list(X_sumo_n[:s_tr].shape), "X_val": list(X_sumo_n[s_tr:s_va].shape), "X_test": list(X_sumo_n[s_va:].shape)},
        "sumo_gnn_snapshots": {"X_train": list(gx[:g_tr].shape), "X_val": list(gx[g_tr:g_va].shape), "X_test": list(gx[g_va:].shape)},
    }


def generate_phase3_visualizations() -> None:
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.5})
    meta = pd.read_csv(METADATA_DIR / "pems_bay_sensors_aligned.csv")
    gnn_data = np.load(PROCESSED_DIR / "pems_bay_gnn_graph_325.npz")
    adj = gnn_data["adj_spatial"]

    # Plot 1: PEMS-BAY 325-Sensor Spatial Graph Map
    fig, ax = plt.subplots(figsize=(8.2, 6.4))
    lons = meta["Longitude"].values
    lats = meta["Latitude"].values
    # Draw strong spatial edges (adj > 0.45)
    for i in range(len(meta)):
        nbrs = np.where(adj[i] > 0.45)[0]
        for j in nbrs:
            if j > i:
                ax.plot([lons[i], lons[j]], [lats[i], lats[j]], color="#94a3b8", linewidth=0.45, alpha=0.35, zorder=1)
    scatter = ax.scatter(lons, lats, c=meta["train_mean_mph"].values, cmap="viridis", s=26, edgecolor="#0f172a", linewidth=0.35, zorder=2)
    cbar = fig.colorbar(scatter, ax=ax, shrink=0.82)
    cbar.set_label("Train-Split Mean Speed (mph)")
    ax.set_xlabel("Longitude (°)")
    ax.set_ylabel("Latitude (°)")
    ax.set_title("PEMS-BAY Verified 325-Sensor Spatial Graph (Aligned to Column Order)")
    ax.grid(True, linestyle="--", alpha=0.35)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "phase3_pems_bay_spatial_graph.png", dpi=200)
    fig.savefig(PLOTS_DIR / "phase3_pems_bay_spatial_graph.svg", format="svg")
    plt.close(fig)

    # Plot 2: Chronological Splits & Weather Regimes
    tr = np.load(PROCESSED_DIR / "pems_bay_train_norm.npy")[:, 0]
    va = np.load(PROCESSED_DIR / "pems_bay_val_norm.npy")[:, 0]
    te = np.load(PROCESSED_DIR / "pems_bay_test_norm.npy")[:, 0]
    sumo_df = pd.read_csv(PROCESSED_DIR / "sumo_intersection_telemetry.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.4))
    # Downsample every 24 steps (2 hours) for clean visualization
    step = 24
    idx_tr = np.arange(0, len(tr), step)
    idx_va = np.arange(len(tr), len(tr) + len(va), step)
    idx_te = np.arange(len(tr) + len(va), len(tr) + len(va) + len(te), step)
    ax1.plot(idx_tr, tr[::step], label="Train (70%)", color="#1d4ed8", linewidth=0.8)
    ax1.plot(idx_va, va[::step], label="Val (15%)", color="#d97706", linewidth=0.8)
    ax1.plot(idx_te, te[::step], label="Test (15%)", color="#059669", linewidth=0.8)
    ax1.set_xlabel("5-Min Timestep Index (Chronological)")
    ax1.set_ylabel("Normalized Speed (Sensor 400001)")
    ax1.set_title("PEMS-BAY Strict Chronological 70 / 15 / 15 Split")
    ax1.legend(fontsize=8.5)
    ax1.grid(True, linestyle="--", alpha=0.35)

    weather_order = ["clear", "rain", "fog"]
    spd_groups = [sumo_df[sumo_df["weather"] == w]["avg_speed_kmh"].values for w in weather_order]
    ax2.boxplot(spd_groups, tick_labels=["Clear", "Rain", "Fog"], patch_artist=True,
                boxprops=dict(facecolor="#dbeafe", color="#1e40af"),
                medianprops=dict(color="#dc2626", linewidth=1.8))
    ax2.set_ylabel("SUMO Mean Speed (km/h)")
    ax2.set_title("TraCI SUMO Intersection Speed Distribution by Weather")
    ax2.grid(axis="y", linestyle="--", alpha=0.35)

    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "phase3_data_distributions_and_splits.png", dpi=200)
    fig.savefig(PLOTS_DIR / "phase3_data_distributions_and_splits.svg", format="svg")
    plt.close(fig)


def main() -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    METADATA_DIR.mkdir(parents=True, exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    print("[1/4] Preprocessing PEMS-BAY (325 sensors + spatial graph + LSTM windows)...", flush=True)
    pems_info = preprocess_pems_bay_all()
    print("[2/4] Preprocessing Microscopic Dataset B + Weather Dataset C...", flush=True)
    micro_info = preprocess_microscopic_and_weather()
    print("[3/4] Collecting & Preprocessing Native SUMO TraCI Telemetry...", flush=True)
    sumo_info = collect_and_preprocess_sumo_telemetry(seed=42)
    print("[4/4] Generating Phase 3 Data Visualizations...", flush=True)
    generate_phase3_visualizations()

    summary = {
        "pems_bay": pems_info,
        "microscopic_weather": micro_info,
        "sumo_traci": sumo_info,
    }
    with open(METADATA_DIR / "phase3_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print("Phase 3 preprocessing complete -> data/processed/ & data/metadata/", flush=True)


if __name__ == "__main__":
    main()
