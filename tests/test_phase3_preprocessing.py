"""Phase 3 verification tests for preprocessed splits, scalers, GNN graphs, and SUMO schema."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

PROCESSED = ROOT / "data" / "processed"
METADATA = ROOT / "data" / "metadata"


def test_raw_datasets_preserved() -> None:
    for fname in (
        "PEMS-BAY.csv",
        "PEMS-BAY-META.csv",
        "dataset_b_microscopic_trajectories.csv",
        "dataset_c_weather_aligned.csv",
    ):
        assert (ROOT / "data" / fname).is_file(), f"Original raw dataset missing: {fname}"


def test_pems_bay_processed_alignment_and_no_leakage() -> None:
    tr = np.load(PROCESSED / "pems_bay_train_norm.npy")
    va = np.load(PROCESSED / "pems_bay_val_norm.npy")
    te = np.load(PROCESSED / "pems_bay_test_norm.npy")
    assert tr.shape == (36481, 325)
    assert va.shape == (7817, 325)
    assert te.shape == (7818, 325)
    assert np.isfinite(tr).all() and np.isfinite(va).all() and np.isfinite(te).all()

    # Train split normalized with train-only scaler must have ~0 mean and ~1 std
    assert abs(float(tr.mean())) < 1e-3
    assert abs(float(tr.std()) - 1.0) < 1e-2

    # Sensor metadata alignment strictly matches PEMS-BAY.csv column order
    header_cols = pd.read_csv(ROOT / "data" / "PEMS-BAY.csv", nrows=0).columns.tolist()[1:]
    meta_aligned = pd.read_csv(METADATA / "pems_bay_sensors_aligned.csv")
    assert [int(c) for c in header_cols] == meta_aligned["sensor_id"].astype(int).tolist()

    # Spatial 325x325 GNN graph aligned
    gnn = np.load(PROCESSED / "pems_bay_gnn_graph_325.npz")
    assert gnn["adj_spatial"].shape == (325, 325)
    assert gnn["norm_adj"].shape == (325, 325)
    assert gnn["node_static_features"].shape == (325, 5)
    assert gnn["sensor_ids"].tolist() == meta_aligned["sensor_id"].astype(int).tolist()

    # LSTM sliding windows
    lstm_w = np.load(PROCESSED / "pems_bay_lstm_windows.npz")
    assert lstm_w["X_train"].shape[1:] == (12, 16)
    assert lstm_w["y_train"].shape[1:] == (16, 4)
    assert lstm_w["X_train"].shape[0] + lstm_w["X_val"].shape[0] + lstm_w["X_test"].shape[0] <= 52116


def test_microscopic_weather_and_sumo_processed_artifacts() -> None:
    mw = pd.read_csv(PROCESSED / "microscopic_weather_merged.csv")
    assert len(mw) == 260
    assert not mw.isna().any().any()

    mw_splits = np.load(PROCESSED / "microscopic_weather_splits.npz")
    assert mw_splits["X_train"].shape[0] + mw_splits["X_val"].shape[0] + mw_splits["X_test"].shape[0] == 260
    # Strict chronological ordering across splits
    assert mw_splits["sim_time_train"][-1] < mw_splits["sim_time_val"][0]
    assert mw_splits["sim_time_val"][-1] < mw_splits["sim_time_test"][0]

    veh_df = pd.read_csv(PROCESSED / "sumo_vehicle_trajectories.csv")
    int_df = pd.read_csv(PROCESSED / "sumo_intersection_telemetry.csv")
    assert len(veh_df) > 1000
    assert len(int_df) > 150
    assert "vehicle_id" in veh_df.columns and "sim_time_s" in veh_df.columns
    assert not veh_df.isna().any().any()
    assert not int_df.isna().any().any()

    sumo_gnn = np.load(PROCESSED / "sumo_gnn_snapshots.npz")
    assert sumo_gnn["X_train"].shape[1:] == (5, 5)
    assert sumo_gnn["norm_adj"].shape == (5, 5)

    sumo_lstm = np.load(PROCESSED / "sumo_lstm_windows.npz")
    assert sumo_lstm["X_train"].shape[1:] == (6, 7)
    assert sumo_lstm["y_train"].shape[1:] == (3, 4)

    schema = json.loads((METADATA / "sumo_telemetry_schema.json").read_text(encoding="utf-8"))
    assert "PEMS-BAY" in schema["separation_guarantee"]
