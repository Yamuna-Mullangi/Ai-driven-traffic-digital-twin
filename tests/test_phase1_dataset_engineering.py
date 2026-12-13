"""Phase 1 Verification Tests: Data Leakage, Missing Values, Timestamps, Graph & Loaders."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.external_dataset_loaders import load_era5, load_metr_la, load_ngsim

PROCESSED = ROOT / "data" / "processed"
MANIFESTS = ROOT / "data" / "manifests"
QUALITY = ROOT / "experiments" / "dataset_quality"


def test_phase1_validation_reports_and_manifests() -> None:
    val_json = QUALITY / "dataset_validation_report.json"
    assert val_json.is_file(), "Missing dataset_validation_report.json"
    assert (QUALITY / "DATASET_VALIDATION_REPORT.md").is_file()
    assert (MANIFESTS / "dataset_inventory_manifest.json").is_file()

    rep = json.loads(val_json.read_text(encoding="utf-8"))
    by_file = {d["file"]: d for d in rep["datasets"]}

    assert by_file["data/PEMS-BAY.csv"]["rows"] == 52116
    assert by_file["data/PEMS-BAY.csv"]["columns"] == 326
    assert by_file["data/PEMS-BAY.csv"]["duplicate_rows"] == 0

    meta_entry = by_file["data/PEMS-BAY-META.csv"]
    assert meta_entry["rows"] == 325
    assert meta_entry["columns"] == 18
    assert meta_entry["per_column"]["City"]["missing_count"] == 27

    assert by_file["data/dataset_b_microscopic_trajectories.csv"]["rows"] == 260
    assert by_file["data/dataset_c_weather_aligned.csv"]["rows"] == 260


def test_phase1_no_data_leakage_and_70_10_20_splits() -> None:
    pems = np.load(PROCESSED / "phase1_pems_bay_splits.npz")
    X_tr = pems["X_train_norm"]
    X_va = pems["X_val_norm"]
    X_te = pems["X_test_norm"]
    assert X_tr.shape == (36481, 325)
    assert X_va.shape == (5212, 325)
    assert X_te.shape == (10423, 325)
    assert len(X_tr) + len(X_va) + len(X_te) == 52116

    # No NaN or Inf
    for arr in (X_tr, X_va, X_te, pems["X_train_raw"], pems["X_val_raw"], pems["X_test_raw"]):
        assert np.isfinite(arr).all()

    # Chronological ordering strictly preserved across split boundaries
    ts_tr = pd.to_datetime(pems["ts_train"])
    ts_va = pd.to_datetime(pems["ts_val"])
    ts_te = pd.to_datetime(pems["ts_test"])
    assert ts_tr.is_monotonic_increasing
    assert ts_va.is_monotonic_increasing
    assert ts_te.is_monotonic_increasing
    assert ts_tr[-1] < ts_va[0]
    assert ts_va[-1] < ts_te[0]

    # Scaler strictly fit on 70% training split ONLY (not global dataset)
    computed_tr_mean = pems["X_train_raw"].mean(axis=0, keepdims=True)
    computed_tr_std = pems["X_train_raw"].std(axis=0, keepdims=True)
    assert np.allclose(pems["train_mean"], computed_tr_mean, atol=1e-4)
    assert np.allclose(pems["train_std"], computed_tr_std, atol=1e-4)
    assert abs(float(X_tr.mean())) < 1e-4
    assert abs(float(X_tr.std()) - 1.0) < 1e-3

    # Sliding windows never cross split boundaries
    win = np.load(PROCESSED / "phase1_pems_bay_windows.npz")
    seq_len, max_h = 12, 12
    assert win["X_train"].shape == (len(X_tr) - seq_len - max_h + 1, seq_len, 16)
    assert win["X_val"].shape == (len(X_va) - seq_len - max_h + 1, seq_len, 16)
    assert win["X_test"].shape == (len(X_te) - seq_len - max_h + 1, seq_len, 16)
    assert np.allclose(win["y_train_raw"][-1, :, -1], pems["X_train_raw"][-1, :16], atol=1e-4)

    # Microscopic + Weather 70/10/20 splits & zero missing/leakage
    mw = np.load(PROCESSED / "phase1_microscopic_weather_splits.npz")
    assert mw["X_train"].shape[0] == 182
    assert mw["X_val"].shape[0] == 26
    assert mw["X_test"].shape[0] == 52
    assert mw["sim_time_train"][-1] < mw["sim_time_val"][0]
    assert mw["sim_time_val"][-1] < mw["sim_time_test"][0]
    assert np.isfinite(mw["X_train"]).all() and np.isfinite(mw["X_val"]).all() and np.isfinite(mw["X_test"]).all()


def test_phase1_sensor_graph_dimensions_and_validity() -> None:
    g = np.load(PROCESSED / "phase1_pems_bay_sensor_graph.npz")
    manifest = json.loads((MANIFESTS / "pems_bay_graph_manifest.json").read_text(encoding="utf-8"))
    conn = json.loads((QUALITY / "pems_bay_graph_connectivity.json").read_text(encoding="utf-8"))

    assert manifest["coordinates_fabricated"] is False
    assert manifest["coordinates_missing"] == 0
    assert conn["num_nodes"] == 325

    dist = g["dist_km"]
    adj_b = g["adj_binary"]
    adj_w = g["adj_weighted"]
    norm_adj = g["norm_adj"]

    for mat in (dist, adj_b, adj_w, norm_adj):
        assert mat.shape == (325, 325)
        assert np.isfinite(mat).all()
        assert np.allclose(mat, mat.T, atol=1e-5)

    assert np.allclose(np.diag(dist), 0.0)
    assert (dist >= 0.0).all()
    assert ((adj_w >= 0.0) & (adj_w <= 1.0)).all()

    header_ids = [int(c) for c in pd.read_csv(ROOT / "data" / "PEMS-BAY.csv", nrows=0).columns.tolist()[1:]]
    assert g["sensor_ids"].tolist() == header_ids


def test_phase1_external_loaders_unit_isolation(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_metr_la(tmp_path / "missing_metr_la.h5")
    with pytest.raises(FileNotFoundError):
        load_ngsim(tmp_path / "missing_ngsim.csv")
    with pytest.raises(FileNotFoundError):
        load_era5(tmp_path / "missing_era5.csv")

    # Verify schema + unit preservation on valid fixture files
    metr_csv = tmp_path / "metr.csv"
    pd.DataFrame(
        {"773869": [64.2, 63.1], "767541": [60.5, 61.0]},
        index=["2012-03-01 00:00:00", "2012-03-01 00:05:00"],
    ).to_csv(metr_csv)
    m_res = load_metr_la(metr_csv)
    assert m_res["spec"]["native_units"]["speed"] == "mph"
    assert m_res["spec"]["sampling_interval_sec"] == 300.0
    assert m_res["num_sensors"] == 2

    ngsim_csv = tmp_path / "ngsim.csv"
    pd.DataFrame(
        {
            "Vehicle_ID": [1, 1],
            "Frame_ID": [2, 1],
            "Total_Frames": [100, 100],
            "Global_Time": [1118846980200, 1118846980100],
            "Local_X": [16.5, 16.4],
            "Local_Y": [40.2, 35.1],
            "v_Vel": [51.0, 50.0],
            "v_Acc": [0.0, 1.0],
            "Lane_ID": [2, 2],
        }
    ).to_csv(ngsim_csv, index=False)
    n_res = load_ngsim(ngsim_csv)
    assert n_res["spec"]["native_units"]["v_Vel"] == "ft/s"
    assert n_res["spec"]["sampling_frequency_hz"] == 10.0
    assert n_res["dataframe"]["Frame_ID"].tolist() == [1, 2]

    era5_csv = tmp_path / "era5.csv"
    pd.DataFrame(
        {
            "time": ["2024-01-01 01:00:00", "2024-01-01 00:00:00"],
            "t2m": [288.2, 287.9],
            "tp": [0.002, 0.0],
            "u10": [2.1, 1.9],
            "v10": [-0.8, -0.5],
        }
    ).to_csv(era5_csv, index=False)
    e_res = load_era5(era5_csv)
    assert e_res["spec"]["native_units"]["t2m"] == "Kelvin (K)"
    assert e_res["spec"]["sampling_interval_sec"] == 3600.0
    assert e_res["dataframe"]["time"].is_monotonic_increasing
