"""Phase 3 GNN & Spatio-Temporal LSTM+GCN Verification Tests (Task 7)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.gnn_encoder import (
    Phase3CorridorGNNInferenceService,
    Phase3SpatialGCN,
    Phase3SpatioTemporalLSTMGCN,
    build_corridor_node_features,
)

PROCESSED = ROOT / "data" / "processed"
MANIFESTS = ROOT / "data" / "manifests"
QUALITY = ROOT / "experiments" / "dataset_quality"
CKPTS = ROOT / "models" / "checkpoints"
RESULTS = ROOT / "results"


def test_phase3_graph_dimensions_and_sensor_mapping() -> None:
    g16 = np.load(PROCESSED / "phase3_corridor_graph_16.npz")
    win = np.load(PROCESSED / "phase1_pems_bay_windows.npz")
    manifest = json.loads((MANIFESTS / "phase3_corridor_graph_manifest.json").read_text(encoding="utf-8"))
    val_rep = json.loads((QUALITY / "phase3_gnn_graph_validation.json").read_text(encoding="utf-8"))

    assert val_rep["num_nodes"] == 16
    assert g16["adj_weighted"].shape == (16, 16)
    assert g16["norm_adj"].shape == (16, 16)
    assert g16["dist_km"].shape == (16, 16)
    assert g16["edge_index"].shape[0] == 2
    assert g16["edge_weight"].shape[0] == g16["edge_index"].shape[1]
    assert int(g16["edge_index"].min()) >= 0 and int(g16["edge_index"].max()) < 16

    # Node IDs map 1:1 with preprocessed PEMS-BAY windows
    assert g16["sensor_ids"].tolist() == win["sensor_ids"].tolist()
    assert manifest["sensor_ids"] == win["sensor_ids"].tolist()
    for idx, sid in enumerate(win["sensor_ids"].tolist()):
        assert manifest["sensor_to_node_index"][str(sid)] == idx


def test_phase3_train_and_inference_use_identical_graph_and_shapes() -> None:
    g16 = np.load(PROCESSED / "phase3_corridor_graph_16.npz")
    disk_ei = torch.tensor(g16["edge_index"], dtype=torch.long)
    disk_ew = torch.tensor(g16["edge_weight"], dtype=torch.float32)
    disk_norm = torch.tensor(g16["norm_adj"], dtype=torch.float32)

    for model_name, ckpt_file in [
        ("gcn", CKPTS / "pems_bay_phase3_gcn.pt"),
        ("lstm_gcn", CKPTS / "pems_bay_phase3_lstm_gcn.pt"),
    ]:
        svc = Phase3CorridorGNNInferenceService(str(ckpt_file))
        assert svc.model_type == model_name
        assert torch.equal(svc.edge_index, disk_ei)
        assert torch.allclose(svc.edge_weight, disk_ew, atol=1e-6)
        assert torch.allclose(svc.norm_adj, disk_norm, atol=1e-6)

        res = svc.predict_from_history(np.full((12, 16), 63.0, dtype=np.float32))
        assert res["numSensors"] == 16
        assert res["horizonsMin"] == [5, 15, 30, 60]
        assert len(res["predictionsMph"]) == 16
        assert len(res["predictionsMph"][0]) == 4
        with pytest.raises(ValueError):
            svc.predict_from_history(np.zeros((10, 16), dtype=np.float32))

    # Verify PyG GCNConv unbatched 2D matches batched 3D propagation identically
    m_gcn = Phase3SpatialGCN(edge_index=disk_ei, edge_weight=disk_ew)
    m_gcn.eval()
    x2 = torch.randn(16, 4)
    with torch.no_grad():
        o2 = m_gcn(x2)
        o3 = m_gcn(x2.unsqueeze(0)).squeeze(0)
    assert o2.shape == (16, 4)
    assert torch.allclose(o2, o3, atol=1e-5)

    m_lg = Phase3SpatioTemporalLSTMGCN(edge_index=disk_ei, edge_weight=disk_ew)
    m_lg.eval()
    with torch.no_grad():
        assert m_lg(torch.randn(2, 12, 16)).shape == (2, 16, 4)


def test_phase3_no_future_leakage_and_evaluation_artifacts() -> None:
    # Causal node features depend ONLY on past window X and never on targets
    x_past = np.random.randn(4, 12, 16).astype(np.float32)
    f1 = build_corridor_node_features(x_past)
    x_past_alt_start = x_past.copy()
    x_past_alt_start[:, 0, :] += 50.0  # earliest step does not affect last-6-step stats
    f2 = build_corridor_node_features(x_past_alt_start)
    assert np.allclose(f1, f2, atol=1e-6)

    eval_rep = json.loads((RESULTS / "phase3_gnn_evaluation.json").read_text(encoding="utf-8"))
    assert len(eval_rep["test_metrics_mph"]) == 4
    for row in eval_rep["test_metrics_mph"]:
        for key in ("persistence", "lstm", "gcn", "lstm_gcn"):
            assert {"mae", "rmse", "mape", "r2"}.issubset(row[key].keys())
            assert row[key]["mae"] > 0.0

    for stem in ("phase3_gnn_loss_curves", "phase3_gnn_horizon_comparison"):
        assert (ROOT / "plots" / f"{stem}.png").is_file()
        assert (ROOT / "plots" / f"{stem}.svg").is_file()
