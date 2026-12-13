"""Phase 6 verification tests for Spatial Graphs, GNN vs Non-GNN Models, Sensitivity & Inference."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import pytest
import torch
from fastapi.testclient import TestClient

from backend.main import app, service
from backend.sumo_controller import SUMOTraCIController
from models.gnn_encoder import (
    SUMO_NODE_ORDER,
    HighwayGNNInferenceService,
    IntersectionGNNInferenceService,
    SUMOIntersectionGNNEncoder,
    build_sumo_edge_index,
    build_sumo_edge_weights,
    build_sumo_normalized_adjacency,
    load_trained_sumo_gnn,
)


def test_graph_topologies_dimensions_and_ordering() -> None:
    # 1. SUMO 5-node intersection graph
    assert SUMO_NODE_ORDER == ["J0", "N_in", "S_in", "E_in", "W_in"]
    norm_adj = build_sumo_normalized_adjacency()
    edge_index = build_sumo_edge_index()
    edge_weights = build_sumo_edge_weights()
    assert norm_adj.shape == (5, 5)
    assert torch.allclose(norm_adj, norm_adj.T, atol=1e-6)
    assert edge_index.shape == (2, 12)
    assert edge_weights.shape == (12,)

    # PyG weighted forward agrees cleanly with explicit norm_adj
    model = SUMOIntersectionGNNEncoder()
    model.eval()
    x = torch.rand(5, 5)
    with torch.no_grad():
        emb_pyg = model.encode_nodes(x)
        h_manual = torch.nn.functional.leaky_relu(norm_adj @ model.conv1.lin(x) + model.conv1.bias, 0.05)
        emb_manual = torch.nn.functional.leaky_relu(norm_adj @ model.conv2.lin(h_manual) + model.conv2.bias, 0.05)
    assert torch.allclose(emb_pyg, emb_manual, atol=1e-5)

    # 2. PEMS-BAY 325-sensor graph aligned with sensor metadata
    meta_df = pd.read_csv(ROOT / "data" / "metadata" / "pems_bay_sensors_aligned.csv")
    g325 = np.load(ROOT / "data" / "processed" / "pems_bay_gnn_graph_325.npz")
    assert g325["adj_spatial"].shape == (325, 325)
    assert g325["norm_adj"].shape == (325, 325)
    assert np.allclose(g325["norm_adj"], g325["norm_adj"].T, atol=1e-6)
    assert meta_df["sensor_id"].astype(int).tolist() == g325["sensor_ids"].astype(int).tolist()


def test_gnn_vs_non_gnn_validation_and_artifacts() -> None:
    sumo_rep = json.loads((ROOT / "results" / "sumo_gnn_validation.json").read_text(encoding="utf-8"))
    assert sumo_rep["trained"] is True
    assert sumo_rep["trained_test_rmse"] < sumo_rep["untrained_test_rmse"]
    assert set(sumo_rep["comparison_test_metrics"].keys()) == {
        "untrained_gnn",
        "persistence",
        "non_gnn_mlp",
        "trained_gcn",
    }

    p6_rep = json.loads((ROOT / "results" / "phase6_gnn_experiments.json").read_text(encoding="utf-8"))
    assert p6_rep["topology_audit"]["graphs_strictly_separated"] is True
    assert "highway_spatial_gcn" in p6_rep["pems_bay_spatial_evaluation"]
    assert "highway_non_gnn_mlp" in p6_rep["pems_bay_spatial_evaluation"]
    for fig in p6_rep["plot_files"].values():
        assert (ROOT / fig["png"]).is_file()
        assert (ROOT / fig["svg"]).is_file()


def test_node_embeddings_change_with_traffic_conditions() -> None:
    model, _ = load_trained_sumo_gnn(
        str(ROOT / "models" / "checkpoints" / "sumo_gnn_encoder.pt"),
        require_trained=True,
    )
    free_flow = torch.tensor(
        [
            [0.10, 0.00, 0.96, 0.00, 1.0],
            [0.10, 0.00, 0.96, 0.00, 1.0],
            [0.10, 0.00, 0.96, 0.00, 1.0],
            [0.10, 0.00, 0.95, 0.00, 0.0],
            [0.10, 0.00, 0.95, 0.00, 0.0],
        ],
        dtype=torch.float32,
    )
    ns_congested = torch.tensor(
        [
            [0.75, 0.72, 0.22, 0.60, 0.0],
            [0.92, 0.90, 0.10, 0.85, 0.0],
            [0.88, 0.84, 0.14, 0.78, 0.0],
            [0.18, 0.04, 0.90, 0.02, 1.0],
            [0.18, 0.04, 0.90, 0.02, 1.0],
        ],
        dtype=torch.float32,
    )
    ew_congested = torch.tensor(
        [
            [0.75, 0.72, 0.22, 0.60, 1.0],
            [0.18, 0.04, 0.90, 0.02, 1.0],
            [0.18, 0.04, 0.90, 0.02, 1.0],
            [0.92, 0.90, 0.10, 0.85, 0.0],
            [0.88, 0.84, 0.14, 0.78, 0.0],
        ],
        dtype=torch.float32,
    )

    with torch.no_grad():
        emb_ff, sv_ff, q_ff = model(free_flow)
        emb_ns, sv_ns, q_ns = model(ns_congested)
        emb_ew, sv_ew, q_ew = model(ew_congested)

    assert float(torch.norm(emb_ns - emb_ff)) > 0.1
    assert float(torch.norm(emb_ns - emb_ew)) > 0.1
    assert float(torch.norm(sv_ns - sv_ff)) > 0.05
    # N/S congestion predicts higher N/S queue than E/W queue; E/W congestion predicts higher E/W queue
    assert float(q_ns[0] + q_ns[1]) > float(q_ns[2] + q_ns[3])
    assert float(q_ew[2] + q_ew[3]) > float(q_ew[0] + q_ew[1])


def test_topology_guarded_inference_and_controller_graph() -> None:
    ctrl = SUMOTraCIController(seed=42, require_trained_gnn=True)
    x_ctrl = ctrl.build_graph_node_features(
        {
            "N": {"count": 4, "queue": 2, "avg_speed": 7.0, "avg_wait": 10.0},
            "S": {"count": 3, "queue": 1, "avg_speed": 8.0, "avg_wait": 7.0},
            "E": {"count": 5, "queue": 3, "avg_speed": 5.0, "avg_wait": 15.0},
            "W": {"count": 4, "queue": 2, "avg_speed": 6.0, "avg_wait": 12.0},
        }
    )
    assert x_ctrl.shape == (5, 5)
    emb, sv, nq = ctrl.infer_gnn_embeddings(x_ctrl)
    assert len(emb) == 5 and len(emb[0]) == 8 and len(sv) == 4 and len(nq) == 4

    int_svc = IntersectionGNNInferenceService()
    hw_svc = HighwayGNNInferenceService()
    with pytest.raises(ValueError):
        int_svc.predict(np.zeros((16, 5), dtype=np.float32))
    with pytest.raises(ValueError):
        hw_svc.predict_from_window(x_ctrl)

    try:
        with TestClient(app) as client:
            r_int = client.post("/api/gnn/intersection", json={"nodeFeatures": x_ctrl.tolist()})
            assert r_int.status_code == 200
            assert r_int.json()["nodeOrder"] == SUMO_NODE_ORDER

            r_bad = client.post("/api/gnn/intersection", json={"nodeFeatures": [[0.1] * 5] * 16})
            assert r_bad.status_code == 422

            r_hw = client.post("/api/gnn/highway", json={"history": [[62.0] * 16] * 12})
            assert r_hw.status_code == 200
            assert r_hw.json()["numSensors"] == 16
    finally:
        service.controller.stop()
