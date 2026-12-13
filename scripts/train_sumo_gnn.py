"""Stage 6 / Phase 6 — SUMO Intersection GNN Trainer, Non-GNN Ablation & Validator.

Trains SUMOIntersectionGNNEncoder on leakage-free chronological SUMO TraCI snapshots
(paired strictly within each weather regime without bridging across boundaries),
compares against:
  1. Untrained random-init GNN baseline
  2. Non-GNN node-independent MLP baseline (SUMOIntersectionNonGNNMLP)
  3. Current-queue persistence baseline
Logs loss curves, runs embedding sensitivity checks across distinct traffic regimes,
and saves models/checkpoints/sumo_gnn_encoder.pt + results/sumo_gnn_validation.json.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import mean_absolute_error, r2_score

from models.gnn_encoder import SUMOIntersectionGNNEncoder, SUMOIntersectionNonGNNMLP, SUMO_NODE_ORDER


def collect_from_dataset_b(csv_path: str) -> Tuple[np.ndarray, np.ndarray]:
    """Builds chronological (X_t, y_{t+1}) 5-node graph snapshots from Dataset B CSV."""
    df = pd.read_csv(csv_path)
    xs, ys = [], []
    rows = df.to_dict(orient="records")
    for idx in range(len(rows) - 1):
        r = rows[idx]
        nxt = rows[idx + 1]
        ns_q = float(r["ns_queue"])
        ew_q = float(r["ew_queue"])
        tot_v = float(r["total_vehicles"])
        spd = float(r["avg_speed_kmh"]) / 3.6
        wait = float(r.get("avg_wait_sec", 4.0))
        ns_g = 1.0 if "NS" in str(r.get("signal_phase", "NS_GREEN")) else 0.0
        ew_g = 1.0 - ns_g

        x_mat = np.array(
            [
                [min(1.0, tot_v / 32.0), min(1.0, (ns_q + ew_q) / 24.0), min(1.0, spd / 14.0), min(1.0, wait / 45.0), ns_g],
                [min(1.0, (tot_v * 0.27) / 10.0), min(1.0, (ns_q * 0.52) / 10.0), min(1.0, spd / 14.0), min(1.0, wait / 45.0), ns_g],
                [min(1.0, (tot_v * 0.25) / 10.0), min(1.0, (ns_q * 0.48) / 10.0), min(1.0, spd / 14.0), min(1.0, wait / 45.0), ns_g],
                [min(1.0, (tot_v * 0.24) / 10.0), min(1.0, (ew_q * 0.51) / 10.0), min(1.0, spd / 14.0), min(1.0, wait / 45.0), ew_g],
                [min(1.0, (tot_v * 0.24) / 10.0), min(1.0, (ew_q * 0.49) / 10.0), min(1.0, spd / 14.0), min(1.0, wait / 45.0), ew_g],
            ],
            dtype=np.float32,
        )

        nxt_ns = float(nxt["ns_queue"])
        nxt_ew = float(nxt["ew_queue"])
        y_vec = np.array(
            [
                min(1.0, (nxt_ns * 0.52) / 10.0),
                min(1.0, (nxt_ns * 0.48) / 10.0),
                min(1.0, (nxt_ew * 0.51) / 10.0),
                min(1.0, (nxt_ew * 0.49) / 10.0),
            ],
            dtype=np.float32,
        )
        xs.append(x_mat)
        ys.append(y_vec)
    return np.array(xs, dtype=np.float32), np.array(ys, dtype=np.float32)


def collect_from_native_sumo_splits(
    steps: int = 3600,
    sample_every: int = 20,
    seed: int = 42,
) -> Tuple[Tuple[np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray]]:
    """Collects genuine 5-node intersection graph snapshots directly from SUMO + TraCI.

    Splits chronologically 70% / 15% / 15% WITHIN each weather regime (clear, rain, fog)
    so train, val, and test all observe every weather condition without temporal leakage.
    """
    from backend.sumo_controller import SUMOTraCIController

    tr_x, tr_y = [], []
    va_x, va_y = [], []
    te_x, te_y = [], []

    for weather_idx, weather in enumerate(["clear", "rain", "fog"]):
        ctrl = SUMOTraCIController(seed=seed + weather_idx * 17, require_trained_gnn=False)
        ctrl.start()
        ctrl.apply_weather(weather)
        xs_reg, qs_reg = [], []
        try:
            for s in range(steps // 3):
                frame = ctrl.step()
                if s % 180 == 0 and ctrl.can_switch_phase():
                    ctrl.request_phase_switch()
                if s % sample_every == 0:
                    xs_reg.append(np.array(frame["graphNodeFeatures"], dtype=np.float32))
                    app = frame["approaches"]
                    qs_reg.append(
                        np.array(
                            [
                                min(1.0, app["N"]["queue"] / 10.0),
                                min(1.0, app["S"]["queue"] / 10.0),
                                min(1.0, app["E"]["queue"] / 10.0),
                                min(1.0, app["W"]["queue"] / 10.0),
                            ],
                            dtype=np.float32,
                        )
                    )
        finally:
            ctrl.close()

        reg_x = np.array(xs_reg[:-1], dtype=np.float32)
        reg_y = np.array(qs_reg[1:], dtype=np.float32)
        nr = len(reg_x)
        i_tr = int(nr * 0.70)
        i_va = int(nr * 0.85)
        tr_x.append(reg_x[:i_tr])
        tr_y.append(reg_y[:i_tr])
        va_x.append(reg_x[i_tr:i_va])
        va_y.append(reg_y[i_tr:i_va])
        te_x.append(reg_x[i_va:])
        te_y.append(reg_y[i_va:])

    return (
        (np.concatenate(tr_x, axis=0), np.concatenate(tr_y, axis=0)),
        (np.concatenate(va_x, axis=0), np.concatenate(va_y, axis=0)),
        (np.concatenate(te_x, axis=0), np.concatenate(te_y, axis=0)),
    )


def _regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    yt = y_true.reshape(-1)
    yp = y_pred.reshape(-1)
    rmse = float(np.sqrt(np.mean((yt - yp) ** 2)))
    mae = float(mean_absolute_error(yt, yp))
    r2 = float(r2_score(yt, yp))
    return {"rmse": round(rmse, 5), "mae": round(mae, 5), "r2": round(r2, 4)}


def evaluate_embedding_sensitivity(model: SUMOIntersectionGNNEncoder) -> Dict[str, Any]:
    """Tests how 5-node embeddings and spatial readout respond to distinct traffic conditions."""
    regimes = {
        "free_flow_clear": np.array(
            [
                [0.12, 0.00, 0.96, 0.00, 1.0],
                [0.10, 0.00, 0.96, 0.00, 1.0],
                [0.10, 0.00, 0.96, 0.00, 1.0],
                [0.10, 0.00, 0.95, 0.00, 0.0],
                [0.10, 0.00, 0.95, 0.00, 0.0],
            ],
            dtype=np.float32,
        ),
        "ns_heavy_congestion": np.array(
            [
                [0.72, 0.70, 0.25, 0.55, 0.0],
                [0.90, 0.90, 0.12, 0.80, 0.0],
                [0.85, 0.80, 0.15, 0.75, 0.0],
                [0.20, 0.05, 0.88, 0.04, 1.0],
                [0.20, 0.05, 0.88, 0.04, 1.0],
            ],
            dtype=np.float32,
        ),
        "ew_heavy_congestion": np.array(
            [
                [0.70, 0.68, 0.28, 0.52, 1.0],
                [0.20, 0.05, 0.90, 0.03, 1.0],
                [0.20, 0.05, 0.90, 0.03, 1.0],
                [0.88, 0.85, 0.14, 0.78, 0.0],
                [0.82, 0.80, 0.16, 0.72, 0.0],
            ],
            dtype=np.float32,
        ),
        "fog_spillback_all_approaches": np.array(
            [
                [0.95, 0.92, 0.12, 0.88, 1.0],
                [0.85, 0.80, 0.14, 0.82, 1.0],
                [0.85, 0.80, 0.14, 0.80, 1.0],
                [0.90, 0.85, 0.10, 0.90, 0.0],
                [0.90, 0.85, 0.10, 0.90, 0.0],
            ],
            dtype=np.float32,
        ),
    }

    model.eval()
    outputs: Dict[str, Any] = {}
    embs: Dict[str, np.ndarray] = {}
    with torch.no_grad():
        for name, x_mat in regimes.items():
            emb, spatial_vec, next_q = model(torch.tensor(x_mat, dtype=torch.float32))
            e_np = emb.numpy()
            embs[name] = e_np
            outputs[name] = {
                "spatial_vector": [round(float(v), 5) for v in spatial_vec.numpy()],
                "next_queue_pred_norm": [round(float(v), 5) for v in next_q.numpy()],
                "node_embedding_norms": {
                    node: round(float(np.linalg.norm(e_np[i])), 5)
                    for i, node in enumerate(SUMO_NODE_ORDER)
                },
            }

    base = embs["free_flow_clear"]
    shifts_from_free_flow: Dict[str, Any] = {}
    for name, e_np in embs.items():
        if name == "free_flow_clear":
            continue
        per_node_l2 = {
            node: round(float(np.linalg.norm(e_np[i] - base[i])), 5)
            for i, node in enumerate(SUMO_NODE_ORDER)
        }
        flat_b = base.reshape(-1)
        flat_e = e_np.reshape(-1)
        cos_sim = float(np.dot(flat_b, flat_e) / max(1e-8, np.linalg.norm(flat_b) * np.linalg.norm(flat_e)))
        shifts_from_free_flow[name] = {
            "total_l2_shift": round(float(np.linalg.norm(flat_e - flat_b)), 5),
            "cosine_distance": round(1.0 - cos_sim, 5),
            "per_node_l2_shift": per_node_l2,
        }

    ns_vs_ew_shift = round(
        float(np.linalg.norm(embs["ns_heavy_congestion"] - embs["ew_heavy_congestion"])),
        5,
    )
    return {
        "regimes": outputs,
        "shifts_from_free_flow": shifts_from_free_flow,
        "ns_vs_ew_congestion_l2_shift": ns_vs_ew_shift,
    }


def train_sumo_gnn(
    source: str = "sumo",
    csv_path: str = "data/dataset_b_microscopic_trajectories.csv",
    epochs: int = 200,
    seed: int = 42,
    patience: int = 35,
) -> Dict[str, Any]:
    torch.manual_seed(seed)
    np.random.seed(seed)

    if source == "sumo":
        (X_tr_np, y_tr_np), (X_va_np, y_va_np), (X_te_np, y_te_np) = collect_from_native_sumo_splits(seed=seed)
        n = len(X_tr_np) + len(X_va_np) + len(X_te_np)
        train_end = len(X_tr_np)
        val_end = len(X_tr_np) + len(X_va_np)
        X = np.concatenate([X_tr_np, X_va_np, X_te_np], axis=0)
        y = np.concatenate([y_tr_np, y_va_np, y_te_np], axis=0)
    elif source == "npz":
        loaded = np.load("data/processed/sumo_gnn_snapshots.npz")
        X_tr_np, y_tr_np = loaded["X_train"].astype(np.float32), loaded["y_train"].astype(np.float32)
        X_va_np, y_va_np = loaded["X_val"].astype(np.float32), loaded["y_val"].astype(np.float32)
        X_te_np, y_te_np = loaded["X_test"].astype(np.float32), loaded["y_test"].astype(np.float32)
        X = np.concatenate([X_tr_np, X_va_np, X_te_np], axis=0)
        y = np.concatenate([y_tr_np, y_va_np, y_te_np], axis=0)
        n = len(X)
        train_end = len(X_tr_np)
        val_end = len(X_tr_np) + len(X_va_np)
    else:
        X, y = collect_from_dataset_b(csv_path)
        n = len(X)
        train_end = int(n * 0.70)
        val_end = int(n * 0.85)

    X_train, y_train = torch.tensor(X[:train_end]), torch.tensor(y[:train_end])
    X_val, y_val = torch.tensor(X[train_end:val_end]), torch.tensor(y[train_end:val_end])
    X_test, y_test = torch.tensor(X[val_end:]), torch.tensor(y[val_end:])
    y_val_np = y[train_end:val_end]
    y_test_np = y[val_end:]

    # Persistence baseline: current queue feature (col index 1 on nodes 1..4) -> next queue
    pers_val_pred = X[train_end:val_end, 1:5, 1]
    pers_test_pred = X[val_end:, 1:5, 1]
    pers_val_m = _regression_metrics(y_val_np, pers_val_pred)
    pers_test_m = _regression_metrics(y_test_np, pers_test_pred)

    # 1. SUMOIntersectionGNNEncoder (2-Layer Weighted PyG GCN)
    torch.manual_seed(seed)
    model = SUMOIntersectionGNNEncoder(in_channels=5, hidden_dim=24, out_dim=8)
    loss_fn = nn.MSELoss()

    model.eval()
    with torch.no_grad():
        _, _, init_val_pred = model(X_val)
        _, _, init_test_pred = model(X_test)
        untrained_val_rmse = float(torch.sqrt(loss_fn(init_val_pred, y_val)).item())
        untrained_test_rmse = float(torch.sqrt(loss_fn(init_test_pred, y_test)).item())

    optimizer = torch.optim.Adam(model.parameters(), lr=8e-3, weight_decay=1e-4)
    best_val_rmse = float("inf")
    best_epoch = 0
    best_state = {k: v.clone() for k, v in model.state_dict().items()}
    gnn_tr_curve: List[float] = []
    gnn_va_curve: List[float] = []
    no_imp = 0

    for ep in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad()
        _, _, pred = model(X_train)
        loss = loss_fn(pred, y_train)
        loss.backward()
        optimizer.step()
        tr_rmse = float(torch.sqrt(loss).item())

        model.eval()
        with torch.no_grad():
            _, _, v_pred = model(X_val)
            val_rmse = float(torch.sqrt(loss_fn(v_pred, y_val)).item())
        gnn_tr_curve.append(round(tr_rmse, 5))
        gnn_va_curve.append(round(val_rmse, 5))

        if val_rmse < best_val_rmse - 1e-5:
            best_val_rmse = val_rmse
            best_epoch = ep
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            no_imp = 0
        else:
            no_imp += 1
        if no_imp >= patience:
            break

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        _, _, v_pred = model(X_val)
        _, _, t_pred = model(X_test)
        gnn_val_m = _regression_metrics(y_val_np, v_pred.numpy())
        gnn_test_m = _regression_metrics(y_test_np, t_pred.numpy())

    # 2. Non-GNN comparison baseline (SUMOIntersectionNonGNNMLP)
    torch.manual_seed(seed)
    mlp_model = SUMOIntersectionNonGNNMLP(in_channels=5, hidden_dim=24, out_dim=8)
    opt_mlp = torch.optim.Adam(mlp_model.parameters(), lr=8e-3, weight_decay=1e-4)
    best_mlp_val = float("inf")
    best_mlp_ep = 0
    best_mlp_state = {k: v.clone() for k, v in mlp_model.state_dict().items()}
    mlp_tr_curve: List[float] = []
    mlp_va_curve: List[float] = []
    no_imp_mlp = 0

    for ep in range(1, epochs + 1):
        mlp_model.train()
        opt_mlp.zero_grad()
        _, _, pred = mlp_model(X_train)
        loss = loss_fn(pred, y_train)
        loss.backward()
        opt_mlp.step()
        tr_rmse = float(torch.sqrt(loss).item())

        mlp_model.eval()
        with torch.no_grad():
            _, _, v_pred_m = mlp_model(X_val)
            val_rmse_m = float(torch.sqrt(loss_fn(v_pred_m, y_val)).item())
        mlp_tr_curve.append(round(tr_rmse, 5))
        mlp_va_curve.append(round(val_rmse_m, 5))

        if val_rmse_m < best_mlp_val - 1e-5:
            best_mlp_val = val_rmse_m
            best_mlp_ep = ep
            best_mlp_state = {k: v.clone() for k, v in mlp_model.state_dict().items()}
            no_imp_mlp = 0
        else:
            no_imp_mlp += 1
        if no_imp_mlp >= patience:
            break

    mlp_model.load_state_dict(best_mlp_state)
    mlp_model.eval()
    with torch.no_grad():
        _, _, v_pred_m = mlp_model(X_val)
        _, _, t_pred_m = mlp_model(X_test)
        mlp_val_m = _regression_metrics(y_val_np, v_pred_m.numpy())
        mlp_test_m = _regression_metrics(y_test_np, t_pred_m.numpy())

    trained_test_rmse = gnn_test_m["rmse"]
    improvement_pct = round(((untrained_test_rmse - trained_test_rmse) / max(1e-6, untrained_test_rmse)) * 100.0, 2)
    validated = trained_test_rmse < untrained_test_rmse

    sensitivity = evaluate_embedding_sensitivity(model)

    metadata: Dict[str, Any] = {
        "trained": validated,
        "source": source,
        "in_channels": 5,
        "hidden_dim": 24,
        "out_dim": 8,
        "node_order": list(SUMO_NODE_ORDER),
        "samples": n,
        "splits": {"train": train_end, "val": val_end - train_end, "test": n - val_end},
        "epochs_configured": epochs,
        "best_epoch_gnn": best_epoch,
        "epochs_ran_gnn": len(gnn_tr_curve),
        "best_epoch_non_gnn_mlp": best_mlp_ep,
        "epochs_ran_non_gnn_mlp": len(mlp_tr_curve),
        "seed": seed,
        "untrained_val_rmse": round(untrained_val_rmse, 5),
        "trained_val_rmse": gnn_val_m["rmse"],
        "untrained_test_rmse": round(untrained_test_rmse, 5),
        "trained_test_rmse": trained_test_rmse,
        "rmse_reduction_pct": improvement_pct,
        "comparison_test_metrics": {
            "untrained_gnn": {"rmse": round(untrained_test_rmse, 5)},
            "persistence": pers_test_m,
            "non_gnn_mlp": mlp_test_m,
            "trained_gcn": gnn_test_m,
        },
        "comparison_val_metrics": {
            "persistence": pers_val_m,
            "non_gnn_mlp": mlp_val_m,
            "trained_gcn": gnn_val_m,
        },
        "loss_history": {
            "gnn": {"train_rmse": gnn_tr_curve, "val_rmse": gnn_va_curve},
            "non_gnn_mlp": {"train_rmse": mlp_tr_curve, "val_rmse": mlp_va_curve},
        },
        "embedding_sensitivity": sensitivity,
    }

    os.makedirs("models/checkpoints", exist_ok=True)
    os.makedirs("results", exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "metadata": metadata}, "models/checkpoints/sumo_gnn_encoder.pt")
    torch.save({"state_dict": mlp_model.state_dict(), "metadata": metadata}, "models/checkpoints/sumo_non_gnn_mlp.pt")
    with open("results/sumo_gnn_validation.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print("=== Phase 6 SUMO Intersection GNN Validation ===", flush=True)
    print(f"  Source             : {source} ({n} chronological snapshots; {train_end}/{val_end - train_end}/{n - val_end})", flush=True)
    print(f"  Untrained GNN Test : RMSE={untrained_test_rmse:.5f}", flush=True)
    print(f"  Persistence Test   : RMSE={pers_test_m['rmse']:.5f} | MAE={pers_test_m['mae']:.5f} | R2={pers_test_m['r2']:.4f}", flush=True)
    print(f"  Non-GNN MLP Test   : RMSE={mlp_test_m['rmse']:.5f} | MAE={mlp_test_m['mae']:.5f} | R2={mlp_test_m['r2']:.4f}", flush=True)
    print(f"  Trained GCN Test   : RMSE={gnn_test_m['rmse']:.5f} | MAE={gnn_test_m['mae']:.5f} | R2={gnn_test_m['r2']:.4f} ({improvement_pct:+.2f}% vs untrained)", flush=True)
    return metadata


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", choices=["sumo", "dataset_b", "npz"], default="sumo")
    parser.add_argument("--csv", default="data/dataset_b_microscopic_trajectories.csv")
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    train_sumo_gnn(source=args.source, csv_path=args.csv, epochs=args.epochs, seed=args.seed)
