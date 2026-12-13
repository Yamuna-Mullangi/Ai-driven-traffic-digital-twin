"""Phase 3: Graph Neural Network & Spatio-Temporal LSTM+GCN Training & Evaluation.

Uses the validated Phase 1 PEMS-BAY sensor graph (`phase1_pems_bay_sensor_graph.npz`),
Phase 1 chronological 70/10/20 windows (`phase1_pems_bay_windows.npz`), and
Phase 2 trained LSTM (`pems_bay_phase2_lstm.pt`) for controlled head-to-head
evaluation across Persistence, LSTM, Spatial GCN, and Spatio-Temporal LSTM + GCN.

Tasks executed cleanly:
  1. Construct & validate K=16 corridor subgraph (node features, edge_index, weighted adj, mapping).
  2. Train initial 2-layer PyG GCNConv model (`Phase3SpatialGCN`) on causal node features.
  3. Train Spatio-Temporal `Phase3SpatioTemporalLSTMGCN` combining spatial GCN + 2-layer LSTM.
  4. Compare Persistence, Phase 2 LSTM, GCN, and LSTM+GCN on identical val/test splits (MAE, RMSE, MAPE, R2).
  5. Save checkpoints (embedding exact graph buffers), manifests, configs, logs, and plots.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import deque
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
import torch
import torch.nn as nn

from models.gnn_encoder import (
    Phase3SpatialGCN,
    Phase3SpatioTemporalLSTMGCN,
    build_corridor_node_features,
    normalize_sparse_graph,
)
from models.lstm_predictor import HighwayPhase2LSTMInferenceService, compute_forecast_metrics

DATA_DIR = ROOT_DIR / "data"
PROCESSED_DIR = DATA_DIR / "processed"
MANIFESTS_DIR = DATA_DIR / "manifests"
METADATA_DIR = DATA_DIR / "metadata"
QUALITY_DIR = ROOT_DIR / "experiments" / "dataset_quality"
CKPT_DIR = ROOT_DIR / "models" / "checkpoints"
RESULTS_DIR = ROOT_DIR / "results"
PLOTS_DIR = ROOT_DIR / "plots"


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _connected_components_from_edge_index(num_nodes: int, edge_index: np.ndarray) -> List[int]:
    adj_list: List[List[int]] = [[] for _ in range(num_nodes)]
    for u, v in zip(edge_index[0], edge_index[1]):
        if u != v:
            adj_list[int(u)].append(int(v))
    visited = [False] * num_nodes
    comps: List[int] = []
    for s in range(num_nodes):
        if visited[s]:
            continue
        q = deque([s])
        visited[s] = True
        sz = 0
        while q:
            u = q.popleft()
            sz += 1
            for v in adj_list[u]:
                if not visited[v]:
                    visited[v] = True
                    q.append(v)
        comps.append(sz)
    return sorted(comps, reverse=True)


def build_and_validate_corridor_graph(k_sensors: int = 16) -> Dict[str, Any]:
    """Task 1: Extract & validate K=16 corridor graph directly from Phase 1 verified 325-sensor graph."""
    g325 = np.load(PROCESSED_DIR / "phase1_pems_bay_sensor_graph.npz")
    win = np.load(PROCESSED_DIR / "phase1_pems_bay_windows.npz")

    win_ids = win["sensor_ids"].astype(int).tolist()
    g_ids = g325["sensor_ids"][:k_sensors].astype(int).tolist()
    if win_ids != g_ids:
        raise ValueError(f"Sensor ID mismatch between windows ({win_ids}) and graph ({g_ids}).")

    dist_k = g325["dist_km"][:k_sensors, :k_sensors].astype(np.float32)
    adj_b_k = g325["adj_binary"][:k_sensors, :k_sensors].astype(np.float32)
    adj_w_k = g325["adj_weighted"][:k_sensors, :k_sensors].astype(np.float32)

    # Extract explicit directed COO edge_index + edge_weight (incl. weighted off-diagonal edges)
    nz_src, nz_dst = np.nonzero(adj_w_k > 0.0)
    edge_index_np = np.vstack([nz_src, nz_dst]).astype(np.int64)
    edge_weight_np = adj_w_k[nz_src, nz_dst].astype(np.float32)

    norm_adj_t, _, _ = normalize_sparse_graph(
        k_sensors,
        torch.tensor(edge_index_np, dtype=torch.long),
        torch.tensor(edge_weight_np, dtype=torch.float32),
    )
    norm_adj_np = norm_adj_t.numpy()

    comps = _connected_components_from_edge_index(k_sensors, edge_index_np)
    degs = adj_b_k.sum(axis=1).astype(int)
    sensor_mapping = {str(sid): idx for idx, sid in enumerate(win_ids)}

    # Sample causal node feature matrix from train window 0
    sample_node_features = build_corridor_node_features(win["X_train"][:1])[0]  # (16, 4)

    np.savez_compressed(
        PROCESSED_DIR / "phase3_corridor_graph_16.npz",
        sensor_ids=np.array(win_ids, dtype=np.int64),
        dist_km=dist_k,
        adj_binary=adj_b_k,
        adj_weighted=adj_w_k,
        norm_adj=norm_adj_np,
        edge_index=edge_index_np,
        edge_weight=edge_weight_np,
        sample_node_features=sample_node_features,
    )

    manifest = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_full_graph": "data/processed/phase1_pems_bay_sensor_graph.npz",
        "num_nodes": k_sensors,
        "sensor_ids": win_ids,
        "sensor_to_node_index": sensor_mapping,
        "directed_edges_excl_self": int(edge_index_np.shape[1]),
        "node_feature_names": [
            "last_speed_norm",
            "delta_5m_norm",
            "rolling_mean_6_norm",
            "rolling_std_6_norm",
        ],
        "edge_index_shape": list(edge_index_np.shape),
        "edge_weight_shape": list(edge_weight_np.shape),
        "weighted_adj_shape": list(adj_w_k.shape),
        "output_npz": "data/processed/phase3_corridor_graph_16.npz",
    }
    (MANIFESTS_DIR / "phase3_corridor_graph_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    eigvals = np.linalg.eigvalsh(norm_adj_np)
    val_report = {
        "generated_at_utc": manifest["generated_at_utc"],
        "num_nodes": k_sensors,
        "sensor_ids_aligned_with_windows": True,
        "directed_edges_excl_self": int(edge_index_np.shape[1]),
        "undirected_edges_excl_self": int(edge_index_np.shape[1] // 2),
        "connected_components": len(comps),
        "component_sizes": comps,
        "isolated_nodes": int(np.sum(degs == 0)),
        "degree_stats": {
            "min": int(degs.min()),
            "median": float(np.median(degs)),
            "mean": round(float(degs.mean()), 2),
            "max": int(degs.max()),
        },
        "weighted_adj_symmetric": bool(np.allclose(adj_w_k, adj_w_k.T, atol=1e-6)),
        "norm_adj_symmetric": bool(np.allclose(norm_adj_np, norm_adj_np.T, atol=1e-6)),
        "norm_adj_eigenvalue_range": [round(float(eigvals.min()), 5), round(float(eigvals.max()), 5)],
        "node_feature_shape": [k_sensors, 4],
    }
    (QUALITY_DIR / "phase3_gnn_graph_validation.json").write_text(json.dumps(val_report, indent=2), encoding="utf-8")

    md = [
        "# Phase 3 Corridor GNN Graph Validation Report",
        "",
        f"- **Nodes:** `{val_report['num_nodes']}` (verified 1:1 with `phase1_pems_bay_windows.npz` `sensor_ids`)",
        f"- **Edges (excl. self-loops):** `{val_report['directed_edges_excl_self']}` directed (`{val_report['undirected_edges_excl_self']}` undirected)",
        f"- **Connectivity:** `{val_report['connected_components']}` component(s) `{comps}`, isolated nodes `{val_report['isolated_nodes']}`",
        f"- **Degree Stats:** min `{val_report['degree_stats']['min']}`, median `{val_report['degree_stats']['median']}`, mean `{val_report['degree_stats']['mean']}`, max `{val_report['degree_stats']['max']}`",
        f"- **Symmetry & Spectrum:** symmetric weighted adj `{val_report['weighted_adj_symmetric']}`, norm_adj eigenvalue range `{val_report['norm_adj_eigenvalue_range']}`",
        f"- **Causal Node Features (`F=4`):** `{manifest['node_feature_names']}`",
    ]
    (QUALITY_DIR / "phase3_gnn_graph_validation.md").write_text("\n".join(md), encoding="utf-8")
    return {
        "manifest": manifest,
        "validation": val_report,
        "edge_index": torch.tensor(edge_index_np, dtype=torch.long),
        "edge_weight": torch.tensor(edge_weight_np, dtype=torch.float32),
        "edge_index_np": edge_index_np,
        "edge_weight_np": edge_weight_np,
    }


def _train_torch_forecaster(
    model: nn.Module,
    X_tr: torch.Tensor,
    y_tr: torch.Tensor,
    X_va: torch.Tensor,
    y_va: torch.Tensor,
    epochs: int,
    batch_size: int,
    lr: float,
    patience: int,
    label: str,
) -> Dict[str, Any]:
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=3)
    loss_fn = nn.MSELoss()

    best_val = float("inf")
    best_ep = 0
    best_state = {k: v.clone() for k, v in model.state_dict().items()}
    no_imp = 0
    tr_hist, va_hist = [], []

    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(len(X_tr))
        ep_losses = []
        for s in range(0, len(X_tr), batch_size):
            idx = perm[s : s + batch_size]
            optimizer.zero_grad()
            loss = loss_fn(model(X_tr[idx]), y_tr[idx])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            ep_losses.append(float(loss.item()))

        model.eval()
        with torch.no_grad():
            val_mse = float(loss_fn(model(X_va), y_va).item())
        tr_mse = float(np.mean(ep_losses))
        tr_hist.append(round(tr_mse, 6))
        va_hist.append(round(val_mse, 6))
        scheduler.step(val_mse)

        if val_mse < best_val - 1e-5:
            best_val = val_mse
            best_ep = ep
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            no_imp = 0
        else:
            no_imp += 1

        if ep % 5 == 0 or ep == epochs or no_imp >= patience:
            print(f"  [{label}] Ep {ep:02d}/{epochs} | train_mse={tr_mse:.5f} | val_mse={val_mse:.5f}", flush=True)
        if no_imp >= patience:
            print(f"  [{label}] Early stop at epoch {ep} (best_epoch={best_ep}, best_val_mse={best_val:.5f})", flush=True)
            break

    model.load_state_dict(best_state)
    model.eval()
    return {
        "best_epoch": best_ep,
        "epochs_ran": len(tr_hist),
        "best_val_mse_norm": round(best_val, 6),
        "train_mse_norm": tr_hist,
        "val_mse_norm": va_hist,
    }


def _eval_split(
    y_true_mph: np.ndarray,
    preds_map: Dict[str, np.ndarray],
    horizons_min: List[int],
) -> List[Dict[str, Any]]:
    rows = []
    for h_idx, h_min in enumerate(horizons_min):
        yt = y_true_mph[:, :, h_idx]
        rec: Dict[str, Any] = {"horizon_min": int(h_min)}
        for name, pred in preds_map.items():
            m = compute_forecast_metrics(yt, pred[:, :, h_idx])
            rec[name] = {k: m[k] for k in ("mae", "rmse", "mape", "mape_nonzero", "r2")}
        rec["best_model_by_mae"] = min(preds_map.keys(), key=lambda k: rec[k]["mae"])
        rows.append(rec)
    return rows


def run_phase3_pipeline(
    epochs: int = 30,
    batch_size: int = 128,
    lr: float = 1e-3,
    patience: int = 6,
    seed: int = 42,
) -> Dict[str, Any]:
    _set_seed(seed)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    MANIFESTS_DIR.mkdir(parents=True, exist_ok=True)
    METADATA_DIR.mkdir(parents=True, exist_ok=True)
    QUALITY_DIR.mkdir(parents=True, exist_ok=True)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    # Task 1: Graph construction & validation
    graph_bundle = build_and_validate_corridor_graph(k_sensors=16)
    edge_index = graph_bundle["edge_index"]
    edge_weight = graph_bundle["edge_weight"]

    # Load Phase 1 70/10/20 windows
    win = np.load(PROCESSED_DIR / "phase1_pems_bay_windows.npz")
    X_tr_seq = win["X_train"].astype(np.float32)
    y_tr = win["y_train"].astype(np.float32)
    X_va_seq = win["X_val"].astype(np.float32)
    y_va = win["y_val"].astype(np.float32)
    y_va_raw = win["y_val_raw"].astype(np.float32)
    X_te_seq = win["X_test"].astype(np.float32)
    y_te_raw = win["y_test_raw"].astype(np.float32)
    train_mean = win["train_mean"].astype(np.float32)
    train_std = win["train_std"].astype(np.float32)
    sensor_ids = [int(s) for s in win["sensor_ids"]]
    horizons_min = [int(h) for h in win["horizons_min"]]

    def denorm(arr_n: np.ndarray) -> np.ndarray:
        return np.clip(arr_n * train_std[:, :, None] + train_mean[:, :, None], 0.0, None)

    # Causal node features strictly from past windows (zero future leakage)
    X_tr_node = build_corridor_node_features(X_tr_seq)
    X_va_node = build_corridor_node_features(X_va_seq)
    X_te_node = build_corridor_node_features(X_te_seq)

    # Persistence baseline
    x_va_raw = X_va_seq * train_std[None, :, :] + train_mean[None, :, :]
    x_te_raw = X_te_seq * train_std[None, :, :] + train_mean[None, :, :]
    pers_va = np.repeat(x_va_raw[:, -1:, :].transpose(0, 2, 1), len(horizons_min), axis=-1)
    pers_te = np.repeat(x_te_raw[:, -1:, :].transpose(0, 2, 1), len(horizons_min), axis=-1)

    # Phase 2 LSTM baseline predictions (from validated Phase 2 checkpoint)
    p2_svc = HighwayPhase2LSTMInferenceService()
    with torch.no_grad():
        lstm_va = denorm(p2_svc.model(torch.tensor(X_va_seq)).numpy())
        lstm_te = denorm(p2_svc.model(torch.tensor(X_te_seq)).numpy())

    # Task 2 & 3: Train 2-Layer Spatial GCN
    _set_seed(seed)
    gcn_model = Phase3SpatialGCN(
        num_nodes=16,
        in_features=4,
        hidden_dim=64,
        num_horizons=len(horizons_min),
        dropout=0.15,
        edge_index=edge_index,
        edge_weight=edge_weight,
    )
    print("[Phase 3] Training Spatial GCN (2-layer GCNConv)...", flush=True)
    gcn_hist = _train_torch_forecaster(
        gcn_model,
        torch.tensor(X_tr_node),
        torch.tensor(y_tr),
        torch.tensor(X_va_node),
        torch.tensor(y_va),
        epochs=epochs,
        batch_size=batch_size,
        lr=lr,
        patience=patience,
        label="Phase3 SpatialGCN",
    )
    with torch.no_grad():
        gcn_va = denorm(gcn_model(torch.tensor(X_va_node)).numpy())
        gcn_te = denorm(gcn_model(torch.tensor(X_te_node)).numpy())

    # Task 4: Train Spatio-Temporal LSTM + GCN
    _set_seed(seed)
    lstm_gcn_model = Phase3SpatioTemporalLSTMGCN(
        num_nodes=16,
        gnn_dim=32,
        lstm_hidden=64,
        num_layers=2,
        num_horizons=len(horizons_min),
        dropout=0.15,
        edge_index=edge_index,
        edge_weight=edge_weight,
    )
    print("[Phase 3] Training Spatio-Temporal LSTM + GCN...", flush=True)
    lstm_gcn_hist = _train_torch_forecaster(
        lstm_gcn_model,
        torch.tensor(X_tr_seq),
        torch.tensor(y_tr),
        torch.tensor(X_va_seq),
        torch.tensor(y_va),
        epochs=epochs,
        batch_size=batch_size,
        lr=lr,
        patience=patience,
        label="Phase3 LSTM+GCN",
    )
    with torch.no_grad():
        lg_va = denorm(lstm_gcn_model(torch.tensor(X_va_seq)).numpy())
        lg_te = denorm(lstm_gcn_model(torch.tensor(X_te_seq)).numpy())

    # Task 5: Evaluate Persistence vs LSTM vs GCN vs LSTM + GCN
    val_eval = _eval_split(
        y_va_raw,
        {"persistence": pers_va, "lstm": lstm_va, "gcn": gcn_va, "lstm_gcn": lg_va},
        horizons_min,
    )
    test_eval = _eval_split(
        y_te_raw,
        {"persistence": pers_te, "lstm": lstm_te, "gcn": gcn_te, "lstm_gcn": lg_te},
        horizons_min,
    )

    # Task 6: Save checkpoints (embedding exact graph buffers), config, logs, evaluation & plots
    gcn_meta = {
        "trained": True,
        "model_type": "gcn",
        "dataset": "PEMS-BAY (70/10/20)",
        "seq_len": int(X_tr_seq.shape[1]),
        "num_nodes": 16,
        "in_features": 4,
        "hidden_dim": 64,
        "dropout": 0.15,
        "seed": seed,
        "best_epoch": gcn_hist["best_epoch"],
        "best_val_mse_norm": gcn_hist["best_val_mse_norm"],
    }
    torch.save(
        {
            "state_dict": gcn_model.state_dict(),
            "metadata": gcn_meta,
            "edge_index": graph_bundle["edge_index_np"],
            "edge_weight": graph_bundle["edge_weight_np"],
            "train_mean": train_mean,
            "train_std": train_std,
            "sensor_ids": sensor_ids,
            "horizons_min": horizons_min,
        },
        CKPT_DIR / "pems_bay_phase3_gcn.pt",
    )

    lg_meta = {
        "trained": True,
        "model_type": "lstm_gcn",
        "dataset": "PEMS-BAY (70/10/20)",
        "seq_len": int(X_tr_seq.shape[1]),
        "num_nodes": 16,
        "gnn_dim": 32,
        "lstm_hidden": 64,
        "num_layers": 2,
        "dropout": 0.15,
        "seed": seed,
        "best_epoch": lstm_gcn_hist["best_epoch"],
        "best_val_mse_norm": lstm_gcn_hist["best_val_mse_norm"],
    }
    torch.save(
        {
            "state_dict": lstm_gcn_model.state_dict(),
            "metadata": lg_meta,
            "edge_index": graph_bundle["edge_index_np"],
            "edge_weight": graph_bundle["edge_weight_np"],
            "train_mean": train_mean,
            "train_std": train_std,
            "sensor_ids": sensor_ids,
            "horizons_min": horizons_min,
        },
        CKPT_DIR / "pems_bay_phase3_lstm_gcn.pt",
    )

    cfg_out = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "graph": graph_bundle["manifest"],
        "gcn_config": gcn_meta,
        "lstm_gcn_config": lg_meta,
    }
    (METADATA_DIR / "phase3_gnn_config.json").write_text(json.dumps(cfg_out, indent=2), encoding="utf-8")

    (RESULTS_DIR / "phase3_gnn_training_history.json").write_text(
        json.dumps({"gcn": gcn_hist, "lstm_gcn": lstm_gcn_hist}, indent=2),
        encoding="utf-8",
    )

    eval_out = {
        "dataset": "PEMS-BAY (70/10/20 Chronological Split, 16 Corridor Sensors)",
        "graph_validation": graph_bundle["validation"],
        "gcn_config": gcn_meta,
        "lstm_gcn_config": lg_meta,
        "validation_metrics_mph": val_eval,
        "test_metrics_mph": test_eval,
    }
    (RESULTS_DIR / "phase3_gnn_evaluation.json").write_text(json.dumps(eval_out, indent=2), encoding="utf-8")

    _save_phase3_plots(gcn_hist, lstm_gcn_hist, test_eval)

    print("=== Phase 3 Held-Out TEST Evaluation (Persistence vs LSTM vs GCN vs LSTM+GCN, mph) ===")
    for r in test_eval:
        print(
            f"  +{r['horizon_min']:2d}m | Persist={r['persistence']['mae']:.4f} | "
            f"LSTM={r['lstm']['mae']:.4f} | GCN={r['gcn']['mae']:.4f} (RMSE={r['gcn']['rmse']:.4f}, MAPE={r['gcn']['mape']:.2f}%) | "
            f"LSTM+GCN={r['lstm_gcn']['mae']:.4f} (RMSE={r['lstm_gcn']['rmse']:.4f}, MAPE={r['lstm_gcn']['mape']:.2f}%, R2={r['lstm_gcn']['r2']:.4f})"
        )
    return eval_out


def _save_phase3_plots(
    gcn_hist: Dict[str, Any],
    lg_hist: Dict[str, Any],
    test_eval: List[Dict[str, Any]],
) -> None:
    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    ax.plot(range(1, len(gcn_hist["train_mse_norm"]) + 1), gcn_hist["train_mse_norm"], label="GCN Train MSE", linestyle="--", color="#0284c7")
    ax.plot(range(1, len(gcn_hist["val_mse_norm"]) + 1), gcn_hist["val_mse_norm"], label="GCN Val MSE", color="#0284c7", linewidth=2)
    ax.plot(range(1, len(lg_hist["train_mse_norm"]) + 1), lg_hist["train_mse_norm"], label="LSTM+GCN Train MSE", linestyle="--", color="#7c3aed")
    ax.plot(range(1, len(lg_hist["val_mse_norm"]) + 1), lg_hist["val_mse_norm"], label="LSTM+GCN Val MSE", color="#7c3aed", linewidth=2)
    ax.set_title("Phase 3 GCN & Spatio-Temporal LSTM+GCN Training/Validation Loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("MSE Loss (Standardized)")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "phase3_gnn_loss_curves.png", dpi=200)
    fig.savefig(PLOTS_DIR / "phase3_gnn_loss_curves.svg")
    plt.close(fig)

    horizons = [f"+{r['horizon_min']}m" for r in test_eval]
    x = np.arange(len(horizons))
    w = 0.2
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    ax.bar(x - 1.5 * w, [r["persistence"]["mae"] for r in test_eval], w, label="Persistence", color="#94a3b8")
    ax.bar(x - 0.5 * w, [r["lstm"]["mae"] for r in test_eval], w, label="Phase 2 LSTM", color="#2563eb")
    ax.bar(x + 0.5 * w, [r["gcn"]["mae"] for r in test_eval], w, label="Phase 3 Spatial GCN", color="#059669")
    ax.bar(x + 1.5 * w, [r["lstm_gcn"]["mae"] for r in test_eval], w, label="Phase 3 LSTM + GCN", color="#7c3aed")
    ax.set_xticks(x)
    ax.set_xticklabels(horizons)
    ax.set_ylabel("Test MAE (mph)")
    ax.set_title("Held-Out Test MAE Comparison: Persistence vs LSTM vs GCN vs LSTM+GCN (70/10/20)")
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "phase3_gnn_horizon_comparison.png", dpi=200)
    fig.savefig(PLOTS_DIR / "phase3_gnn_horizon_comparison.svg")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    run_phase3_pipeline(
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        patience=args.patience,
        seed=args.seed,
    )
