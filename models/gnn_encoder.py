"""PyTorch / PyTorch Geometric 2-Layer Spatial Graph Encoders.

Separates distinct road topologies cleanly (never interchangeable):
1. SUMOIntersectionGNNEncoder (5 nodes: J0, N_in, S_in, E_in, W_in) — weighted
   PyG GCNConv encoder trained on SUMO intersection trajectories to predict
   next-step queue/spillback pressure and produce spatial embeddings for RL control.
2. CorridorGCNLSTM & HighwaySpatialGCN (K=16 PEMS-BAY highway sensors) — trained
   exclusively on PEMS-BAY sensor graphs aligned with PEMS-BAY-META.csv.
3. Non-GNN comparison baselines (SUMOIntersectionNonGNNMLP, HighwaySpatialNonGNNMLP)
   matching parameter capacity without spatial graph message passing.
"""

from __future__ import annotations

import os
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from torch_geometric.nn import GCNConv
    HAS_PYG = True
except ImportError:
    HAS_PYG = False

SUMO_NODE_ORDER = ["J0", "N_in", "S_in", "E_in", "W_in"]


def build_sumo_normalized_adjacency() -> torch.Tensor:
    """5x5 symmetric normalized Laplacian adjacency A_hat = D^{-1/2} (A + I) D^{-1/2}."""
    adj = np.eye(5, dtype=np.float32)
    # Physical inbound approaches <-> central junction J0 (index 0)
    for idx in (1, 2, 3, 4):
        adj[0, idx] = 1.0
        adj[idx, 0] = 1.0
    # Opposing corridor coupling (N<->S, E<->W) sharing signal phases
    adj[1, 2] = adj[2, 1] = 0.35
    adj[3, 4] = adj[4, 3] = 0.35
    deg = adj.sum(axis=1)
    d_inv_sqrt = np.diag(1.0 / np.sqrt(np.clip(deg, 1e-6, None)))
    norm_adj = d_inv_sqrt @ adj @ d_inv_sqrt
    return torch.tensor(norm_adj, dtype=torch.float32)


def build_sumo_edge_index() -> torch.Tensor:
    edges = [
        (0, 1), (1, 0),
        (0, 2), (2, 0),
        (0, 3), (3, 0),
        (0, 4), (4, 0),
        (1, 2), (2, 1),
        (3, 4), (4, 3),
    ]
    return torch.tensor(edges, dtype=torch.long).t().contiguous()


def build_sumo_edge_weights() -> torch.Tensor:
    """Edge weights aligned 1:1 with build_sumo_edge_index() (1.0 junction, 0.35 corridor)."""
    return torch.tensor([1.0] * 8 + [0.35] * 4, dtype=torch.float32)


class SUMOIntersectionGNNEncoder(nn.Module):
    """Trainable 2-Layer weighted GCN dedicated to the 4-way SUMO intersection network.

    Node features (5 dims per node):
      [veh_count_norm, queue_norm, avg_speed_norm, avg_wait_norm, green_signal_flag]

    Outputs:
      - node_embeddings: (5, out_dim)
      - spatial_vector: (4,) compact RL features
      - next_queue_pred: (4,) supervised target predicting next-step [N, S, E, W] normalized queues
    """

    def __init__(self, in_channels: int = 5, hidden_dim: int = 24, out_dim: int = 8):
        super().__init__()
        self.in_channels = in_channels
        self.hidden_dim = hidden_dim
        self.out_dim = out_dim
        self.use_pyg = HAS_PYG
        self.register_buffer("norm_adj", build_sumo_normalized_adjacency())
        self.register_buffer("edge_index", build_sumo_edge_index())
        self.register_buffer("edge_weight", build_sumo_edge_weights(), persistent=False)

        if HAS_PYG:
            self.conv1 = GCNConv(in_channels, hidden_dim)
            self.conv2 = GCNConv(hidden_dim, out_dim)
        else:
            self.lin1 = nn.Linear(in_channels, hidden_dim)
            self.lin2 = nn.Linear(hidden_dim, out_dim)

        self.queue_head = nn.Linear(out_dim, 1)
        self.rl_readout = nn.Linear(5 * out_dim, 4)

    def encode_nodes(self, x: torch.Tensor) -> torch.Tensor:
        """x: (5, 5) or (B, 5, 5) -> node embeddings (..., 5, out_dim)."""
        if x.dim() == 2:
            if self.use_pyg:
                h = F.leaky_relu(self.conv1(x, self.edge_index, edge_weight=self.edge_weight), 0.05)
                return F.leaky_relu(self.conv2(h, self.edge_index, edge_weight=self.edge_weight), 0.05)
            h = F.leaky_relu(self.norm_adj @ self.lin1(x), 0.05)
            return F.leaky_relu(self.norm_adj @ self.lin2(h), 0.05)

        batch_out = [self.encode_nodes(x[b]) for b in range(x.shape[0])]
        return torch.stack(batch_out, dim=0)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        emb = self.encode_nodes(x)
        if emb.dim() == 2:
            approach_emb = emb[1:5, :]
            next_queue_pred = torch.sigmoid(self.queue_head(approach_emb).squeeze(-1))
            spatial_vec = torch.tanh(self.rl_readout(emb.reshape(-1)))
            return emb, spatial_vec, next_queue_pred

        approach_emb = emb[:, 1:5, :]
        next_queue_pred = torch.sigmoid(self.queue_head(approach_emb).squeeze(-1))
        spatial_vec = torch.tanh(self.rl_readout(emb.reshape(emb.shape[0], -1)))
        return emb, spatial_vec, next_queue_pred


class SUMOIntersectionNonGNNMLP(nn.Module):
    """Non-GNN node-independent MLP baseline (no adjacency/graph message passing)."""

    def __init__(self, in_channels: int = 5, hidden_dim: int = 24, out_dim: int = 8):
        super().__init__()
        self.lin1 = nn.Linear(in_channels, hidden_dim)
        self.lin2 = nn.Linear(hidden_dim, out_dim)
        self.queue_head = nn.Linear(out_dim, 1)
        self.rl_readout = nn.Linear(5 * out_dim, 4)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h = F.leaky_relu(self.lin1(x), 0.05)
        emb = F.leaky_relu(self.lin2(h), 0.05)
        if emb.dim() == 2:
            next_q = torch.sigmoid(self.queue_head(emb[1:5, :]).squeeze(-1))
            spatial_vec = torch.tanh(self.rl_readout(emb.reshape(-1)))
            return emb, spatial_vec, next_q
        next_q = torch.sigmoid(self.queue_head(emb[:, 1:5, :]).squeeze(-1))
        spatial_vec = torch.tanh(self.rl_readout(emb.reshape(emb.shape[0], -1)))
        return emb, spatial_vec, next_q


def load_trained_sumo_gnn(
    checkpoint_path: str = "models/checkpoints/sumo_gnn_encoder.pt",
    require_trained: bool = True,
) -> Tuple[SUMOIntersectionGNNEncoder, Dict[str, object]]:
    """Loads a validated trained SUMO GNN checkpoint."""
    if not os.path.exists(checkpoint_path):
        if require_trained:
            raise FileNotFoundError(
                f"Trained SUMO GNN checkpoint not found at '{checkpoint_path}'. "
                "Run `python scripts/train_sumo_gnn.py --source sumo` before enabling GNN+PPO control."
            )
        return SUMOIntersectionGNNEncoder(), {"trained": False, "checkpoint": None}

    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    meta = payload.get("metadata", {})
    if require_trained and not meta.get("trained", False):
        raise RuntimeError(f"Checkpoint '{checkpoint_path}' is not marked as trained/validated.")

    model = SUMOIntersectionGNNEncoder(
        in_channels=int(meta.get("in_channels", 5)),
        hidden_dim=int(meta.get("hidden_dim", 24)),
        out_dim=int(meta.get("out_dim", 8)),
    )
    model.load_state_dict(payload["state_dict"], strict=False)
    model.eval()
    return model, meta


class CorridorGCNLSTM(nn.Module):
    """Spatio-temporal GCN-LSTM exclusively for PEMS-BAY highway sensor forecasting."""

    def __init__(self, num_nodes: int = 16, hidden_dim: int = 32, horizons: int = 4):
        super().__init__()
        self.num_nodes = num_nodes
        self.gcn_lin = nn.Linear(1, hidden_dim)
        self.lstm = nn.LSTM(hidden_dim, hidden_dim, num_layers=1, batch_first=True)
        self.head = nn.Linear(hidden_dim, horizons)

    def forward(self, x: torch.Tensor, norm_adj: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, n_nodes = x.shape
        xt = x.unsqueeze(-1)
        h_seq = F.relu(torch.matmul(norm_adj, self.gcn_lin(xt)))
        h_seq = h_seq.permute(0, 2, 1, 3).reshape(bsz * n_nodes, seq_len, -1)
        out, _ = self.lstm(h_seq)
        pred = self.head(out[:, -1, :]).reshape(bsz, n_nodes, -1)
        last_val = x[:, -1, :].unsqueeze(-1)
        return last_val + pred


class HighwaySpatialGCN(nn.Module):
    """Residual 2-layer spatial GCN (GraphSAGE-style self + neighbor aggregation) for PEMS-BAY."""

    def __init__(self, num_nodes: int = 16, in_features: int = 3, hidden_dim: int = 32, num_horizons: int = 4):
        super().__init__()
        self.num_nodes = num_nodes
        self.in_features = in_features
        self.hidden_dim = hidden_dim
        self.num_horizons = num_horizons
        self.self1 = nn.Linear(in_features, hidden_dim)
        self.lin1 = nn.Linear(in_features, hidden_dim)
        self.self2 = nn.Linear(hidden_dim, hidden_dim)
        self.lin2 = nn.Linear(hidden_dim, hidden_dim)
        self.head = nn.Linear(hidden_dim, num_horizons)
        nn.init.zeros_(self.head.bias)
        nn.init.normal_(self.head.weight, std=0.01)

    def encode(self, x_snap: torch.Tensor, norm_adj: torch.Tensor) -> torch.Tensor:
        # x_snap: (B, N, F) -> combines local sensor state with neighbor graph propagation
        h1 = F.leaky_relu(self.self1(x_snap) + torch.matmul(norm_adj, self.lin1(x_snap)), 0.05)
        return F.leaky_relu(self.self2(h1) + torch.matmul(norm_adj, self.lin2(h1)), 0.05)

    def forward(self, x_snap: torch.Tensor, norm_adj: torch.Tensor) -> torch.Tensor:
        emb = self.encode(x_snap, norm_adj)
        delta = self.head(emb)
        return x_snap[:, :, :1] + delta  # residual relative to normalized current speed


class HighwaySpatialNonGNNMLP(nn.Module):
    """Non-GNN node-wise MLP baseline matching HighwaySpatialGCN capacity without norm_adj."""

    def __init__(self, num_nodes: int = 16, in_features: int = 3, hidden_dim: int = 32, num_horizons: int = 4):
        super().__init__()
        self.lin1 = nn.Linear(in_features, hidden_dim)
        self.lin2 = nn.Linear(hidden_dim, hidden_dim)
        self.head = nn.Linear(hidden_dim, num_horizons)
        nn.init.zeros_(self.head.bias)
        nn.init.normal_(self.head.weight, std=0.01)

    def forward(self, x_snap: torch.Tensor, norm_adj: Optional[torch.Tensor] = None) -> torch.Tensor:
        h1 = F.leaky_relu(self.lin1(x_snap), 0.05)
        h2 = F.leaky_relu(self.lin2(h1), 0.05)
        return x_snap[:, :, :1] + self.head(h2)


class IntersectionGNNInferenceService:
    """Topology-guarded inference service exclusively for the 5-node SUMO intersection graph."""

    def __init__(self, checkpoint_path: str = "models/checkpoints/sumo_gnn_encoder.pt") -> None:
        self.model, self.meta = load_trained_sumo_gnn(checkpoint_path, require_trained=True)

    def predict(self, node_features: Any) -> Dict[str, Any]:
        t0 = time.perf_counter()
        arr = np.asarray(node_features, dtype=np.float32)
        if arr.ndim == 2:
            if arr.shape != (5, 5):
                raise ValueError(
                    f"Intersection GNN requires strictly (5, 5) node features matching {SUMO_NODE_ORDER}; got {tuple(arr.shape)}."
                )
        elif arr.ndim == 3:
            if arr.shape[1:] != (5, 5):
                raise ValueError(
                    f"Intersection GNN requires (B, 5, 5) node features matching {SUMO_NODE_ORDER}; got {tuple(arr.shape)}."
                )
        else:
            raise ValueError(f"Expected 2D/3D tensor with trailing shape (5, 5); got {tuple(arr.shape)}.")

        with torch.no_grad():
            emb, spatial_vec, next_q = self.model(torch.tensor(arr, dtype=torch.float32))
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "graphTopology": "sumo_4way_intersection",
            "nodeOrder": list(SUMO_NODE_ORDER),
            "nodeEmbeddings": np.round(emb.numpy(), 5).tolist(),
            "spatialVector": np.round(spatial_vec.numpy(), 5).tolist(),
            "nextQueuePredNorm": np.round(next_q.numpy(), 5).tolist(),
            "inferenceTimeMs": round(elapsed_ms, 3),
        }


class HighwayGNNInferenceService:
    """Topology-guarded inference service exclusively for the PEMS-BAY highway sensor graph."""

    def __init__(self, checkpoint_path: str = "models/checkpoints/pems_bay_spatial_gcn.pt") -> None:
        if not os.path.exists(checkpoint_path):
            raise FileNotFoundError(f"Trained PEMS-BAY Spatial GCN checkpoint not found at '{checkpoint_path}'.")
        payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        self.meta = dict(payload.get("metadata", {}))
        self.norm_adj = torch.tensor(payload["norm_adj"], dtype=torch.float32)
        self.train_mean = np.asarray(payload["train_mean"], dtype=np.float32)
        self.train_std = np.asarray(payload["train_std"], dtype=np.float32)
        self.sensor_ids = [int(s) for s in payload["sensor_ids"]]
        self.horizons_min = [int(h) for h in payload["horizons_min"]]
        self.num_nodes = int(self.meta.get("num_nodes", 16))
        self.in_features = int(self.meta.get("in_features", 3))
        self.model = HighwaySpatialGCN(
            num_nodes=self.num_nodes,
            in_features=self.in_features,
            hidden_dim=int(self.meta.get("hidden_dim", 32)),
            num_horizons=len(self.horizons_min),
        )
        self.model.load_state_dict(payload["state_dict"])
        self.model.eval()

    def predict_from_window(self, speed_history_mph: Any) -> Dict[str, Any]:
        """Accepts (12, 16) or (B, 12, 16) highway speeds in mph and runs spatial GCN inference."""
        t0 = time.perf_counter()
        arr = np.asarray(speed_history_mph, dtype=np.float32)
        if arr.ndim == 2:
            arr = arr[None, :, :]
        if arr.ndim != 3 or arr.shape[2] != self.num_nodes or arr.shape[1] < 6:
            raise ValueError(
                f"Highway GNN requires shape (T>=6, N={self.num_nodes}) highway speeds; got {tuple(arr.shape)}."
            )
        x_norm = (arr - self.train_mean[None, :, :]) / self.train_std[None, :, :]
        x_snap = build_highway_spatial_snapshot_features(x_norm)
        with torch.no_grad():
            x_t = torch.tensor(x_snap, dtype=torch.float32)
            emb = self.model.encode(x_t, self.norm_adj).numpy()
            pred_norm = self.model(x_t, self.norm_adj).numpy()
        pred_mph = np.clip(pred_norm * self.train_std[:, :, None] + self.train_mean[:, :, None], 0.0, None)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "graphTopology": "pems_bay_highway_corridor",
            "numSensors": self.num_nodes,
            "sensorIds": self.sensor_ids,
            "horizonsMin": self.horizons_min,
            "predictionsMph": np.round(pred_mph[0], 2).tolist(),
            "spatialEmbeddingShape": list(emb[0].shape),
            "inferenceTimeMs": round(elapsed_ms, 3),
        }


def build_highway_spatial_snapshot_features(x_norm: np.ndarray) -> np.ndarray:
    """Extracts 3 per-node spatial snapshot features from normalized history (B, T, N):
    [last_speed_norm, delta_5m_norm, rolling_std_6steps_norm].
    """
    last_spd = x_norm[:, -1, :]
    delta_5m = x_norm[:, -1, :] - x_norm[:, -2, :]
    roll_std = x_norm[:, -6:, :].std(axis=1)
    return np.stack([last_spd, delta_5m, roll_std], axis=-1).astype(np.float32)


GRID_2X2_JUNCTIONS = ["J0", "J1", "J2", "J3"]
GRID_2X2_NEIGHBORS = {
    "J0": ["J1", "J2"],
    "J1": ["J0", "J3"],
    "J2": ["J0", "J3"],
    "J3": ["J1", "J2"],
}


def build_grid_2x2_normalized_adjacency() -> torch.Tensor:
    """4x4 normalized inter-intersection adjacency for the 2x2 urban grid [J0, J1, J2, J3]."""
    adj = np.array(
        [
            [1.0, 1.0, 1.0, 0.0],
            [1.0, 1.0, 0.0, 1.0],
            [1.0, 0.0, 1.0, 1.0],
            [0.0, 1.0, 1.0, 1.0],
        ],
        dtype=np.float32,
    )
    deg = adj.sum(axis=1)
    d_inv_sqrt = np.diag(1.0 / np.sqrt(deg))
    return torch.tensor(d_inv_sqrt @ adj @ d_inv_sqrt, dtype=torch.float32)


class MultiIntersectionGridGNN(nn.Module):
    """Inter-Intersection 2-Layer Graph Convolutional Message-Passing Encoder for MARL."""

    def __init__(self, in_dim: int = 8, hidden_dim: int = 32, out_dim: int = 8):
        super().__init__()
        self.register_buffer("norm_adj", build_grid_2x2_normalized_adjacency())
        self.lin1 = nn.Linear(in_dim, hidden_dim)
        self.lin2 = nn.Linear(hidden_dim, out_dim)
        self.spillback_head = nn.Linear(out_dim, 2)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if x.dim() == 2:
            h1 = F.leaky_relu(self.norm_adj @ self.lin1(x), 0.05)
            h2 = torch.tanh(self.norm_adj @ self.lin2(h1))
            pred_q = torch.sigmoid(self.spillback_head(h2))
            return h2, pred_q
        h1 = F.leaky_relu(torch.matmul(self.norm_adj, self.lin1(x)), 0.05)
        h2 = torch.tanh(torch.matmul(self.norm_adj, self.lin2(h1)))
        pred_q = torch.sigmoid(self.spillback_head(h2))
        return h2, pred_q


def build_corridor_node_features(x_norm: np.ndarray) -> np.ndarray:
    """Computes causal 4-D per-node features strictly from past history (B, T, N):
    [last_speed_norm, delta_5m_norm, rolling_mean_6_norm, rolling_std_6_norm].
    Zero future information ever enters these features.
    """
    last_spd = x_norm[:, -1, :]
    delta_5m = x_norm[:, -1, :] - x_norm[:, -2, :]
    roll_mean_6 = x_norm[:, -6:, :].mean(axis=1)
    roll_std_6 = x_norm[:, -6:, :].std(axis=1)
    return np.stack([last_spd, delta_5m, roll_mean_6, roll_std_6], axis=-1).astype(np.float32)


def normalize_sparse_graph(
    num_nodes: int,
    edge_index: torch.Tensor,
    edge_weight: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Builds D^{-1/2} (W + I) D^{-1/2} dense & COO normalized buffers from (edge_index, edge_weight)."""
    adj = torch.eye(num_nodes, dtype=torch.float32)
    src, dst = edge_index[0].long(), edge_index[1].long()
    adj[src, dst] = edge_weight.float()
    adj[dst, src] = edge_weight.float()
    deg = adj.sum(dim=1).clamp(min=1e-6)
    d_inv_sqrt = deg.pow(-0.5)
    norm_adj = d_inv_sqrt.unsqueeze(1) * adj * d_inv_sqrt.unsqueeze(0)
    nz = torch.nonzero(norm_adj > 0, as_tuple=False).t().contiguous()
    nz_w = norm_adj[nz[0], nz[1]].contiguous()
    return norm_adj, nz, nz_w


class Phase3SpatialGCN(nn.Module):
    """Phase 3 2-Layer Graph Convolutional Network (GCN) for PEMS-BAY sensor speed forecasting.

    Uses causal per-node traffic features, fixed Phase 1 graph message passing (PyG GCNConv),
    LeakyReLU nonlinearities, Dropout, and linear output projection.
    """

    def __init__(
        self,
        num_nodes: int = 16,
        in_features: int = 4,
        hidden_dim: int = 64,
        num_horizons: int = 4,
        dropout: float = 0.15,
        edge_index: Optional[torch.Tensor] = None,
        edge_weight: Optional[torch.Tensor] = None,
    ) -> None:
        super().__init__()
        self.num_nodes = num_nodes
        self.in_features = in_features
        self.hidden_dim = hidden_dim
        self.num_horizons = num_horizons
        self.dropout_p = dropout

        if edge_index is None or edge_weight is None:
            idx = torch.arange(num_nodes, dtype=torch.long)
            edge_index = torch.stack([idx, idx], dim=0)
            edge_weight = torch.ones(num_nodes, dtype=torch.float32)

        norm_adj, norm_ei, norm_ew = normalize_sparse_graph(num_nodes, edge_index, edge_weight)
        self.register_buffer("edge_index", edge_index.long())
        self.register_buffer("edge_weight", edge_weight.float())
        self.register_buffer("norm_adj", norm_adj)
        self.register_buffer("norm_edge_index", norm_ei)
        self.register_buffer("norm_edge_weight", norm_ew)

        if HAS_PYG:
            self.conv1 = GCNConv(in_features, hidden_dim, add_self_loops=False, normalize=False)
            self.conv2 = GCNConv(hidden_dim, hidden_dim, add_self_loops=False, normalize=False)
        else:
            self.lin1 = nn.Linear(in_features, hidden_dim)
            self.lin2 = nn.Linear(hidden_dim, hidden_dim)

        self.drop = nn.Dropout(dropout)
        self.proj = nn.Linear(hidden_dim, num_horizons)
        nn.init.zeros_(self.proj.bias)
        nn.init.normal_(self.proj.weight, std=0.01)

    def _gcn_layer(self, conv: Any, lin_fallback: Optional[nn.Linear], x: torch.Tensor) -> torch.Tensor:
        if HAS_PYG:
            if x.dim() == 2:
                return conv(x, self.norm_edge_index, edge_weight=self.norm_edge_weight)
            return torch.matmul(self.norm_adj, conv.lin(x)) + conv.bias
        assert lin_fallback is not None
        return torch.matmul(self.norm_adj, lin_fallback(x))

    def encode(self, x_node: torch.Tensor) -> torch.Tensor:
        c1 = self.conv1 if HAS_PYG else None
        l1 = None if HAS_PYG else self.lin1
        c2 = self.conv2 if HAS_PYG else None
        l2 = None if HAS_PYG else self.lin2

        h1 = F.leaky_relu(self._gcn_layer(c1, l1, x_node), 0.05)
        h1 = self.drop(h1)
        h2 = F.leaky_relu(self._gcn_layer(c2, l2, h1), 0.05)
        return self.drop(h2)

    def forward(self, x_node: torch.Tensor) -> torch.Tensor:
        emb = self.encode(x_node)
        base = x_node[..., :1]
        return base + self.proj(emb)


class Phase3SpatioTemporalLSTMGCN(nn.Module):
    """Phase 3 Spatial-Temporal Model combining weighted GCN representations + 2-Layer LSTM.

    For every window x: (B, T, N):
      1. Spatial GCNConv computes per-timestep neighborhood context: (B, T, N, gnn_dim).
      2. Concatenates normalized raw speed + spatial context -> (B, T, N, 1 + gnn_dim).
      3. Per-node 2-layer LSTM models temporal evolution across T steps -> (B*N, lstm_hidden).
      4. Dropout + Linear projection predicts delta speeds across H horizons (+ residual skip).
    """

    def __init__(
        self,
        num_nodes: int = 16,
        gnn_dim: int = 32,
        lstm_hidden: int = 64,
        num_layers: int = 2,
        num_horizons: int = 4,
        dropout: float = 0.15,
        edge_index: Optional[torch.Tensor] = None,
        edge_weight: Optional[torch.Tensor] = None,
    ) -> None:
        super().__init__()
        self.num_nodes = num_nodes
        self.gnn_dim = gnn_dim
        self.lstm_hidden = lstm_hidden
        self.num_layers = num_layers
        self.num_horizons = num_horizons
        self.dropout_p = dropout

        if edge_index is None or edge_weight is None:
            idx = torch.arange(num_nodes, dtype=torch.long)
            edge_index = torch.stack([idx, idx], dim=0)
            edge_weight = torch.ones(num_nodes, dtype=torch.float32)

        norm_adj, norm_ei, norm_ew = normalize_sparse_graph(num_nodes, edge_index, edge_weight)
        self.register_buffer("edge_index", edge_index.long())
        self.register_buffer("edge_weight", edge_weight.float())
        self.register_buffer("norm_adj", norm_adj)
        self.register_buffer("norm_edge_index", norm_ei)
        self.register_buffer("norm_edge_weight", norm_ew)

        if HAS_PYG:
            self.spatial_conv = GCNConv(1, gnn_dim, add_self_loops=False, normalize=False)
        else:
            self.spatial_lin = nn.Linear(1, gnn_dim)

        self.spatial_drop = nn.Dropout(dropout)
        self.lstm = nn.LSTM(
            input_size=1 + gnn_dim,
            hidden_size=lstm_hidden,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.out_drop = nn.Dropout(dropout)
        self.proj = nn.Linear(lstm_hidden, num_horizons)
        nn.init.zeros_(self.proj.bias)
        nn.init.normal_(self.proj.weight, std=0.01)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, N)
        bsz, seq_len, n_nodes = x.shape
        x_in = x.unsqueeze(-1)  # (B, T, N, 1)
        if HAS_PYG:
            g_feat = torch.matmul(self.norm_adj, self.spatial_conv.lin(x_in)) + self.spatial_conv.bias
        else:
            g_feat = torch.matmul(self.norm_adj, self.spatial_lin(x_in))
        g_feat = self.spatial_drop(F.leaky_relu(g_feat, 0.05))  # (B, T, N, gnn_dim)

        fused = torch.cat([x_in, g_feat], dim=-1)  # (B, T, N, 1 + gnn_dim)
        seq_in = fused.permute(0, 2, 1, 3).reshape(bsz * n_nodes, seq_len, 1 + self.gnn_dim)
        lstm_out, _ = self.lstm(seq_in)
        feat = self.out_drop(lstm_out[:, -1, :])
        delta = self.proj(feat).reshape(bsz, n_nodes, self.num_horizons)
        return x[:, -1, :].unsqueeze(-1) + delta


class Phase3CorridorGNNInferenceService:
    """Loads validated Phase 3 GCN or LSTM+GCN checkpoint guaranteeing identical graph usage."""

    def __init__(self, checkpoint_path: str = "models/checkpoints/pems_bay_phase3_lstm_gcn.pt") -> None:
        if not os.path.exists(checkpoint_path):
            raise FileNotFoundError(f"Phase 3 GNN checkpoint not found at '{checkpoint_path}'.")
        payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        self.meta: Dict[str, Any] = dict(payload.get("metadata", {}))
        if not self.meta.get("trained", False):
            raise RuntimeError(f"Checkpoint '{checkpoint_path}' is not marked as trained.")

        self.model_type = str(self.meta.get("model_type", "lstm_gcn"))
        self.sensor_ids = [int(s) for s in payload["sensor_ids"]]
        self.horizons_min = [int(h) for h in payload["horizons_min"]]
        self.train_mean = np.asarray(payload["train_mean"], dtype=np.float32)
        self.train_std = np.asarray(payload["train_std"], dtype=np.float32)
        self.seq_len = int(self.meta.get("seq_len", 12))
        self.num_nodes = len(self.sensor_ids)

        edge_index = torch.tensor(payload["edge_index"], dtype=torch.long)
        edge_weight = torch.tensor(payload["edge_weight"], dtype=torch.float32)

        if self.model_type == "gcn":
            self.model: nn.Module = Phase3SpatialGCN(
                num_nodes=self.num_nodes,
                in_features=int(self.meta.get("in_features", 4)),
                hidden_dim=int(self.meta.get("hidden_dim", 64)),
                num_horizons=len(self.horizons_min),
                dropout=float(self.meta.get("dropout", 0.15)),
                edge_index=edge_index,
                edge_weight=edge_weight,
            )
        else:
            self.model = Phase3SpatioTemporalLSTMGCN(
                num_nodes=self.num_nodes,
                gnn_dim=int(self.meta.get("gnn_dim", 32)),
                lstm_hidden=int(self.meta.get("lstm_hidden", 64)),
                num_layers=int(self.meta.get("num_layers", 2)),
                num_horizons=len(self.horizons_min),
                dropout=float(self.meta.get("dropout", 0.15)),
                edge_index=edge_index,
                edge_weight=edge_weight,
            )
        self.model.load_state_dict(payload["state_dict"])
        self.model.eval()
        self.edge_index = self.model.edge_index
        self.edge_weight = self.model.edge_weight
        self.norm_adj = self.model.norm_adj

    def predict_from_history(self, speed_history_mph: Any) -> Dict[str, Any]:
        t0 = time.perf_counter()
        arr = np.asarray(speed_history_mph, dtype=np.float32)
        if arr.ndim == 2:
            arr = arr[None, :, :]
        if arr.ndim != 3 or arr.shape[1] != self.seq_len or arr.shape[2] != self.num_nodes:
            raise ValueError(
                f"Expected history shape (T={self.seq_len}, N={self.num_nodes}); got {tuple(arr.shape)}"
            )
        if not np.isfinite(arr).all():
            raise ValueError("Input contains NaN or Inf values.")

        x_norm = (arr - self.train_mean[None, :, :]) / self.train_std[None, :, :]
        with torch.no_grad():
            if self.model_type == "gcn":
                x_in = torch.tensor(build_corridor_node_features(x_norm), dtype=torch.float32)
            else:
                x_in = torch.tensor(x_norm, dtype=torch.float32)
            pred_norm = self.model(x_in).numpy()

        pred_mph = np.clip(pred_norm * self.train_std[:, :, None] + self.train_mean[:, :, None], 0.0, None)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "modelType": self.model_type,
            "numSensors": self.num_nodes,
            "sensorIds": self.sensor_ids,
            "horizonsMin": self.horizons_min,
            "predictionsMph": np.round(pred_mph[0], 2).tolist() if pred_mph.shape[0] == 1 else np.round(pred_mph, 2).tolist(),
            "meanCorridorSpeedMph": [round(float(pred_mph[0, :, i].mean()), 2) for i in range(len(self.horizons_min))],
            "inferenceTimeMs": round(elapsed_ms, 3),
        }
