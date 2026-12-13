"""Phase 1 — Task 3: PEMS-BAY Sensor Graph Construction & Connectivity Audit.

Builds spatial graph artifacts exclusively from verified sensor coordinates in
`data/PEMS-BAY-META.csv` aligned 1:1 with `data/PEMS-BAY.csv` column order.
Never fabricates missing coordinates or distances.

Outputs:
  - data/processed/phase1_pems_bay_sensor_graph.npz
  - data/manifests/pems_bay_graph_manifest.json
  - experiments/dataset_quality/pems_bay_graph_connectivity.json
  - experiments/dataset_quality/SENSOR_GRAPH_REPORT.md
"""

from __future__ import annotations

import json
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
PROCESSED_DIR = DATA_DIR / "processed"
MANIFESTS_DIR = DATA_DIR / "manifests"
QUALITY_DIR = ROOT_DIR / "experiments" / "dataset_quality"


def haversine_km_matrix(lats: np.ndarray, lons: np.ndarray) -> np.ndarray:
    """Computes symmetric (N, N) great-circle distance matrix in kilometers."""
    r = 6371.0
    lat_r = np.radians(lats)[:, None]
    lon_r = np.radians(lons)[:, None]
    dlat = lat_r - lat_r.T
    dlon = lon_r - lon_r.T
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat_r) * np.cos(lat_r.T) * (np.sin(dlon / 2.0) ** 2)
    dist = 2.0 * r * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))
    np.fill_diagonal(dist, 0.0)
    return dist.astype(np.float32)


def _connected_components(adj_binary: np.ndarray) -> List[int]:
    n = adj_binary.shape[0]
    visited = np.zeros(n, dtype=bool)
    comp_sizes: List[int] = []
    for start in range(n):
        if visited[start]:
            continue
        q = deque([start])
        visited[start] = True
        size = 0
        while q:
            u = q.popleft()
            size += 1
            neighbors = np.flatnonzero(adj_binary[u] > 0)
            for v in neighbors:
                if not visited[v]:
                    visited[v] = True
                    q.append(int(v))
        comp_sizes.append(size)
    return sorted(comp_sizes, reverse=True)


def build_pems_bay_sensor_graph(radius_km: float = 8.0, sigma_km: float = 4.0) -> Dict[str, Any]:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    MANIFESTS_DIR.mkdir(parents=True, exist_ok=True)
    QUALITY_DIR.mkdir(parents=True, exist_ok=True)

    header_cols = pd.read_csv(DATA_DIR / "PEMS-BAY.csv", nrows=0).columns.tolist()[1:]
    csv_sensor_ids = [int(c) for c in header_cols]

    meta_raw = pd.read_csv(DATA_DIR / "PEMS-BAY-META.csv")
    # Verify zero fabricated coordinates & exact ID coverage
    missing_ids = [sid for sid in csv_sensor_ids if sid not in set(meta_raw["sensor_id"].astype(int))]
    if missing_ids:
        raise ValueError(f"Missing sensor metadata for {len(missing_ids)} PEMS-BAY IDs: {missing_ids[:5]}")

    meta = meta_raw.set_index("sensor_id").loc[csv_sensor_ids].reset_index()
    if meta["Latitude"].isna().any() or meta["Longitude"].isna().any():
        raise ValueError("Missing Latitude/Longitude found; refusing to fabricate coordinates.")

    lats = meta["Latitude"].to_numpy(dtype=np.float64)
    lons = meta["Longitude"].to_numpy(dtype=np.float64)
    if not ((-90.0 <= lats).all() and (lats <= 90.0).all() and (-180.0 <= lons).all() and (lons <= 180.0).all()):
        raise ValueError("Out-of-range WGS84 coordinates detected in PEMS-BAY-META.csv")

    dist_km = haversine_km_matrix(lats, lons)

    # Binary adjacency excluding self-loops inside radius_km
    adj_binary = ((dist_km > 0.0) & (dist_km <= radius_km)).astype(np.float32)
    # Gaussian kernel weighted adjacency W_ij = exp(-d_ij^2 / sigma_km^2) for edges inside radius_km
    adj_weighted = np.where(
        adj_binary > 0.0,
        np.exp(-(dist_km.astype(np.float64) ** 2) / (sigma_km ** 2)),
        0.0,
    ).astype(np.float32)

    # Symmetric normalized adjacency A_hat = D^{-1/2} (W + I) D^{-1/2}
    w_plus_i = adj_weighted + np.eye(len(csv_sensor_ids), dtype=np.float32)
    deg = w_plus_i.sum(axis=1)
    d_inv_sqrt = np.diag(1.0 / np.sqrt(np.clip(deg, 1e-6, None))).astype(np.float32)
    norm_adj = (d_inv_sqrt @ w_plus_i @ d_inv_sqrt).astype(np.float32)

    # Sensor ID <-> Index Mapping
    sensor_to_idx = {str(sid): idx for idx, sid in enumerate(csv_sensor_ids)}

    # Connectivity statistics & radius sweep diagnostics
    degrees = adj_binary.sum(axis=1).astype(int)
    comps = _connected_components(adj_binary)
    off_diag_dists = dist_km[np.triu_indices(len(csv_sensor_ids), k=1)]
    threshold_sweep = []
    for rad in (2.0, 4.0, 6.0, 8.0, 10.0, 12.0):
        ab = ((dist_km > 0.0) & (dist_km <= rad)).astype(np.float32)
        c_s = _connected_components(ab)
        d_s = ab.sum(axis=1)
        threshold_sweep.append(
            {
                "radius_km": rad,
                "undirected_edges": int(ab.sum() // 2),
                "directed_edges_excl_self": int(ab.sum()),
                "connected_components": len(c_s),
                "largest_component_nodes": int(c_s[0]),
                "isolated_nodes": int(np.sum(d_s == 0)),
                "avg_degree": round(float(np.mean(d_s)), 2),
            }
        )

    np.savez_compressed(
        PROCESSED_DIR / "phase1_pems_bay_sensor_graph.npz",
        sensor_ids=np.array(csv_sensor_ids, dtype=np.int64),
        latitudes=lats.astype(np.float64),
        longitudes=lons.astype(np.float64),
        dist_km=dist_km,
        adj_binary=adj_binary,
        adj_weighted=adj_weighted,
        norm_adj=norm_adj,
    )

    graph_manifest = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "num_sensors": len(csv_sensor_ids),
        "radius_km": radius_km,
        "sigma_km": sigma_km,
        "sensor_order_matches_pems_csv": True,
        "coordinates_missing": 0,
        "coordinates_fabricated": False,
        "sensor_to_idx_sample": {str(sid): idx for idx, sid in enumerate(csv_sensor_ids[:10])},
        "sensor_to_idx": sensor_to_idx,
        "output_npz": "data/processed/phase1_pems_bay_sensor_graph.npz",
    }
    (MANIFESTS_DIR / "pems_bay_graph_manifest.json").write_text(json.dumps(graph_manifest, indent=2), encoding="utf-8")

    conn_report = {
        "generated_at_utc": graph_manifest["generated_at_utc"],
        "num_nodes": len(csv_sensor_ids),
        "radius_km": radius_km,
        "sigma_km": sigma_km,
        "directed_edges_excl_self": int(adj_binary.sum()),
        "undirected_edges_excl_self": int(adj_binary.sum() // 2),
        "graph_density": round(float(adj_binary.sum() / (len(csv_sensor_ids) * (len(csv_sensor_ids) - 1))), 4),
        "connected_components_count": len(comps),
        "component_sizes": comps,
        "isolated_nodes": int(np.sum(degrees == 0)),
        "degree_stats": {
            "min": int(degrees.min()),
            "median": float(np.median(degrees)),
            "mean": round(float(degrees.mean()), 2),
            "max": int(degrees.max()),
        },
        "pairwise_distance_km": {
            "min_nonzero": round(float(off_diag_dists[off_diag_dists > 0].min()), 4),
            "median": round(float(np.median(off_diag_dists)), 4),
            "mean": round(float(np.mean(off_diag_dists)), 4),
            "max": round(float(off_diag_dists.max()), 4),
        },
        "threshold_sweep": threshold_sweep,
    }
    (QUALITY_DIR / "pems_bay_graph_connectivity.json").write_text(json.dumps(conn_report, indent=2), encoding="utf-8")

    md = [
        "# PEMS-BAY Sensor Graph Connectivity Report",
        "",
        f"- **Nodes:** `{conn_report['num_nodes']}` (aligned 1:1 with `data/PEMS-BAY.csv` column order, `0` fabricated coordinates)",
        f"- **Selected Cutoff:** `radius_km = {radius_km} km`, Gaussian kernel `sigma_km = {sigma_km} km`",
        f"- **Edges (excl. self-loops):** `{conn_report['directed_edges_excl_self']:,}` directed (`{conn_report['undirected_edges_excl_self']:,}` undirected), density `{conn_report['graph_density']}`",
        f"- **Connectivity:** `{conn_report['connected_components_count']}` connected component(s) (sizes `{comps}`), `{conn_report['isolated_nodes']}` isolated nodes",
        f"- **Degree Stats:** min `{conn_report['degree_stats']['min']}`, median `{conn_report['degree_stats']['median']}`, mean `{conn_report['degree_stats']['mean']}`, max `{conn_report['degree_stats']['max']}`",
        f"- **Pairwise Haversine Distance:** min `{conn_report['pairwise_distance_km']['min_nonzero']} km`, median `{conn_report['pairwise_distance_km']['median']} km`, max `{conn_report['pairwise_distance_km']['max']} km`",
        "",
        "## Radius Sensitivity Sweep",
        "| Radius (km) | Undirected Edges | Connected Components | Largest Component | Isolated Nodes | Avg Degree |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for row in threshold_sweep:
        md.append(
            f"| {row['radius_km']} | {row['undirected_edges']:,} | {row['connected_components']} | {row['largest_component_nodes']} | {row['isolated_nodes']} | {row['avg_degree']} |"
        )
    (QUALITY_DIR / "SENSOR_GRAPH_REPORT.md").write_text("\n".join(md), encoding="utf-8")
    print("[Phase 1 Graph] Built 325x325 sensor distance, binary, weighted adjacency & connectivity report.")
    return conn_report


if __name__ == "__main__":
    build_pems_bay_sensor_graph()
