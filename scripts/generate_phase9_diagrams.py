"""Generate publication-quality IEEE architecture and fusion diagrams for Phase 9."""

from __future__ import annotations

import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch


plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.5,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})


def _box(
    ax,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    subtitle: str = "",
    fc: str = "#f8fafc",
    ec: str = "#334155",
    title_color: str = "#0f172a",
    lw: float = 1.4,
    tfs: float = 9.0,
    sfs: float = 7.4,
) -> None:
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.004,rounding_size=0.015",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        zorder=3,
    )
    ax.add_patch(patch)
    if subtitle:
        ax.text(
            x + w / 2,
            y + h * 0.67,
            title,
            ha="center",
            va="center",
            fontsize=tfs,
            fontweight="bold",
            color=title_color,
            zorder=4,
        )
        ax.text(
            x + w / 2,
            y + h * 0.28,
            subtitle,
            ha="center",
            va="center",
            fontsize=sfs,
            color="#334155",
            zorder=4,
        )
    else:
        ax.text(
            x + w / 2,
            y + h / 2,
            title,
            ha="center",
            va="center",
            fontsize=tfs,
            fontweight="bold",
            color=title_color,
            zorder=4,
        )


def _arrow(
    ax,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    label: str = "",
    color: str = "#334155",
    rad: float = 0.0,
    lx: float | None = None,
    ly: float | None = None,
) -> None:
    ax.annotate(
        "",
        xy=(x1, y1),
        xytext=(x0, y0),
        arrowprops=dict(
            arrowstyle="-|>,head_length=0.55,head_width=0.32",
            color=color,
            lw=1.45,
            connectionstyle=f"arc3,rad={rad}",
            shrinkA=1,
            shrinkB=1,
        ),
        zorder=2,
    )
    if label:
        mx = lx if lx is not None else (x0 + x1) / 2.0
        my = ly if ly is not None else ((y0 + y1) / 2.0 + (0.025 if abs(y1 - y0) < 0.04 else 0.0))
        ax.text(
            mx,
            my,
            label,
            ha="center",
            va="center",
            fontsize=7.2,
            fontweight="semibold",
            color=color,
            bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.92),
            zorder=5,
        )


def draw_system_architecture() -> None:
    fig, ax = plt.subplots(figsize=(13.5, 7.2))
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    ax.text(
        0.5,
        0.968,
        "NexusTwin ITS: Decoupled Forecasting & Closed-Loop Digital Twin Signal Control Architecture",
        ha="center",
        va="center",
        fontsize=12.0,
        fontweight="bold",
        color="#0f172a",
    )

    # Top Domain: Highway Forecasting (Decoupled PeMS-BAY)
    hw_bg = FancyBboxPatch(
        (0.015, 0.725), 0.97, 0.21,
        boxstyle="round,pad=0.005,rounding_size=0.018",
        facecolor="#eff6ff", edgecolor="#93c5fd", linewidth=1.2, linestyle="--", zorder=1
    )
    ax.add_patch(hw_bg)
    ax.text(
        0.03,
        0.910,
        "A. Decoupled Highway Speed Forecasting Domain (California PeMS-BAY · 70/10/20 Chronological Split)",
        fontsize=8.8,
        fontweight="bold",
        color="#1e3a8a",
        va="center",
        zorder=4,
    )

    _box(ax, 0.03, 0.75, 0.19, 0.13, "PeMS-BAY Raw Traces", "52,116 steps × 325 sensors (5 min)\nCausal ffill dropouts + Z-score", fc="#ffffff", ec="#2563eb")
    _box(ax, 0.28, 0.75, 0.20, 0.13, "Haversine Sensor Graph", "16 corridor sensors (90 dir. edges)\nσ=4.0 km, r=8.0 km kernel", fc="#ffffff", ec="#2563eb")
    _box(ax, 0.54, 0.75, 0.20, 0.13, "Phase 2/3 Predictors", "TrafficSpeedLSTM (2L, H=96)\nGCN & LSTM+GCN (GCNConv→LSTM)", fc="#dbeafe", ec="#1d4ed8")
    _box(ax, 0.80, 0.75, 0.17, 0.13, "Multi-Horizon Eval", "5, 15, 30, 60 min speed (mph)\nMAE, RMSE, MAPE, R²", fc="#ffffff", ec="#2563eb")
    _arrow(ax, 0.22, 0.815, 0.28, 0.815, "aligned IDs", "#1d4ed8", ly=0.842)
    _arrow(ax, 0.48, 0.815, 0.54, 0.815, "norm_adj", "#1d4ed8", ly=0.842)
    _arrow(ax, 0.74, 0.815, 0.80, 0.815, "10,400 test", "#1d4ed8", ly=0.842)

    # Bottom Domain: Closed-Loop Intersection Digital Twin
    dt_bg = FancyBboxPatch(
        (0.015, 0.025), 0.97, 0.67,
        boxstyle="round,pad=0.005,rounding_size=0.018",
        facecolor="#f8fafc", edgecolor="#cbd5e1", linewidth=1.2, zorder=1
    )
    ax.add_patch(dt_bg)
    ax.text(
        0.03,
        0.670,
        "B. Closed-Loop Intersection Control & Digital Twin Simulation Domain (Eclipse SUMO 1.27.1 + TraCI)",
        fontsize=8.8,
        fontweight="bold",
        color="#0f172a",
        va="center",
        zorder=4,
    )

    _box(ax, 0.03, 0.435, 0.205, 0.175, "Eclipse SUMO 1.27.1\n& TraCI Physics", "4-way J0 (N/S/E/W, 13.89 m/s)\nHBEFA3: CO2, NOx, PMx, Fuel", fc="#ecfdf5", ec="#059669")
    _box(ax, 0.03, 0.205, 0.205, 0.165, "Dynamic Scenario Layer", "Weather (Clear / Rain / Fog)\nEV Preempt + Demand [0.5x–2.0x]", fc="#fff7ed", ec="#ea580c")

    _box(ax, 0.295, 0.505, 0.215, 0.115, "Causal SUMO LSTM", "6×2s history (≤ t) → L_t (6-D)\n+5s/+15s speed & queues", fc="#fef3c7", ec="#d97706")
    _box(ax, 0.295, 0.36, 0.215, 0.115, "5-Node Intersection GNN", "J0, N_in, S_in, E_in, W_in (5×5)\n2-Layer GCNConv → G_t (4-D)", fc="#ede9fe", ec="#7c3aed")
    _box(ax, 0.295, 0.215, 0.215, 0.115, "Core TraCI State X_t", "11-D: counts, queues, waits,\nspeed, occ, phase & timer", fc="#ffffff", ec="#475569")

    _box(ax, 0.56, 0.365, 0.165, 0.16, "Feature Fusion\nS_t ∈ ℝ^d", "11D (PPO) | 15D (GNN)\n17D (LSTM) | 21D (Full)", fc="#e0f2fe", ec="#0284c7")
    _box(ax, 0.56, 0.18, 0.165, 0.14, "Clipped PPO &\nSafety Mask", "ε=0.2, GAE λ=0.95\nt_min≥8s, 3sY+1sAllRed", fc="#fee2e2", ec="#dc2626")

    _box(ax, 0.78, 0.435, 0.19, 0.175, "FastAPI + WebSocket\n(/ws/simulation)", "Real-time JSON frames, REST\n/api/predict, SQLite logs", fc="#f1f5f9", ec="#334155")
    _box(ax, 0.78, 0.185, 0.19, 0.175, "React + Three.js\n3D Digital Twin UI", "10 interactive views, 3D vehicles,\nSync & latency telemetry", fc="#ecfeff", ec="#0891b2")

    _box(
        ax,
        0.265,
        0.045,
        0.49,
        0.095,
        "Safe Signal Execution & Multi-Objective Normalized Reward R_t",
        "R_t = -w_q·min(2, q/16) - w_w(w/30 + clip(Δw/60)) + w_tp·min(2, ΔTP/4) - w_sw·I_sw",
        fc="#f0fdf4",
        ec="#16a34a",
        sfs=7.1,
    )

    # Orthogonal / routed arrows cleanly avoiding box interiors
    _arrow(ax, 0.132, 0.37, 0.132, 0.435, "physics", "#ea580c", lx=0.088, ly=0.402)
    _arrow(ax, 0.235, 0.555, 0.295, 0.562, "", "#d97706")
    _arrow(ax, 0.235, 0.515, 0.295, 0.418, "", "#7c3aed")
    _arrow(ax, 0.235, 0.470, 0.295, 0.275, "", "#475569")

    _arrow(ax, 0.51, 0.562, 0.56, 0.475, "", "#d97706")
    _arrow(ax, 0.51, 0.418, 0.56, 0.445, "", "#7c3aed")
    _arrow(ax, 0.51, 0.275, 0.56, 0.405, "", "#475569")

    _arrow(ax, 0.642, 0.365, 0.642, 0.32, "S_t", "#0284c7", lx=0.662, ly=0.343)
    _arrow(ax, 0.642, 0.18, 0.642, 0.14, "a_t", "#dc2626", lx=0.662, ly=0.16)

    # Clean route along bottom corridor back into SUMO (under Scenario Layer)
    ax.plot([0.265, 0.022, 0.022], [0.092, 0.092, 0.52], color="#16a34a", lw=1.45, zorder=2)
    _arrow(ax, 0.022, 0.52, 0.03, 0.52, "", "#16a34a")
    ax.text(0.14, 0.106, "Safe Phase Action {0: KEEP, 1: SWITCH}", ha="center", va="center",
            fontsize=7.2, fontweight="semibold", color="#16a34a",
            bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.92), zorder=5)

    # Clean route along top of Panel B from SUMO -> FastAPI (above Causal LSTM)
    ax.plot([0.132, 0.132, 0.875, 0.875], [0.61, 0.642, 0.642, 0.61], color="#059669", lw=1.45, zorder=2)
    _arrow(ax, 0.875, 0.625, 0.875, 0.61, "", "#059669")
    ax.text(0.50, 0.642, "TraCI Live Telemetry & HBEFA3 Emissions", ha="center", va="center",
            fontsize=7.2, fontweight="semibold", color="#059669",
            bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.92), zorder=5)

    _arrow(ax, 0.725, 0.455, 0.78, 0.495, "L_t, G_t", "#0284c7", lx=0.752, ly=0.50)
    _arrow(ax, 0.875, 0.435, 0.875, 0.36, "WS 10 Hz", "#0891b2", lx=0.912, ly=0.398)

    os.makedirs("plots", exist_ok=True)
    fig.savefig("plots/ieee_arch1_system_digital_twin.png", dpi=300)
    fig.savefig("plots/ieee_arch1_system_digital_twin.svg")
    plt.close(fig)


def draw_neural_fusion_architecture() -> None:
    fig, ax = plt.subplots(figsize=(13.5, 5.8))
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    ax.text(
        0.5,
        0.96,
        "Neural Network Topology: (A) Spatio-Temporal Highway LSTM+GCN vs (B) Safe Fused Intersection Actor-Critic",
        ha="center",
        va="center",
        fontsize=11.5,
        fontweight="bold",
        color="#0f172a",
    )

    # Panel A
    p1 = FancyBboxPatch((0.015, 0.525), 0.97, 0.38, boxstyle="round,pad=0.005,rounding_size=0.018",
                        facecolor="#f8fafc", edgecolor="#94a3b8", linewidth=1.2, zorder=1)
    ax.add_patch(p1)
    ax.text(0.03, 0.88, "(A) Phase 3 Spatio-Temporal LSTM+GCN Predictor (Phase3SpatioTemporalLSTMGCN · PeMS-BAY)",
            fontsize=9.2, fontweight="bold", color="#1e3a8a", va="center", zorder=4)

    _box(ax, 0.03, 0.60, 0.14, 0.19, "Input Window X", "(B, T=12, N=16)\nZ-score speed", fc="#ffffff", ec="#334155")
    _box(ax, 0.215, 0.70, 0.185, 0.135, "Per-Step GCNConv", "Â = D^-½ A_w D^-½\n1 → 32 · LeakyReLU+Drop", fc="#dbeafe", ec="#2563eb")
    _box(ax, 0.215, 0.56, 0.185, 0.10, "Identity Skip Branch", "Raw Speed (B, 12, 16, 1)", fc="#f1f5f9", ec="#64748b")
    _box(ax, 0.445, 0.60, 0.155, 0.19, "Concat & Reshape", "[x_in || g_feat]\n(B·16, 12, 33)", fc="#e0f2fe", ec="#0284c7")
    _box(ax, 0.64, 0.60, 0.155, 0.19, "2-Layer Node LSTM", "input=33, hidden=64\nnum_layers=2, drop=0.15", fc="#fef3c7", ec="#d97706")
    _box(ax, 0.835, 0.60, 0.135, 0.19, "Residual Forecast", "x[:, -1] + Linear(64→4)\n+5, 15, 30, 60 min", fc="#dcfce7", ec="#16a34a")

    _arrow(ax, 0.17, 0.73, 0.215, 0.765, "", "#2563eb")
    _arrow(ax, 0.17, 0.65, 0.215, 0.61, "", "#64748b")
    _arrow(ax, 0.40, 0.765, 0.445, 0.72, "", "#2563eb")
    _arrow(ax, 0.40, 0.61, 0.445, 0.675, "", "#64748b")
    _arrow(ax, 0.60, 0.695, 0.64, 0.695, "", "#0284c7")
    _arrow(ax, 0.795, 0.695, 0.835, 0.695, "", "#d97706")

    # Panel B
    p2 = FancyBboxPatch((0.015, 0.04), 0.97, 0.44, boxstyle="round,pad=0.005,rounding_size=0.018",
                        facecolor="#f8fafc", edgecolor="#94a3b8", linewidth=1.2, zorder=1)
    ax.add_patch(p2)
    ax.text(0.03, 0.455, "(B) Phase 5 Prediction-Aware Graph PPO Controller (SUMO 4-Way Intersection J0)",
            fontsize=9.2, fontweight="bold", color="#7c2d12", va="center", zorder=4)

    _box(ax, 0.03, 0.32, 0.225, 0.105, "Core State X_t (11-D)", "counts, queues, waits, speed, occ, φ, t_g", fc="#ffffff", ec="#475569", sfs=7.1)
    _box(ax, 0.03, 0.195, 0.225, 0.105, "Causal LSTM L_t (6-D)", "(6,7)→H=48→ +5s/+15s spd & NS/EW q", fc="#fef3c7", ec="#d97706", sfs=7.1)
    _box(ax, 0.03, 0.07, 0.225, 0.105, "5-Node GNN G_t (4-D)", "GCNConv(5→24→8) on J0..W_in → tanh", fc="#ede9fe", ec="#7c3aed", sfs=7.1)

    _box(ax, 0.30, 0.165, 0.15, 0.18, "Fused Vector S_t", "S_t = [X_t || L_t || G_t]\nclip(S_t, -2, 2) ∈ ℝ^21", fc="#e0f2fe", ec="#0284c7")
    _box(ax, 0.495, 0.27, 0.17, 0.14, "PPO Actor π_θ(a|S_t)", "Linear(21→64→64→2)\nTanh · Orthog. Init", fc="#fee2e2", ec="#dc2626")
    _box(ax, 0.495, 0.085, 0.17, 0.14, "PPO Critic V_φ(S_t)", "Linear(21→64→64→1)\nSmooth L1 Value Loss", fc="#ffedd5", ec="#ea580c")
    _box(ax, 0.715, 0.27, 0.135, 0.14, "Min-Green Mask", "If t_g < 8.0 s:\nlogit[1] ← -1e9", fc="#fef9c3", ec="#ca8a04")
    _box(ax, 0.885, 0.175, 0.085, 0.18, "Safe SUMO\nSignal FSM", "KEEP / SWITCH\n(3sY + 1sAR)", fc="#dcfce7", ec="#16a34a", tfs=8.5, sfs=6.9)

    _arrow(ax, 0.255, 0.37, 0.30, 0.285, "", "#475569")
    _arrow(ax, 0.255, 0.248, 0.30, 0.255, "", "#d97706")
    _arrow(ax, 0.255, 0.122, 0.30, 0.225, "", "#7c3aed")

    _arrow(ax, 0.45, 0.285, 0.495, 0.34, "", "#0284c7")
    _arrow(ax, 0.45, 0.215, 0.495, 0.155, "", "#0284c7")
    _arrow(ax, 0.665, 0.34, 0.715, 0.34, "logits", "#dc2626", lx=0.69, ly=0.365)
    _arrow(ax, 0.85, 0.34, 0.885, 0.285, "a_t", "#16a34a", lx=0.868, ly=0.34)

    fig.savefig("plots/ieee_arch2_spatiotemporal_fusion.png", dpi=300)
    fig.savefig("plots/ieee_arch2_spatiotemporal_fusion.svg")
    plt.close(fig)


if __name__ == "__main__":
    draw_system_architecture()
    draw_neural_fusion_architecture()
    print("Regenerated ieee_arch1_system_digital_twin and ieee_arch2_spatiotemporal_fusion (PNG + SVG).")
