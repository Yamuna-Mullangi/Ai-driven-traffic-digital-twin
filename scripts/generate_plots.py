"""Generate IEEE-publication-quality SVG & PNG figures from genuine native SUMO & PEMS-BAY results."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))


def generate_all_plots() -> None:
    os.makedirs("plots", exist_ok=True)
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "axes.edgecolor": "#cbd5e1",
            "axes.linewidth": 0.8,
        }
    )

    bench_path = "results/native_sumo_benchmark.json"
    if os.path.exists(bench_path):
        with open(bench_path, "r", encoding="utf-8") as f:
            bench = json.load(f)
        rows = bench["summary"]

        # Figure 1: All 8 Mandatory Experiments — Avg Waiting Time (Mean +/- 95% CI) & CO2
        labels = [r["label"].replace(". ", ".\n") for r in rows]
        waits = [r["waiting_time_sec"]["mean"] for r in rows]
        wait_ci = [r["waiting_time_sec"]["ci95"] for r in rows]
        co2s = [r["co2_kg"]["mean"] for r in rows]
        co2_ci = [r["co2_kg"]["ci95"] for r in rows]
        evs = [r["ev_delay_sec"]["mean"] for r in rows]

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 4.8))
        x = np.arange(len(labels))
        colors = ["#64748b", "#0284c7", "#d97706", "#7c3aed", "#2563eb", "#0d9488", "#4f46e5", "#059669"]

        ax1.bar(x, waits, yerr=wait_ci, capsize=4, color=colors, edgecolor="#1e293b", linewidth=0.6)
        ax1.set_xticks(x)
        ax1.set_xticklabels(labels, fontsize=7.8, rotation=20, ha="right")
        ax1.set_ylabel("Average Waiting Time (s)")
        ax1.set_title("SUMO + TraCI 8-Controller Benchmark: Wait Time (Mean ± 95% CI)")
        ax1.grid(axis="y", linestyle="--", alpha=0.45)

        w_bar = 0.38
        ax2.bar(x - w_bar / 2, co2s, width=w_bar, yerr=co2_ci, capsize=3, label="CO2 (kg)", color="#334155")
        ax2_twin = ax2.twinx()
        ax2_twin.bar(x + w_bar / 2, evs, width=w_bar, label="EV Delay (s)", color="#dc2626", alpha=0.85)
        ax2.set_xticks(x)
        ax2.set_xticklabels(labels, fontsize=7.8, rotation=20, ha="right")
        ax2.set_ylabel("Cumulative CO2 Emissions (kg)", color="#334155")
        ax2_twin.set_ylabel("Emergency Vehicle Delay (s)", color="#dc2626")
        ax2.set_title("Environmental CO2 & Emergency Preemption Delay")
        ax2.grid(axis="y", linestyle="--", alpha=0.35)

        fig.tight_layout()
        fig.savefig("plots/fig1_controller_benchmark.svg", format="svg")
        fig.savefig("plots/fig1_controller_benchmark.png", dpi=220)
        plt.close(fig)

        # Figure 2: PPO Component Ablation Progression (Variants 4 -> 8)
        ab_rows = rows[3:]  # ppo, lstm_ppo, gnn_ppo, lstm_gnn_ppo, full_ppo
        ab_labels = [r["label"].split(". ", 1)[-1] for r in ab_rows]
        ab_wait = [r["waiting_time_sec"]["mean"] for r in ab_rows]
        ab_queue = [r["queue_length"]["mean"] for r in ab_rows]
        ab_tt = [r["travel_time_sec"]["mean"] for r in ab_rows]

        fig, ax = plt.subplots(figsize=(8.8, 4.4))
        xa = np.arange(len(ab_labels))
        ax.plot(xa, ab_wait, marker="o", linewidth=2.2, label="Avg Waiting Time (s)", color="#1d4ed8")
        ax.plot(xa, ab_queue, marker="s", linewidth=2.2, label="Avg Queue Length (veh)", color="#059669")
        ax_r = ax.twinx()
        ax_r.plot(xa, ab_tt, marker="^", linestyle="--", linewidth=2.0, label="Avg Travel Time (s)", color="#d97706")
        ax.set_xticks(xa)
        ax.set_xticklabels(ab_labels, fontsize=8.5, rotation=12, ha="right")
        ax.set_ylabel("Wait (s) / Queue (veh)")
        ax_r.set_ylabel("Avg Travel Time (s)", color="#d97706")
        ax.set_title("Native SUMO Component Ablation: PPO -> +LSTM -> +GNN -> +Weather/EV")
        ax.grid(True, linestyle="--", alpha=0.4)
        lines1, labs1 = ax.get_legend_handles_labels()
        lines2, labs2 = ax_r.get_legend_handles_labels()
        ax.legend(lines1 + lines2, labs1 + labs2, loc="upper right", fontsize=8.5)
        fig.tight_layout()
        fig.savefig("plots/fig2_ablation_study.svg", format="svg")
        fig.savefig("plots/fig2_ablation_study.png", dpi=220)
        plt.close(fig)

    pems_path = "results/pems_bay_horizon_report.json"
    if os.path.exists(pems_path):
        with open(pems_path, "r", encoding="utf-8") as f:
            pems = json.load(f)
        per_h = pems["per_horizon_test_metrics_mph"]
        horizons = [f"+{r['horizon_min']}m" for r in per_h]
        pers_mae = [r["persistence"]["mae"] for r in per_h]
        ma6_mae = [r["ma6"]["mae"] for r in per_h]
        lstm_mae = [r["residual_lstm"]["mae"] for r in per_h]
        gcn_mae = [r["gcn_lstm"]["mae"] for r in per_h]

        fig, ax = plt.subplots(figsize=(7.6, 4.2))
        xh = np.arange(len(horizons))
        ax.plot(xh, pers_mae, marker="o", linestyle="--", label="Persistence", color="#64748b")
        ax.plot(xh, ma6_mae, marker="d", linestyle=":", label="MA-6", color="#d97706")
        ax.plot(xh, gcn_mae, marker="^", linewidth=2.0, label="Corridor GCN-LSTM", color="#0d9488")
        ax.plot(xh, lstm_mae, marker="s", linewidth=2.3, label="Residual LSTM", color="#1d4ed8")
        ax.set_xticks(xh)
        ax.set_xticklabels(horizons)
        ax.set_ylabel("Test MAE (mph)")
        ax.set_title("PEMS-BAY Multi-Horizon Highway Speed Forecasting (Held-Out Test Split)")
        ax.grid(True, linestyle="--", alpha=0.45)
        ax.legend(fontsize=8.5)
        fig.tight_layout()
        fig.savefig("plots/fig3_pems_bay_horizons.svg", format="svg")
        fig.savefig("plots/fig3_pems_bay_horizons.png", dpi=220)
        plt.close(fig)

    print("Generated publication plots in plots/ -> fig1, fig2, fig3 (.svg & .png)")


if __name__ == "__main__":
    generate_all_plots()
