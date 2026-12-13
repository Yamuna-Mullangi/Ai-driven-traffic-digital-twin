"""Generates unified statistical tables and IEEE publication-grade figures (300 DPI PNG + SVG)
from verified native SUMO (C1-C8), LSTM, GNN, Ablation, and Weather/Emergency JSON outputs.
"""

from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

ROOT_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT_DIR / "results"
PLOTS_DIR = ROOT_DIR / "plots"

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "figure.dpi": 300,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "grid.linestyle": "--",
    }
)

C_LABELS = {
    "fixed_time": "C1: Fixed-Time",
    "actuated": "C2: Actuated",
    "dqn": "C3: DQN",
    "ppo": "C4: PPO (No LSTM)",
    "lstm_ppo": "C5: PPO+LSTM",
    "gnn_ppo": "C6: PPO+GNN",
    "lstm_gnn_ppo": "C7: PPO+LSTM+GNN",
    "full_ppo": "C8: Full (W+EV)",
}


def paired_stats(baseline: List[float], candidate: List[float]) -> Dict[str, Any]:
    b = np.asarray(baseline, dtype=np.float64)
    c = np.asarray(candidate, dtype=np.float64)
    diffs = c - b
    n = len(diffs)
    mean_d = float(diffs.mean())
    std_d = float(diffs.std(ddof=1)) if n > 1 else 0.0
    if n > 1 and std_d > 1e-12:
        t_stat, p_t = stats.ttest_rel(c, b)
        t_stat, p_t = float(t_stat), float(p_t)
        ci95 = float(stats.t.ppf(0.975, df=n - 1)) * (std_d / math.sqrt(n))
        d = mean_d / std_d
    else:
        t_stat, p_t, ci95, d = 0.0, 1.0, 0.0, 0.0
    try:
        if np.any(np.abs(diffs) > 1e-9) and n >= 3:
            _, p_w = stats.wilcoxon(c, b)
            p_w = float(p_w)
        else:
            p_w = 1.0
    except Exception:
        p_w = p_t
    return {
        "n": n,
        "delta_mean": round(mean_d, 4),
        "delta_ci95": round(ci95, 4),
        "t_stat": round(t_stat, 4),
        "p_ttest": round(p_t, 6),
        "p_wilcoxon": round(p_w, 6),
        "cohens_d": round(d, 4),
    }


def main() -> None:
    os.makedirs(PLOTS_DIR, exist_ok=True)
    bench = json.loads((RESULTS_DIR / "native_sumo_benchmark.json").read_text(encoding="utf-8"))
    p5_pems = json.loads((RESULTS_DIR / "pems_bay_horizon_report.json").read_text(encoding="utf-8"))
    p5_sumo = json.loads((RESULTS_DIR / "sumo_lstm_validation.json").read_text(encoding="utf-8"))
    p6 = json.loads((RESULTS_DIR / "phase6_gnn_experiments.json").read_text(encoding="utf-8"))
    p8 = json.loads((RESULTS_DIR / "phase8_integrated_results.json").read_text(encoding="utf-8"))
    p9 = json.loads((RESULTS_DIR / "phase9_weather_emergency_results.json").read_text(encoding="utf-8"))

    per_seed = bench["per_seed_runs"]
    strats = [
        "fixed_time",
        "actuated",
        "dqn",
        "ppo",
        "lstm_ppo",
        "gnn_ppo",
        "lstm_gnn_ppo",
        "full_ppo",
    ]
    n_seeds = len(bench["seeds"])

    # Compute additional C8 vs C4 (PPO base) paired stats on all core metrics
    metric_keys = [
        ("avg_wait_sec", "Waiting Time (s)"),
        ("avg_queue", "Queue Length (veh)"),
        ("avg_travel_time_sec", "Travel Time (s)"),
        ("throughput", "Throughput (veh)"),
        ("avg_speed_kmh", "Avg Speed (km/h)"),
        ("co2_kg", "CO2 (kg)"),
        ("fuel_l", "Fuel (L)"),
        ("ev_delay_sec", "EV Delay (s)"),
        ("switch_freq_per_min", "Switch Freq (/min)"),
        ("inference_ms", "Inference Latency (ms)"),
    ]
    pairwise_c8_vs_c1 = {}
    pairwise_c8_vs_c2 = {}
    pairwise_c8_vs_c4 = {}
    for m_key, _ in metric_keys:
        c8_vals = [r[m_key] for r in per_seed["full_ppo"]]
        pairwise_c8_vs_c1[m_key] = paired_stats([r[m_key] for r in per_seed["fixed_time"]], c8_vals)
        pairwise_c8_vs_c2[m_key] = paired_stats([r[m_key] for r in per_seed["actuated"]], c8_vals)
        pairwise_c8_vs_c4[m_key] = paired_stats([r[m_key] for r in per_seed["ppo"]], c8_vals)

    summary_out = {
        "benchmark_meta": {
            "engine": bench["engine"],
            "scenario": bench["scenario"],
            "seeds": bench["seeds"],
            "n_seeds": n_seeds,
            "duration_sec": bench["duration_sec"],
        },
        "controllers": bench["summary"],
        "pairwise_c8_vs_c1_fixed": pairwise_c8_vs_c1,
        "pairwise_c8_vs_c2_actuated": pairwise_c8_vs_c2,
        "pairwise_c8_vs_c4_ppo_base": pairwise_c8_vs_c4,
        "lstm_pems_bay_horizons": p5_pems["per_horizon_test_metrics_mph"],
        "lstm_sumo_test_overall": p5_sumo["test_overall"],
        "gnn_sumo_test": p6["sumo_gnn_validation"]["comparison_test_metrics"],
        "gnn_pems_test": {
            "highway_spatial_gcn": p6["pems_bay_spatial_evaluation"]["highway_spatial_gcn"]["overall_test"],
            "highway_non_gnn_mlp": p6["pems_bay_spatial_evaluation"]["highway_non_gnn_mlp"]["overall_test"],
        },
        "phase8_rain_ablation": p8["controlled_ablations"]["rain_emergency"]["summary"],
        "phase9_weather_empirical": p9["weather_analysis"]["empirical_and_params"],
        "phase9_mode_comparison": {
            k: {
                m_k: {
                    met: v["modes"][m_k][met]
                    for met in ("avg_wait_sec", "avg_queue", "ev_travel_time_sec", "ev_wait_time_sec", "throughput", "co2_kg", "fuel_l", "switch_freq_per_min", "avg_speed_kmh")
                }
                for m_k in v["modes"]
            }
            for k, v in p9["mode_comparison"].items()
        },
    }
    (RESULTS_DIR / "phase12_ieee_summary.json").write_text(json.dumps(summary_out, indent=2), encoding="utf-8")

    # ------------------------------------------------------------------
    # FIGURE 1: C1-C8 Multi-Seed Benchmark (2x2 subplots with 95% CIs)
    # ------------------------------------------------------------------
    by_strat = {r["strategy"]: r for r in bench["summary"]}
    x = np.arange(len(strats))
    short_labels = ["C1\nFixed", "C2\nAct.", "C3\nDQN", "C4\nPPO", "C5\n+LSTM", "C6\n+GNN", "C7\nL+G", "C8\nFull"]
    colors = ["#64748b", "#0ea5e9", "#f59e0b", "#6366f1", "#3b82f6", "#14b8a6", "#10b981", "#dc2626"]

    fig, axes = plt.subplots(2, 2, figsize=(10.5, 6.4))
    specs = [
        (axes[0, 0], "waiting_time_sec", "Average Waiting Time (s)"),
        (axes[0, 1], "queue_length", "Average Queue Length (veh)"),
        (axes[1, 0], "co2_kg", "Cumulative CO$_2$ Emissions (kg)"),
        (axes[1, 1], "ev_delay_sec", "Emergency Vehicle Delay (s)"),
    ]
    for ax, key, title in specs:
        means = [by_strat[s][key]["mean"] for s in strats]
        cis = [by_strat[s][key]["ci95"] for s in strats]
        bars = ax.bar(x, means, yerr=cis, capsize=3, color=colors, edgecolor="#1e293b", linewidth=0.6, alpha=0.92)
        ax.set_title(title, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(short_labels)
        for b, m in zip(bars, means):
            ax.text(b.get_x() + b.get_width() / 2.0, b.get_height(), f"{m:.2f}", ha="center", va="bottom", fontsize=7)

    fig.suptitle(f"Native Eclipse SUMO C1–C8 Controller Benchmark ({bench['scenario']}, n={n_seeds} seeds, ±95% CI)", fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(PLOTS_DIR / "ieee_fig1_c1_c8_benchmark.png", dpi=300)
    fig.savefig(PLOTS_DIR / "ieee_fig1_c1_c8_benchmark.svg")
    plt.close(fig)

    # ------------------------------------------------------------------
    # FIGURE 2: Component Ablation Progression (C4 -> C5 -> C6 -> C7 -> C8)
    # ------------------------------------------------------------------
    abl_strats = ["ppo", "lstm_ppo", "gnn_ppo", "lstm_gnn_ppo", "full_ppo"]
    abl_labels = ["C4\nPPO Base", "C5\n+LSTM", "C6\n+GNN", "C7\n+LSTM+GNN", "C8\n+Weather+EV"]
    ax_x = np.arange(len(abl_strats))
    fig, ax1 = plt.subplots(figsize=(8.4, 4.2))
    waits_m = [by_strat[s]["waiting_time_sec"]["mean"] for s in abl_strats]
    waits_ci = [by_strat[s]["waiting_time_sec"]["ci95"] for s in abl_strats]
    ev_m = [by_strat[s]["ev_delay_sec"]["mean"] for s in abl_strats]
    ev_ci = [by_strat[s]["ev_delay_sec"]["ci95"] for s in abl_strats]

    w_bar = 0.36
    ax1.bar(ax_x - w_bar / 2, waits_m, yerr=waits_ci, width=w_bar, capsize=3, color="#1d4ed8", label="Avg Waiting Time (s)")
    ax1.set_ylabel("Average Waiting Time (s)", color="#1d4ed8")
    ax1.set_ylim(0, max(waits_m) * 1.28)
    ax1.set_xticks(ax_x)
    ax1.set_xticklabels(abl_labels)
    ax2 = ax1.twinx()
    ax2.bar(ax_x + w_bar / 2, ev_m, yerr=ev_ci, width=w_bar, capsize=3, color="#dc2626", alpha=0.85, label="EV Delay (s)")
    ax2.set_ylabel("Emergency Vehicle Delay (s)", color="#dc2626")
    ax2.set_ylim(0, max(ev_m) * 1.28)
    ax2.grid(False)
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper right", ncol=2, frameon=True)
    ax1.set_title(f"Component Ablation Impact on Traffic & EV Delay (SUMO, n={n_seeds} seeds)", fontweight="bold")
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "ieee_fig2_ablation_progression.png", dpi=300)
    fig.savefig(PLOTS_DIR / "ieee_fig2_ablation_progression.svg")
    plt.close(fig)

    # ------------------------------------------------------------------
    # FIGURE 3: Weather & Emergency Control Mode Comparison (Phase 9)
    # ------------------------------------------------------------------
    scen_keys = ["clear_ev_E", "rain_ev_N", "fog_ev_E"]
    scen_names = ["Clear (EV-E)", "Rain (EV-N)", "Fog (EV-E)"]
    modes = [
        ("normal_control", "1. Normal Control", "#64748b"),
        ("weather_aware", "2. Weather-Aware", "#0284c7"),
        ("emergency_aware", "3. Emergency-Aware", "#d97706"),
        ("combined_weather_ev", "4. Combined (W+EV)", "#059669"),
    ]
    fig, (ax_w, ax_e) = plt.subplots(1, 2, figsize=(10.2, 4.2))
    sx = np.arange(len(scen_keys))
    mw = 0.19
    for idx, (m_id, m_lbl, col) in enumerate(modes):
        off = (idx - 1.5) * mw
        w_means = [p9["mode_comparison"][sk]["modes"][m_id]["avg_wait_sec"]["mean"] for sk in scen_keys]
        w_cis = [p9["mode_comparison"][sk]["modes"][m_id]["avg_wait_sec"]["ci95"] for sk in scen_keys]
        e_means = [p9["mode_comparison"][sk]["modes"][m_id]["ev_wait_time_sec"]["mean"] for sk in scen_keys]
        e_cis = [p9["mode_comparison"][sk]["modes"][m_id]["ev_wait_time_sec"]["ci95"] for sk in scen_keys]
        ax_w.bar(sx + off, w_means, yerr=w_cis, width=mw, capsize=2, color=col, label=m_lbl)
        ax_e.bar(sx + off, e_means, yerr=e_cis, width=mw, capsize=2, color=col, label=m_lbl)

    ax_w.set_title("Network Average Waiting Time (s)", fontweight="bold")
    ax_w.set_xticks(sx)
    ax_w.set_xticklabels(scen_names)
    ax_w.set_ylabel("Seconds")
    ax_e.set_title("Emergency Vehicle Waiting Delay (s)", fontweight="bold")
    ax_e.set_xticks(sx)
    ax_e.set_xticklabels(scen_names)
    ax_e.set_ylabel("Seconds")
    ax_e.legend(loc="upper right", fontsize=7.5)
    fig.suptitle("Weather & Emergency Control Mode Comparison Across Adverse Conditions (SUMO, n=5 seeds)", fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(PLOTS_DIR / "ieee_fig3_weather_emergency_comparison.png", dpi=300)
    fig.savefig(PLOTS_DIR / "ieee_fig3_weather_emergency_comparison.svg")
    plt.close(fig)

    # ------------------------------------------------------------------
    # FIGURE 4: PEMS-BAY Forecasting Horizons & Spatial GNN Evaluation
    # ------------------------------------------------------------------
    fig, (ax_l, ax_g) = plt.subplots(1, 2, figsize=(10.2, 4.2))
    horizons = [str(h["horizon_min"]) + "m" for h in p5_pems["per_horizon_test_metrics_mph"]]
    hx = np.arange(len(horizons))
    for key, lbl, mk, col in [
        ("persistence", "Persistence", "o--", "#64748b"),
        ("linear_ar", "Linear AR", "s:", "#d97706"),
        ("gcn_lstm", "GCN-LSTM", "^-", "#0d9488"),
        ("residual_lstm", "Residual LSTM", "D-", "#1d4ed8"),
    ]:
        maes = [h[key]["mae"] for h in p5_pems["per_horizon_test_metrics_mph"]]
        ax_l.plot(hx, maes, mk, label=lbl, color=col, linewidth=1.8, markersize=5)
    ax_l.set_title("PEMS-BAY Highway Speed Forecast MAE (5–60 min)", fontweight="bold")
    ax_l.set_xticks(hx)
    ax_l.set_xticklabels(horizons)
    ax_l.set_xlabel("Forecast Horizon")
    ax_l.set_ylabel("Test MAE (mph)")
    ax_l.legend()

    gnn_labels = ["PEMS-BAY\nNon-GNN MLP", "PEMS-BAY\nSpatial GCN", "SUMO\nUntrained GNN", "SUMO\nNon-GNN MLP", "SUMO\nTrained GCN"]
    gnn_rmse = [
        p6["pems_bay_spatial_evaluation"]["highway_non_gnn_mlp"]["overall_test"]["rmse"],
        p6["pems_bay_spatial_evaluation"]["highway_spatial_gcn"]["overall_test"]["rmse"],
        p6["sumo_gnn_validation"]["comparison_test_metrics"]["untrained_gnn"]["rmse"] * 10.0,
        p6["sumo_gnn_validation"]["comparison_test_metrics"]["non_gnn_mlp"]["rmse"] * 10.0,
        p6["sumo_gnn_validation"]["comparison_test_metrics"]["trained_gcn"]["rmse"] * 10.0,
    ]
    g_cols = ["#94a3b8", "#1d4ed8", "#ef4444", "#f59e0b", "#059669"]
    bars_g = ax_g.bar(np.arange(len(gnn_labels)), gnn_rmse, color=g_cols, edgecolor="#1e293b", linewidth=0.6)
    ax_g.set_title("Spatial GNN vs Non-GNN (RMSE; SUMO ×10)", fontweight="bold")
    ax_g.set_ylim(0, max(gnn_rmse) * 1.12)
    ax_g.set_xticks(np.arange(len(gnn_labels)))
    ax_g.set_xticklabels(gnn_labels, fontsize=7.5)
    ax_g.set_ylabel("Test RMSE (mph / norm×10)")
    for b, val in zip(bars_g, gnn_rmse):
        ax_g.text(b.get_x() + b.get_width() / 2.0, b.get_height(), f"{val:.2f}", ha="center", va="bottom", fontsize=7.5)

    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "ieee_fig4_forecasting_and_gnn.png", dpi=300)
    fig.savefig(PLOTS_DIR / "ieee_fig4_forecasting_and_gnn.svg")
    plt.close(fig)

    print("Saved results/phase12_ieee_summary.json and 4 IEEE figures in plots/ieee_fig*.{png,svg}")


if __name__ == "__main__":
    main()
