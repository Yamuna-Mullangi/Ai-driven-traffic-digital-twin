"""Phase 5 Orchestrator — Trains/tunes PEMS-BAY & SUMO LSTMs + Baselines and generates plots.

Saves:
  - models/checkpoints/pems_bay_lstm.pt, pems_bay_gcn_lstm.pt, pems_bay_lstm_bundle.pt
  - models/checkpoints/sumo_lstm_forecaster.pt
  - data/metadata/pems_bay_lstm_config.json, sumo_lstm_config.json
  - results/pems_bay_horizon_report.json, sumo_lstm_validation.json, phase5_lstm_experiments.json
  - plots/phase5_lstm_loss_curves.{png,svg}
  - plots/phase5_pems_bay_actual_vs_pred.{png,svg}
  - plots/phase5_sumo_actual_vs_pred.{png,svg}
  - plots/phase5_horizon_comparison.{png,svg}
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from backend.rl_environment import SUMOLSTMInferenceService
from models.lstm_predictor import HighwayLSTMInferenceService, train_and_evaluate
from scripts.train_sumo_lstm import train_sumo_lstm


def _save_fig(fig: plt.Figure, stem: Path) -> Dict[str, str]:
    png_p = stem.with_suffix(".png")
    svg_p = stem.with_suffix(".svg")
    fig.savefig(png_p, dpi=180, bbox_inches="tight")
    fig.savefig(svg_p, bbox_inches="tight")
    plt.close(fig)
    return {"png": str(png_p.relative_to(ROOT_DIR)), "svg": str(svg_p.relative_to(ROOT_DIR))}


def generate_plots(pems_res: Dict[str, Any], sumo_res: Dict[str, Any]) -> Dict[str, Dict[str, str]]:
    plots_dir = ROOT_DIR / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    saved: Dict[str, Dict[str, str]] = {}

    # 1. Loss curves
    pems_hist = pems_res["report"]["loss_history"]
    sumo_hist = sumo_res["metadata"]["loss_history"]

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.2))
    r_hist = pems_hist["residual_lstm"]
    ep_r = range(1, len(r_hist["train_l1"]) + 1)
    best_r = pems_res["report"]["best_lstm_config"]["best_epoch"]
    axes[0].plot(ep_r, r_hist["train_l1"], label="Train L1", color="#2563eb", lw=1.8)
    axes[0].plot(ep_r, r_hist["val_l1"], label="Val L1", color="#dc2626", lw=1.8)
    axes[0].axvline(best_r, color="#059669", ls="--", lw=1.3, label=f"Best ep={best_r}")
    axes[0].set_title("PEMS-BAY Residual LSTM")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Normalized L1 Loss")
    axes[0].legend(fontsize=8)
    axes[0].grid(True, alpha=0.25)

    g_hist = pems_hist["gcn_lstm"]
    ep_g = range(1, len(g_hist["train_l1"]) + 1)
    axes[1].plot(ep_g, g_hist["train_l1"], label="Train L1", color="#2563eb", lw=1.8)
    axes[1].plot(ep_g, g_hist["val_l1"], label="Val L1", color="#dc2626", lw=1.8)
    axes[1].set_title("PEMS-BAY Corridor GCN-LSTM")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Normalized L1 Loss")
    axes[1].legend(fontsize=8)
    axes[1].grid(True, alpha=0.25)

    ep_s = range(1, len(sumo_hist["train_mse"]) + 1)
    best_s = sumo_res["metadata"]["best_config"]["best_epoch"]
    axes[2].plot(ep_s, sumo_hist["train_mse"], label="Train MSE", color="#2563eb", lw=1.8)
    axes[2].plot(ep_s, sumo_hist["val_mse"], label="Val MSE", color="#dc2626", lw=1.8)
    axes[2].axvline(best_s, color="#059669", ls="--", lw=1.3, label=f"Best ep={best_s}")
    axes[2].set_title("SUMO Intersection LSTM")
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("Normalized MSE Loss")
    axes[2].legend(fontsize=8)
    axes[2].grid(True, alpha=0.25)

    fig.tight_layout()
    saved["loss_curves"] = _save_fig(fig, plots_dir / "phase5_lstm_loss_curves")

    # 2. PEMS-BAY Actual vs Predicted (Sensor 0, first 288 test points = 24h)
    yt = pems_res["y_test_raw"][:288, 0, :]
    yp_pers = pems_res["persistence_pred"][:288, 0, :]
    yp_ridge = pems_res["ridge_pred"][:288, 0, :]
    yp_lstm = pems_res["lstm_test_pred"][:288, 0, :]
    hours = np.arange(len(yt)) * (5.0 / 60.0)

    fig, axes = plt.subplots(2, 1, figsize=(12.5, 6.8), sharex=True)
    for ax, h_idx, title in [(axes[0], 0, "+5 Min Horizon (Sensor 400001)"), (axes[1], 3, "+60 Min Horizon (Sensor 400001)")]:
        ax.plot(hours, yt[:, h_idx], label="Actual", color="#0f172a", lw=2.0)
        ax.plot(hours, yp_pers[:, h_idx], label="Persistence", color="#94a3b8", lw=1.2, ls=":")
        ax.plot(hours, yp_ridge[:, h_idx], label="Linear AR (Ridge)", color="#f59e0b", lw=1.4, ls="--")
        ax.plot(hours, yp_lstm[:, h_idx], label="Residual LSTM", color="#2563eb", lw=1.7)
        ax.set_title(f"PEMS-BAY Held-Out Test Speed: {title}")
        ax.set_ylabel("Speed (mph)")
        ax.legend(loc="lower right", ncol=4, fontsize=8)
        ax.grid(True, alpha=0.25)
    axes[1].set_xlabel("Test Window Elapsed Time (Hours)")
    fig.tight_layout()
    saved["pems_actual_vs_pred"] = _save_fig(fig, plots_dir / "phase5_pems_bay_actual_vs_pred")

    # 3. SUMO Actual vs Predicted (+15s horizon = index 1, across all 54 held-out windows)
    sy = sumo_res["Y_te_raw"][:, 1, :]
    sp_pers = sumo_res["pers_pred"][:, 1, :]
    sp_ridge = sumo_res["ridge_pred"][:, 1, :]
    sp_lstm = sumo_res["pred_raw"][:, 1, :]
    steps_x = np.arange(len(sy)) * 5.0
    titles = ["Active Vehicles (+15s)", "N/S Queue Length (+15s)", "E/W Queue Length (+15s)", "Avg Speed km/h (+15s)"]

    fig, axes = plt.subplots(2, 2, figsize=(13, 6.8))
    for t_idx, ax in enumerate(axes.flat):
        ax.plot(steps_x, sy[:, t_idx], label="Actual SUMO", color="#0f172a", lw=2.0)
        ax.plot(steps_x, sp_pers[:, t_idx], label="Persistence", color="#94a3b8", lw=1.1, ls=":")
        ax.plot(steps_x, sp_ridge[:, t_idx], label="Linear AR-6", color="#f59e0b", lw=1.4, ls="--")
        ax.plot(steps_x, sp_lstm[:, t_idx], label="SUMO LSTM", color="#2563eb", lw=1.7)
        ax.set_title(titles[t_idx])
        ax.set_xlabel("Held-Out Test Elapsed (s)")
        ax.legend(fontsize=7.5)
        ax.grid(True, alpha=0.25)
    fig.tight_layout()
    saved["sumo_actual_vs_pred"] = _save_fig(fig, plots_dir / "phase5_sumo_actual_vs_pred")

    # 4. Multi-Horizon MAE & R2 Comparison
    p_rows = pems_res["report"]["per_horizon_test_metrics_mph"]
    s_rows = sumo_res["metadata"]["per_horizon_test_metrics"]

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    x_p = np.arange(len(p_rows))
    w = 0.16
    for idx_m, (m_key, lbl, col) in enumerate([
        ("persistence", "Persistence", "#94a3b8"),
        ("ma6", "MA-6", "#64748b"),
        ("linear_ar", "Linear AR", "#f59e0b"),
        ("residual_lstm", "Residual LSTM", "#2563eb"),
        ("gcn_lstm", "GCN-LSTM", "#059669"),
    ]):
        axes[0].bar(x_p + (idx_m - 2) * w, [r[m_key]["mae"] for r in p_rows], width=w, label=lbl, color=col)
    axes[0].set_xticks(x_p)
    axes[0].set_xticklabels([f"+{r['horizon_min']}m" for r in p_rows])
    axes[0].set_title("PEMS-BAY Multi-Horizon Test MAE (mph)")
    axes[0].set_ylabel("MAE (mph)")
    axes[0].legend(fontsize=8)
    axes[0].grid(True, axis="y", alpha=0.25)

    x_s = np.arange(len(s_rows))
    w2 = 0.20
    for idx_m, (m_key, lbl, col) in enumerate([
        ("persistence", "Persistence", "#94a3b8"),
        ("ma6", "MA-6", "#64748b"),
        ("linear_ar", "Linear AR-6", "#f59e0b"),
        ("lstm", "SUMO LSTM", "#2563eb"),
    ]):
        axes[1].bar(x_s + (idx_m - 1.5) * w2, [r[m_key]["mae"] for r in s_rows], width=w2, label=lbl, color=col)
    axes[1].set_xticks(x_s)
    axes[1].set_xticklabels([f"+{r['horizon_sec']}s" for r in s_rows])
    axes[1].set_title("SUMO Intersection Short-Horizon Overall MAE")
    axes[1].set_ylabel("Overall MAE")
    axes[1].legend(fontsize=8)
    axes[1].grid(True, axis="y", alpha=0.25)

    fig.tight_layout()
    saved["horizon_comparison"] = _save_fig(fig, plots_dir / "phase5_horizon_comparison")
    return saved


def main() -> None:
    seed = 42
    print("[1/4] Training & evaluating PEMS-BAY models + baselines...", flush=True)
    pems_res = train_and_evaluate(
        data_path="data/processed/pems_bay_lstm_windows.npz",
        epochs=35,
        lr=1e-3,
        batch_size=128,
        seed=seed,
        patience=7,
        tune_lrs=(1e-3, 2e-3),
    )

    print("[2/4] Training & evaluating SUMO intersection models + baselines...", flush=True)
    sumo_res = train_sumo_lstm(
        epochs=120,
        seq_len=6,
        seed=seed,
        csv_path="data/sumo_lstm_trajectories.csv",
        force_collect=False,
        patience=15,
    )

    print("[3/4] Generating Phase 5 loss curves & actual-vs-predicted plots...", flush=True)
    plot_files = generate_plots(pems_res, sumo_res)

    print("[4/4] Verifying standalone Highway & SUMO inference services...", flush=True)
    hw_svc = HighwayLSTMInferenceService()
    loaded = np.load("data/processed/pems_bay_lstm_windows.npz")
    sample_hw_raw = loaded["X_test"][:1] * loaded["train_std"][None, :, :] + loaded["train_mean"][None, :, :]
    hw_out = hw_svc.predict_from_history(sample_hw_raw[0])

    sumo_svc = SUMOLSTMInferenceService(require_trained=True)
    import pandas as pd
    df_sumo = pd.read_csv("data/sumo_lstm_trajectories.csv")
    feat_cols = ["ns_count", "ew_count", "ns_queue", "ew_queue", "avg_speed_mps", "phase_ns", "weather_code"]
    sample_sumo_hist = df_sumo[feat_cols].iloc[-6:].values.tolist()
    sumo_out = sumo_svc.predict_from_history(sample_sumo_hist)

    combined = {
        "seed": seed,
        "pems_bay_report": pems_res["report"],
        "sumo_validation": sumo_res["metadata"],
        "plot_files": plot_files,
        "inference_smoke_check": {
            "highway": hw_out,
            "sumo_intersection": sumo_out,
        },
    }
    out_path = ROOT_DIR / "results" / "phase5_lstm_experiments.json"
    out_path.write_text(json.dumps(combined, indent=2), encoding="utf-8")
    print(f"Saved consolidated Phase 5 results -> {out_path.relative_to(ROOT_DIR)}", flush=True)


if __name__ == "__main__":
    main()
