"""Phase 8: Complete Reproducible IEEE Research Experiments & Publication Assets.

Covers all 8 Phase 8 tasks directly on Eclipse SUMO + TraCI and saved Phase 2-5 checkpoints:
  Task 1: Prediction comparison (Persistence, Hist Avg, LSTM, GCN, LSTM+GCN across 5/15/30/60m)
  Task 2: 8-Controller Traffic Signal Benchmark (Fixed, Actuated, Max-Pressure, DQN, PPO, LSTM+PPO, GNN+PPO, LSTM+GNN+PPO)
  Task 3: Ablation isolation (PPO vs LSTM+PPO vs GNN+PPO vs LSTM+GNN+PPO)
  Task 4: Scenario generalization (Low, Normal, High, Unseen 1.75x+Wave, Emergency, Rain, Fog)
  Task 5: HBEFA3 Environmental Evaluation (CO2 kg, NOx g, PMx mg, Fuel L)
  Task 6: 5-seed statistical validation (Mean, SD, 95% CI, paired t-test, Wilcoxon, Cohen's d)
  Task 7: Software, hardware, dataset, hyperparameter, and seed reproducibility config
  Task 8: Publication figures (300 DPI PNG + SVG) generated directly from actual logged JSONs
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import gymnasium as gym
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy
from scipy import stats
import torch
import traci

from backend.rl_environment import GymSUMOSignalEnv, Phase4RLInferenceController, RewardWeights
from scripts.train_phase4_rl import _rule_action
from scripts.train_phase5_integrated_rl import _inject_directional_wave

RESULTS_DIR = ROOT_DIR / "results"
PLOTS_DIR = ROOT_DIR / "plots"
CKPT_DIR = ROOT_DIR / "models" / "checkpoints"

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 7.5,
        "figure.dpi": 300,
        "axes.grid": True,
        "grid.alpha": 0.28,
        "grid.linestyle": "--",
    }
)

MAIN_SEEDS = [42, 108, 256, 512, 1024]
GEN_SEEDS = [42, 108, 256]

CTRL_SPECS = [
    ("fixed_time", "Fixed-Time", None, None),
    ("actuated", "Actuated", None, None),
    ("max_pressure", "Max-Pressure", None, None),
    ("dqn", "DQN", "phase4_dqn_agent.pt", None),
    ("ppo", "PPO (Base)", "phase5_ppo_only.pt", "ppo_only"),
    ("lstm_ppo", "LSTM + PPO", "phase5_lstm_ppo.pt", "lstm_ppo"),
    ("gnn_ppo", "GNN + PPO", "phase5_gnn_ppo.pt", "gnn_ppo"),
    ("lstm_gnn_ppo", "LSTM + GNN + PPO", "phase5_lstm_gnn_ppo.pt", "lstm_gnn_ppo"),
]


def _agg_stat(vals: List[float]) -> Dict[str, float]:
    n = len(vals)
    arr = np.asarray(vals, dtype=np.float64)
    m = float(arr.mean()) if n else 0.0
    s = float(arr.std(ddof=1)) if n > 1 else 0.0
    ci95 = float(stats.t.ppf(0.975, df=n - 1) * (s / math.sqrt(n))) if n > 1 else 0.0
    return {"mean": round(m, 4), "std": round(s, 4), "ci95": round(ci95, 4)}


def _paired_comparison(base_vals: List[float], cand_vals: List[float]) -> Dict[str, Any]:
    diffs = np.asarray(cand_vals, dtype=np.float64) - np.asarray(base_vals, dtype=np.float64)
    n = len(diffs)
    md = float(diffs.mean())
    sd = float(diffs.std(ddof=1)) if n > 1 else 0.0
    if n > 1 and sd > 1e-12:
        t_stat, p_t = stats.ttest_rel(cand_vals, base_vals)
        t_stat, p_t = float(t_stat), float(p_t)
        ci95 = float(stats.t.ppf(0.975, df=n - 1) * (sd / math.sqrt(n)))
        d = md / sd
    else:
        t_stat, p_t, ci95, d = 0.0, 1.0, 0.0, 0.0
    try:
        if np.any(np.abs(diffs) > 1e-9) and n >= 3:
            _, p_w = stats.wilcoxon(cand_vals, base_vals)
            p_w = float(p_w)
        else:
            p_w = 1.0
    except Exception:
        p_w = p_t
    return {
        "n_seeds": n,
        "delta_mean": round(md, 4),
        "delta_ci95": round(ci95, 4),
        "t_stat": round(t_stat, 4),
        "p_ttest": round(p_t, 5),
        "p_wilcoxon": round(p_w, 5),
        "cohens_d": round(d, 4),
    }


def _evaluate_episode(
    strategy: str,
    ablation_mode: Optional[str],
    inf_ctrl: Optional[Phase4RLInferenceController],
    seed: int,
    weather: str = "clear",
    demand_scale: float = 1.45,
    wave: str = "none",
    emergency: bool = False,
    episode_sec: float = 180.0,
    decision_sec: float = 3.0,
) -> Dict[str, Any]:
    use_ev_priority = bool(emergency and strategy != "fixed_time")
    env = GymSUMOSignalEnv(
        episode_sec=episode_sec,
        decision_interval_sec=decision_sec,
        seed=seed,
        weather=weather,
        demand_scale=demand_scale,
        reward_weights=RewardWeights("balanced", w_ev=1.0 if use_ev_priority else 0.0),
        ablation_mode=ablation_mode,
        require_trained_encoders=(ablation_mode is not None),
    )
    obs, info = env.reset(seed=seed, options={"weather": weather, "demand_scale": demand_scale})
    done = False
    step_idx = 0
    ev_dispatched = False
    ev_step = int(round(45.0 / decision_sec))
    inf_ms: List[float] = []
    ep_stats: Dict[str, Any] = {}

    try:
        while not done:
            _inject_directional_wave(env, step_idx, wave)
            frame = info["frame"]
            allow_sw = bool(info["allow_switch"])

            if emergency and not ev_dispatched and step_idx == ev_step:
                env.ctrl.dispatch_emergency("N")
                ev_dispatched = True

            t0 = time.perf_counter()
            if use_ev_priority and env.ctrl.emergency_svc.needs_preemption_switch(
                frame["signal"]["phase"], allow_sw, True
            ):
                act = 1
            elif use_ev_priority and env.ctrl.emergency_svc.should_hold_green_for_ev(
                frame["signal"]["phase"], True
            ):
                act = 0
            elif inf_ctrl is not None:
                act = inf_ctrl.select_action(obs, allow_switch=allow_sw)
            else:
                act = _rule_action(strategy, frame)
            inf_ms.append((time.perf_counter() - t0) * 1000.0)

            obs, _, term, trunc, info = env.step(act)
            done = bool(term or trunc)
            step_idx += 1
            ep_stats = info["episode_statistics"]

        em = info["frame"]["emissions"]
        ev_tt = (
            float(env.ctrl.emergency_svc.completed_travel_times[0])
            if env.ctrl.emergency_svc.completed_travel_times
            else (round(episode_sec - 45.0, 2) if emergency else 0.0)
        )
        return {
            "seed": seed,
            **ep_stats,
            "co2_kg": float(em["cumulativeCo2Kg"]),
            "nox_g": float(em["cumulativeNoxG"]),
            "pmx_mg": float(em["cumulativePmxMg"]),
            "fuel_l": float(em["cumulativeFuelL"]),
            "ev_travel_time_sec": round(ev_tt, 3) if emergency else 0.0,
            "ev_wait_sec": round(float(env.ctrl.emergency_wait_accum), 3) if emergency else 0.0,
            "inference_ms": round(float(np.mean(inf_ms)), 4),
        }
    finally:
        env.close()


def collect_prediction_comparison() -> Dict[str, Any]:
    """Combines Task 1 test metrics across Persistence, Hist Avg, LSTM, GCN, and LSTM+GCN."""
    p2 = json.loads((RESULTS_DIR / "phase2_lstm_evaluation.json").read_text(encoding="utf-8"))
    p3 = json.loads((RESULTS_DIR / "phase3_gnn_evaluation.json").read_text(encoding="utf-8"))
    p2_by_h = {int(r["horizon_min"]): r for r in p2["test_metrics_mph"]}
    p3_by_h = {int(r["horizon_min"]): r for r in p3["test_metrics_mph"]}

    horizons_out = []
    for h in (5, 15, 30, 60):
        r2 = p2_by_h[h]
        r3 = p3_by_h[h]
        horizons_out.append(
            {
                "horizon_min": h,
                "persistence": r2["persistence"],
                "historical_average": r2["historical_average"],
                "lstm": r2["lstm"],
                "gcn": r3["gcn"],
                "lstm_gcn": r3["lstm_gcn"],
            }
        )
    return {
        "dataset": p2["dataset"],
        "split_policy": p2["split_info"],
        "horizons": horizons_out,
    }


def run_8_controller_benchmark() -> List[Dict[str, Any]]:
    """Task 2, 3, 5, 6: Runs all 8 controllers identically over 5 seeds at demand_scale=1.45."""
    loaded = {
        strat: Phase4RLInferenceController(str(CKPT_DIR / ckpt)) if ckpt else None
        for strat, _, ckpt, _ in CTRL_SPECS
    }
    raw_by_strat: Dict[str, List[Dict[str, Any]]] = {}
    rows: List[Dict[str, Any]] = []

    metrics = (
        "avg_wait_sec",
        "avg_queue_veh",
        "avg_travel_time_sec",
        "avg_delay_sec",
        "throughput_veh",
        "episode_reward",
        "co2_kg",
        "nox_g",
        "pmx_mg",
        "fuel_l",
        "executed_switches",
        "inference_ms",
    )

    for strat, label, _, abla in CTRL_SPECS:
        runs = [
            _evaluate_episode(
                strategy=strat,
                ablation_mode=abla,
                inf_ctrl=loaded[strat],
                seed=sd,
                weather="clear",
                demand_scale=1.45,
                wave="none",
                emergency=False,
                episode_sec=180.0,
            )
            for sd in MAIN_SEEDS
        ]
        raw_by_strat[strat] = runs
        agg = {m: _agg_stat([float(r[m]) for r in runs]) for m in metrics}
        rows.append({"strategy": strat, "label": label, "aggregate": agg, "per_seed": runs})
        print(
            f"[8-Ctrl | {strat:12s}] Wait={agg['avg_wait_sec']['mean']:.3f}s | Q={agg['avg_queue_veh']['mean']:.2f} | "
            f"TT={agg['avg_travel_time_sec']['mean']:.2f}s | Delay={agg['avg_delay_sec']['mean']:.2f}s | "
            f"TP={agg['throughput_veh']['mean']:.1f} | CO2={agg['co2_kg']['mean']:.2f}kg | "
            f"NOx={agg['nox_g']['mean']:.2f}g | PMx={agg['pmx_mg']['mean']:.1f}mg",
            flush=True,
        )

    fixed_w = [float(r["avg_wait_sec"]) for r in raw_by_strat["fixed_time"]]
    ppo_w = [float(r["avg_wait_sec"]) for r in raw_by_strat["ppo"]]
    fixed_co2 = [float(r["co2_kg"]) for r in raw_by_strat["fixed_time"]]
    for row in rows:
        st = row["strategy"]
        w_vals = [float(r["avg_wait_sec"]) for r in row["per_seed"]]
        c_vals = [float(r["co2_kg"]) for r in row["per_seed"]]
        row["stats_vs_fixed_wait"] = _paired_comparison(fixed_w, w_vals) if st != "fixed_time" else {"verdict": "BASELINE"}
        row["stats_vs_fixed_co2"] = _paired_comparison(fixed_co2, c_vals) if st != "fixed_time" else {"verdict": "BASELINE"}
        row["stats_vs_ppo_wait"] = _paired_comparison(ppo_w, w_vals) if st in ("lstm_ppo", "gnn_ppo", "lstm_gnn_ppo") else {"verdict": "N/A"}

    return rows


def run_scenario_generalization() -> Dict[str, Any]:
    """Task 4: Evaluates fixed_time, ppo, and lstm_gnn_ppo across 7 scenarios (incl. unseen demand)."""
    scen_defs = {
        "low_demand": {"label": "Low Demand (0.5x)", "weather": "clear", "demand_scale": 0.5, "wave": "none", "emergency": False},
        "normal_demand": {"label": "Normal Demand (1.0x)", "weather": "clear", "demand_scale": 1.0, "wave": "none", "emergency": False},
        "high_demand": {"label": "High Demand (2.0x)", "weather": "clear", "demand_scale": 2.0, "wave": "none", "emergency": False},
        "unseen_demand": {"label": "Unseen Demand (1.75x + Surge)", "weather": "clear", "demand_scale": 1.75, "wave": "alternating_surge", "emergency": False},
        "emergency": {"label": "Emergency Vehicle (Clear)", "weather": "clear", "demand_scale": 1.0, "wave": "none", "emergency": True},
        "rain": {"label": "Rain Scenario (1.0x)", "weather": "rain", "demand_scale": 1.0, "wave": "none", "emergency": False},
        "fog": {"label": "Fog Scenario (1.0x)", "weather": "fog", "demand_scale": 1.0, "wave": "none", "emergency": False},
    }
    ctrls = [
        ("fixed_time", None, None),
        ("ppo", "ppo_only", Phase4RLInferenceController(str(CKPT_DIR / "phase5_ppo_only.pt"))),
        ("lstm_gnn_ppo", "lstm_gnn_ppo", Phase4RLInferenceController(str(CKPT_DIR / "phase5_lstm_gnn_ppo.pt"))),
    ]
    out: Dict[str, Any] = {}
    for skey, cfg in scen_defs.items():
        sc_res = {"config": cfg, "controllers": {}}
        for cname, abla, inf_c in ctrls:
            runs = [
                _evaluate_episode(
                    strategy=cname,
                    ablation_mode=abla,
                    inf_ctrl=inf_c,
                    seed=sd,
                    weather=cfg["weather"],
                    demand_scale=cfg["demand_scale"],
                    wave=cfg["wave"],
                    emergency=cfg["emergency"],
                    episode_sec=180.0,
                )
                for sd in GEN_SEEDS
            ]
            sc_res["controllers"][cname] = {
                m: _agg_stat([float(r[m]) for r in runs])
                for m in ("avg_wait_sec", "avg_queue_veh", "avg_travel_time_sec", "throughput_veh", "co2_kg", "nox_g", "pmx_mg", "fuel_l", "ev_travel_time_sec")
            }
            print(
                f"[Gen | {skey:13s} | {cname:12s}] Wait={sc_res['controllers'][cname]['avg_wait_sec']['mean']:.2f}s | "
                f"CO2={sc_res['controllers'][cname]['co2_kg']['mean']:.2f}kg | NOx={sc_res['controllers'][cname]['nox_g']['mean']:.2f}g",
                flush=True,
            )
        out[skey] = sc_res
    return out


def collect_reproducibility_manifest() -> Dict[str, Any]:
    try:
        sumo_ver = subprocess.check_output(["sumo", "--version"], text=True, stderr=subprocess.STDOUT).splitlines()[0]
    except Exception:
        sumo_ver = "Eclipse SUMO (installed in SUMO_HOME)"

    p2_eval = json.loads((RESULTS_DIR / "phase2_lstm_evaluation.json").read_text(encoding="utf-8"))
    p3_eval = json.loads((RESULTS_DIR / "phase3_gnn_evaluation.json").read_text(encoding="utf-8"))
    import torch_geometric

    return {
        "experiment_source": "simulation_generated_sumo_traci_plus_pems_bay_70_10_20",
        "software_versions": {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "torch_geometric": torch_geometric.__version__,
            "gymnasium": gym.__version__,
            "scipy": scipy.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "sumo": sumo_ver,
        },
        "hardware": {
            "os": platform.platform(),
            "processor": platform.processor(),
            "cpu_count": os.cpu_count(),
            "torch_device": "cuda" if torch.cuda.is_available() else "cpu",
            "torch_num_threads": torch.get_num_threads(),
        },
        "datasets": {
            "pems_bay": p2_eval["split_info"],
            "sumo_network": "sumo/intersection.net.xml (4-way J0, 2 lanes/edge, 13.89 m/s, HBEFA3)",
            "sumo_routes": "sumo/intersection.rou.xml (420/400/360/350 vph cars + buses)",
        },
        "hyperparameters": {
            "phase2_lstm": p2_eval["best_config"],
            "phase3_gcn": p3_eval["gcn_config"],
            "phase3_lstm_gcn": p3_eval["lstm_gcn_config"],
            "phase4_dqn": {"episodes": 24, "lr": 1e-3, "gamma": 0.96, "hidden_dim": 64, "state_dim": 11},
            "phase5_ppo_variants": {"episodes": 24, "lr": 5e-4, "gamma": 0.96, "gae_lambda": 0.95, "clip_eps": 0.2, "entropy_coef": 0.02, "decision_interval_sec": 3.0},
            "signal_safety": {"min_green_sec": 8.0, "max_green_sec": 45.0, "yellow_sec": 3.0, "all_red_sec": 1.0},
        },
        "seeds": {"main_comparison_5seeds": MAIN_SEEDS, "generalization_3seeds": GEN_SEEDS},
    }


def generate_ieee_figures(
    pred_cmp: Dict[str, Any],
    ctrl_rows: List[Dict[str, Any]],
    gen_res: Dict[str, Any],
) -> Dict[str, Dict[str, str]]:
    saved: Dict[str, Dict[str, str]] = {}

    def _save(fig: plt.Figure, stem: str) -> Dict[str, str]:
        p_png = PLOTS_DIR / f"{stem}.png"
        p_svg = PLOTS_DIR / f"{stem}.svg"
        fig.savefig(p_png, dpi=300, bbox_inches="tight")
        fig.savefig(p_svg, bbox_inches="tight")
        plt.close(fig)
        return {"png": str(p_png.relative_to(ROOT_DIR)), "svg": str(p_svg.relative_to(ROOT_DIR))}

    # Fig 1: Traffic Prediction Models across 5, 15, 30, 60-min Horizons (PEMS-BAY)
    horizons = [r["horizon_min"] for r in pred_cmp["horizons"]]
    mkeys = [("persistence", "Persistence", "#94a3b8"), ("historical_average", "Hist. Avg", "#64748b"), ("lstm", "LSTM", "#0ea5e9"), ("gcn", "GCN", "#d97706"), ("lstm_gcn", "LSTM+GCN", "#2563eb")]
    x = np.arange(len(horizons))
    w = 0.15
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.0))
    for i, (mk, ml, col) in enumerate(mkeys):
        off = (i - 2) * w
        ax1.bar(x + off, [r[mk]["mae"] for r in pred_cmp["horizons"]], width=w, label=ml, color=col)
        ax2.bar(x + off, [r[mk]["rmse"] for r in pred_cmp["horizons"]], width=w, label=ml, color=col)
    for ax, ttl, yl in [(ax1, "PEMS-BAY Test MAE across Horizons", "MAE (mph)"), (ax2, "PEMS-BAY Test RMSE across Horizons", "RMSE (mph)")]:
        ax.set_xticks(x)
        ax.set_xticklabels([f"{h} min" for h in horizons])
        ax.set_title(ttl)
        ax.set_ylabel(yl)
        ax.legend(ncol=2)
    fig.tight_layout()
    saved["fig1_prediction"] = _save(fig, "ieee_fig1_prediction_comparison")

    # Fig 2: RL Reward & Wait Curves directly from saved training logs
    hist_files = [
        ("DQN", RESULTS_DIR / "phase4_dqn_training_history.json", "#d97706"),
        ("PPO (Base)", RESULTS_DIR / "phase5_ppo_only_training_history.json", "#64748b"),
        ("LSTM+PPO", RESULTS_DIR / "phase5_lstm_ppo_training_history.json", "#0ea5e9"),
        ("GNN+PPO", RESULTS_DIR / "phase5_gnn_ppo_training_history.json", "#10b981"),
        ("LSTM+GNN+PPO", RESULTS_DIR / "phase5_lstm_gnn_ppo_training_history.json", "#2563eb"),
    ]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.0))
    for lbl, fp, col in hist_files:
        h = json.loads(fp.read_text(encoding="utf-8"))
        ax1.plot([r["episode"] for r in h], [r["episode_reward"] for r in h], label=lbl, color=col, lw=1.6)
        ax2.plot([r["episode"] for r in h], [r["avg_wait_sec"] for r in h], label=lbl, color=col, lw=1.6)
    ax1.set_title("Training Episode Reward Curves")
    ax1.set_xlabel("Episode")
    ax1.set_ylabel("Episode Reward")
    ax1.legend()
    ax2.set_title("Training Waiting Time Evolution")
    ax2.set_xlabel("Episode")
    ax2.set_ylabel("Avg Waiting Time (s)")
    ax2.legend()
    fig.tight_layout()
    saved["fig2_reward_curves"] = _save(fig, "ieee_fig2_rl_reward_curves")

    # Fig 3: 8-Controller Signal Benchmark (Waiting Time & Queue Length)
    names = [r["label"] for r in ctrl_rows]
    waits = [r["aggregate"]["avg_wait_sec"]["mean"] for r in ctrl_rows]
    queues = [r["aggregate"]["avg_queue_veh"]["mean"] for r in ctrl_rows]
    cols8 = ["#94a3b8", "#64748b", "#06b6d4", "#d97706", "#3b82f6", "#0ea5e9", "#10b981", "#1d4ed8"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.2))
    ax1.bar(np.arange(8), waits, color=cols8)
    ax1.set_xticks(np.arange(8))
    ax1.set_xticklabels(names, rotation=22, ha="right")
    ax1.set_ylabel("Average Waiting Time (s)")
    ax1.set_title("8-Controller Benchmark: Waiting Time (5 Seeds)")
    ax2.bar(np.arange(8), queues, color=cols8)
    ax2.set_xticks(np.arange(8))
    ax2.set_xticklabels(names, rotation=22, ha="right")
    ax2.set_ylabel("Average Queue Length (veh)")
    ax2.set_title("8-Controller Benchmark: Queue Length (5 Seeds)")
    fig.tight_layout()
    saved["fig3_8controller"] = _save(fig, "ieee_fig3_8controller_comparison")

    # Fig 4: 95% Confidence Intervals across 5 Seeds
    w_ci = [r["aggregate"]["avg_wait_sec"]["ci95"] for r in ctrl_rows]
    tt_m = [r["aggregate"]["avg_travel_time_sec"]["mean"] for r in ctrl_rows]
    tt_ci = [r["aggregate"]["avg_travel_time_sec"]["ci95"] for r in ctrl_rows]
    y_pos = np.arange(8)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.2))
    ax1.errorbar(waits, y_pos, xerr=w_ci, fmt="o", color="#1d4ed8", ecolor="#60a5fa", capsize=4)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(names)
    ax1.invert_yaxis()
    ax1.set_xlabel("Waiting Time Mean ± 95% CI (s)")
    ax1.set_title("95% CI: Waiting Time")
    ax2.errorbar(tt_m, y_pos, xerr=tt_ci, fmt="s", color="#059669", ecolor="#34d399", capsize=4)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(names)
    ax2.invert_yaxis()
    ax2.set_xlabel("Travel Time Mean ± 95% CI (s)")
    ax2.set_title("95% CI: Average Travel Time")
    fig.tight_layout()
    saved["fig4_confidence_intervals"] = _save(fig, "ieee_fig4_confidence_intervals")

    # Fig 5: HBEFA3 Environmental Emissions (CO2, NOx, PMx, Fuel) across 8 Controllers
    fig, axes = plt.subplots(2, 2, figsize=(11.8, 6.4))
    specs_em = [
        (axes[0, 0], "co2_kg", "Cumulative CO2 Emissions (kg)", "CO2 (kg)"),
        (axes[0, 1], "nox_g", "Cumulative NOx Emissions (g)", "NOx (g)"),
        (axes[1, 0], "pmx_mg", "Cumulative PMx Emissions (mg)", "PMx (mg)"),
        (axes[1, 1], "fuel_l", "Cumulative Fuel Consumption (L)", "Fuel (L)"),
    ]
    for ax, mk, ttl, yl in specs_em:
        vals = [r["aggregate"][mk]["mean"] for r in ctrl_rows]
        cis = [r["aggregate"][mk]["ci95"] for r in ctrl_rows]
        ax.bar(np.arange(8), vals, yerr=cis, capsize=3, color=cols8)
        ax.set_xticks(np.arange(8))
        ax.set_xticklabels(names, rotation=22, ha="right")
        ax.set_title(ttl)
        ax.set_ylabel(yl)
    fig.tight_layout()
    saved["fig5_emissions"] = _save(fig, "ieee_fig5_emissions_evaluation")

    # Fig 6: Scenario Generalization across 7 Demand/Weather/EV Regimes
    sc_order = ["low_demand", "normal_demand", "high_demand", "unseen_demand", "emergency", "rain", "fog"]
    sc_lbls = ["Low\n0.5x", "Normal\n1.0x", "High\n2.0x", "Unseen\n1.75x+W", "EV\nClear", "Rain\n1.0x", "Fog\n1.0x"]
    xg = np.arange(len(sc_order))
    wg = 0.26
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.2))
    for i, (cn, cl, col) in enumerate([("fixed_time", "Fixed-Time", "#94a3b8"), ("ppo", "PPO (Base)", "#0ea5e9"), ("lstm_gnn_ppo", "LSTM+GNN+PPO", "#1d4ed8")]):
        off = (i - 1) * wg
        ax1.bar(xg + off, [gen_res[s]["controllers"][cn]["avg_wait_sec"]["mean"] for s in sc_order], width=wg, label=cl, color=col)
        ax2.bar(xg + off, [gen_res[s]["controllers"][cn]["co2_kg"]["mean"] for s in sc_order], width=wg, label=cl, color=col)
    for ax, ttl, yl in [(ax1, "Scenario Generalization: General Wait Time", "Wait (s)"), (ax2, "Scenario Generalization: CO2 Emissions", "CO2 (kg)")]:
        ax.set_xticks(xg)
        ax.set_xticklabels(sc_lbls)
        ax.set_title(ttl)
        ax.set_ylabel(yl)
        ax.legend()
    fig.tight_layout()
    saved["fig6_generalization"] = _save(fig, "ieee_fig6_scenario_generalization")

    return saved


def run_phase8_ieee_pipeline() -> Dict[str, Any]:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()

    pred_cmp = collect_prediction_comparison()
    ctrl_rows = run_8_controller_benchmark()
    gen_res = run_scenario_generalization()
    repro = collect_reproducibility_manifest()
    repro["phase8_eval_wall_sec"] = round(time.perf_counter() - t_start, 2)

    (RESULTS_DIR / "phase8_ieee_experiment_config.json").write_text(json.dumps(repro, indent=2), encoding="utf-8")
    figs = generate_ieee_figures(pred_cmp, ctrl_rows, gen_res)

    summary = {
        "reproducibility": repro,
        "prediction_comparison": pred_cmp,
        "controller_benchmark_8": ctrl_rows,
        "scenario_generalization": gen_res,
        "figures": figs,
    }
    (RESULTS_DIR / "phase8_ieee_results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Completed Phase 8 IEEE experiments in {repro['phase8_eval_wall_sec']}s -> results/phase8_ieee_results.json", flush=True)
    return summary


if __name__ == "__main__":
    run_phase8_ieee_pipeline()
