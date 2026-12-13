"""Phase 7 Orchestrator — RL Training, Unseen-Seed Evaluation, Action Validity & Plots.

Trains improved Double-DQN and PPO variants in genuine Eclipse SUMO + TraCI,
evaluates on unseen random seeds [1001, 2002, 3003, 4004], verifies action masking,
yellow/all-red clearance transitions, and inference latency, and saves plots + JSON.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from backend.rl_environment import AGENT_SPECS, OnlineSUMOLSTM, SUMOTrafficRLEnv
from models.rl_agents import DQNetwork, PPOActorCritic, ReplayDQNAgent
from scripts.run_benchmarks import run_single_episode
from scripts.train_sumo_rl import train_native_sumo_rl

UNSEEN_SEEDS = [1001, 2002, 3003, 4004]


def _load_trained_rl_models() -> Dict[str, Any]:
    loaded: Dict[str, Any] = {}
    for strat, spec in AGENT_SPECS.items():
        ckpt = ROOT_DIR / "models" / "checkpoints" / f"sumo_{strat}_agent.pt"
        payload = torch.load(ckpt, map_location="cpu", weights_only=False)
        s_dim = int(payload["state_dict"][list(payload["state_dict"].keys())[0]].shape[1])
        net = DQNetwork(s_dim, 2) if spec.algo == "dqn" else PPOActorCritic(s_dim, 2)
        net.load_state_dict(payload["state_dict"])
        net.eval()
        loaded[strat] = net
    return loaded


def verify_action_validity_and_latency(loaded_models: Dict[str, Any]) -> Dict[str, Any]:
    # 1. Policy-level masking checks
    ppo_net: PPOActorCritic = loaded_models["full_ppo"]
    s_ppo = torch.randn(18, dtype=torch.float32)
    masked_acts = [ppo_net.select_action(s_ppo, deterministic=True, allow_switch=False)[0] for _ in range(20)]

    dqn_agent = ReplayDQNAgent(state_dim=7, action_dim=2)
    dqn_agent.q_net.load_state_dict(loaded_models["dqn"].state_dict())
    masked_dqn = [dqn_agent.select_action(np.zeros(7, dtype=np.float32), epsilon=1.0, allow_switch=False) for _ in range(20)]

    # 2. Live SUMO env action validity & safe clearance transitions
    env = SUMOTrafficRLEnv(agent_type="full_ppo", decision_interval_sec=5.0, seed=1001, require_trained_encoders=True)
    try:
        s0, info0 = env.reset(seed=1001, weather="clear", demand_scale=1.0)
        # At t=0.1s (< 8.0s min_green), action=1 MUST be blocked by controller
        assert info0["frame"]["signal"]["canSwitch"] is False
        _, _, step1_info = env.step(1)
        early_blocked = env.ctrl.blocked_early_switches
        phase_after_early = step1_info["frame"]["signal"]["phase"]

        # Step past min_green (t=10.1s >= 8.0s), request switch -> must transition through NS_YELLOW -> ALL_RED -> EW_GREEN
        _, _, step2_info = env.step(0)  # now t=10.1s, canSwitch=True
        can_sw_now = step2_info["frame"]["signal"]["canSwitch"]
        _, _, step3_info = env.step(1)  # switches -> NS_YELLOW(3s) + ALL_RED(1s) + 1s EW_GREEN = EW_GREEN after 5s!
        phase_after_valid = step3_info["frame"]["signal"]["phase"]
        y_cnt = env.ctrl.yellow_transitions
        ar_cnt = env.ctrl.all_red_transitions
    finally:
        env.close()

    # 3. Inference latency benchmark (500 forward passes per controller)
    latencies: Dict[str, Dict[str, float]] = {}
    for name in ("dqn", "ppo", "full_ppo"):
        net = loaded_models[name]
        s_dim = AGENT_SPECS[name].state_dim
        x_in = torch.randn(s_dim, dtype=torch.float32)
        times_ms: List[float] = []
        with torch.no_grad():
            for _ in range(500):
                t0 = time.perf_counter()
                if AGENT_SPECS[name].algo == "dqn":
                    _ = int(torch.argmax(net(x_in.unsqueeze(0))).item())
                else:
                    _ = net.select_action(x_in, deterministic=True, allow_switch=True)[0]
                times_ms.append((time.perf_counter() - t0) * 1000.0)
        arr = np.array(times_ms, dtype=np.float64)
        latencies[name] = {
            "mean_ms": round(float(arr.mean()), 4),
            "p95_ms": round(float(np.percentile(arr, 95)), 4),
            "max_ms": round(float(arr.max()), 4),
        }

    return {
        "ppo_masked_actions_all_zero": all(a == 0 for a in masked_acts),
        "dqn_masked_actions_all_zero": all(a == 0 for a in masked_dqn),
        "live_sumo_early_switch_blocked_count": early_blocked,
        "live_sumo_phase_after_blocked_switch": phase_after_early,
        "live_sumo_can_switch_at_10s": can_sw_now,
        "live_sumo_phase_after_valid_switch": phase_after_valid,
        "live_sumo_yellow_transitions": y_cnt,
        "live_sumo_all_red_transitions": ar_cnt,
        "inference_latency_ms": latencies,
    }


def evaluate_unseen_seeds(loaded_models: Dict[str, Any]) -> Dict[str, Any]:
    lstm_pred = OnlineSUMOLSTM(require_trained=True)
    strategies = ["fixed_time", "actuated", "dqn", "ppo", "full_ppo"]
    scenarios = {
        "unseen_rain": {"weather": "rain", "demand_scale": 1.20, "emergency": False},
        "unseen_peak_emergency": {"weather": "clear", "demand_scale": 1.45, "emergency": True},
    }

    results: Dict[str, Any] = {}
    for sc_name, sc in scenarios.items():
        sc_rows: Dict[str, Any] = {}
        for strat in strategies:
            runs = [
                run_single_episode(
                    strat=strat,
                    seed=sd,
                    duration_sec=180,
                    weather=sc["weather"],
                    demand_scale=sc["demand_scale"],
                    emergency=sc["emergency"],
                    loaded_models=loaded_models,
                    lstm_predictor=lstm_pred if (strat in AGENT_SPECS and AGENT_SPECS[strat].use_lstm) else None,
                )
                for sd in UNSEEN_SEEDS
            ]
            def _agg(k: str) -> Dict[str, float]:
                vals = [r[k] for r in runs]
                return {
                    "mean": round(float(np.mean(vals)), 4),
                    "std": round(float(np.std(vals, ddof=1)), 4),
                }

            sc_rows[strat] = {
                "avg_wait_sec": _agg("avg_wait_sec"),
                "avg_queue": _agg("avg_queue"),
                "throughput": _agg("throughput"),
                "avg_speed_kmh": _agg("avg_speed_kmh"),
                "co2_kg": _agg("co2_kg"),
                "ev_delay_sec": _agg("ev_delay_sec"),
                "switch_freq_per_min": _agg("switch_freq_per_min"),
                "per_seed": runs,
            }
            print(
                f"  [{sc_name:21s} | {strat:10s}] Wait={sc_rows[strat]['avg_wait_sec']['mean']:.3f}s "
                f"| Q={sc_rows[strat]['avg_queue']['mean']:.2f} | TP={sc_rows[strat]['throughput']['mean']:.1f} "
                f"| EV={sc_rows[strat]['ev_delay_sec']['mean']:.2f}s | Sw={sc_rows[strat]['switch_freq_per_min']['mean']:.2f}/min",
                flush=True,
            )
        results[sc_name] = sc_rows
    return results


def generate_phase7_plots(histories: Dict[str, List[Dict[str, Any]]], unseen_eval: Dict[str, Any]) -> Dict[str, Dict[str, str]]:
    plots_dir = ROOT_DIR / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    saved: Dict[str, Dict[str, str]] = {}

    def _save(fig: plt.Figure, stem: str) -> Dict[str, str]:
        png_p = plots_dir / f"{stem}.png"
        svg_p = plots_dir / f"{stem}.svg"
        fig.savefig(png_p, dpi=180, bbox_inches="tight")
        fig.savefig(svg_p, bbox_inches="tight")
        plt.close(fig)
        return {"png": str(png_p.relative_to(ROOT_DIR)), "svg": str(svg_p.relative_to(ROOT_DIR))}

    # Figure 1: Training Curves (Reward, Waiting Time, Queue, Throughput)
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 7.5))
    plot_specs = [
        ("dqn", "Double-DQN", "#f59e0b", "--"),
        ("ppo", "PPO (Base)", "#64748b", ":"),
        ("lstm_gnn_ppo", "PPO + LSTM + GNN", "#059669", "-."),
        ("full_ppo", "Full Proposed PPO", "#2563eb", "-"),
    ]
    panels = [
        (axes[0, 0], "total_reward", "Episode Total Reward", "Reward"),
        (axes[0, 1], "avg_wait_sec", "Training Avg Waiting Time (s)", "Avg Wait (s)"),
        (axes[1, 0], "avg_queue", "Training Avg Queue Length (veh)", "Queue (veh)"),
        (axes[1, 1], "throughput", "Training Episode Throughput (veh)", "Throughput (veh)"),
    ]
    for ax, metric, title, ylabel in panels:
        for key, lbl, col, ls in plot_specs:
            hist = histories[key]
            eps = [h["episode"] for h in hist]
            vals = [h[metric] for h in hist]
            # Plot 4-episode curriculum moving average so rain/fog oscillations stay readable alongside faint raw
            ax.plot(eps, vals, color=col, alpha=0.22, lw=1.0)
            if len(vals) >= 4:
                ma = np.convolve(vals, np.ones(4) / 4.0, mode="valid")
                ax.plot(eps[3:], ma, color=col, ls=ls, lw=2.0, label=f"{lbl} (4-ep MA)")
            else:
                ax.plot(eps, vals, color=col, ls=ls, lw=2.0, label=lbl)
        ax.set_title(title)
        ax.set_xlabel("Episode")
        ax.set_ylabel(ylabel)
        ax.legend(fontsize=7.5)
        ax.grid(True, alpha=0.25)

    fig.tight_layout()
    saved["training_curves"] = _save(fig, "phase7_rl_training_curves")

    # Figure 2: Unseen Seeds Evaluation
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.6))
    strats = ["fixed_time", "actuated", "dqn", "ppo", "full_ppo"]
    s_labels = ["Fixed-Time", "Actuated", "DQN", "PPO", "Full PPO"]
    s_cols = ["#94a3b8", "#64748b", "#f59e0b", "#059669", "#2563eb"]
    x = np.arange(len(strats))

    sc_ev = unseen_eval["unseen_peak_emergency"]
    sc_rn = unseen_eval["unseen_rain"]

    w = 0.36
    axes[0].bar(x - w / 2, [sc_rn[s]["avg_wait_sec"]["mean"] for s in strats], width=w, color="#38bdf8", label="Unseen Rain")
    axes[0].bar(x + w / 2, [sc_ev[s]["avg_wait_sec"]["mean"] for s in strats], width=w, color="#2563eb", label="Unseen Peak+EV")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(s_labels, rotation=15, fontsize=8.5)
    axes[0].set_ylabel("Mean Wait Time (s)")
    axes[0].set_title("Unseen-Seed Avg Waiting Time")
    axes[0].legend(fontsize=8)
    axes[0].grid(True, axis="y", alpha=0.25)

    axes[1].bar(x - w / 2, [sc_rn[s]["avg_queue"]["mean"] for s in strats], width=w, color="#38bdf8", label="Unseen Rain")
    axes[1].bar(x + w / 2, [sc_ev[s]["avg_queue"]["mean"] for s in strats], width=w, color="#2563eb", label="Unseen Peak+EV")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(s_labels, rotation=15, fontsize=8.5)
    axes[1].set_ylabel("Mean Queue (veh)")
    axes[1].set_title("Unseen-Seed Avg Queue Length")
    axes[1].legend(fontsize=8)
    axes[1].grid(True, axis="y", alpha=0.25)

    axes[2].bar(x, [sc_ev[s]["ev_delay_sec"]["mean"] for s in strats], width=0.55, color=s_cols)
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(s_labels, rotation=15, fontsize=8.5)
    axes[2].set_ylabel("EV Delay (s)")
    axes[2].set_title("Unseen Peak+EV Emergency Delay")
    axes[2].grid(True, axis="y", alpha=0.25)

    fig.tight_layout()
    saved["unseen_eval"] = _save(fig, "phase7_unseen_seeds_eval")
    return saved


def main() -> None:
    print("[1/4] Training DQN & all PPO variants in genuine SUMO+TraCI...", flush=True)
    histories: Dict[str, List[Dict[str, Any]]] = {}
    configs: Dict[str, Any] = {}
    for ag in AGENT_SPECS.keys():
        res = train_native_sumo_rl(ag, episodes=36, episode_sec=150, decision_interval_sec=5.0, seed=42)
        histories[ag] = res["history"]
        configs[ag] = res["metadata"]

    print("[2/4] Loading trained RL models & testing action validity + latency...", flush=True)
    loaded_models = _load_trained_rl_models()
    validity_and_latency = verify_action_validity_and_latency(loaded_models)

    print(f"[3/4] Evaluating on unseen random seeds {UNSEEN_SEEDS}...", flush=True)
    unseen_eval = evaluate_unseen_seeds(loaded_models)

    print("[4/4] Generating Phase 7 RL curves & unseen evaluation plots...", flush=True)
    plot_files = generate_phase7_plots(histories, unseen_eval)

    summary = {
        "training_seed": 42,
        "unseen_eval_seeds": UNSEEN_SEEDS,
        "agent_configs": configs,
        "action_validity_and_latency": validity_and_latency,
        "unseen_seeds_evaluation": unseen_eval,
        "plot_files": plot_files,
    }
    out_path = ROOT_DIR / "results" / "phase7_rl_experiments.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved Phase 7 RL results -> {out_path.relative_to(ROOT_DIR)}", flush=True)


if __name__ == "__main__":
    main()
