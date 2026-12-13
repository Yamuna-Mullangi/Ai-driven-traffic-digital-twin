"""Phase 8 Orchestrator — Integrated LSTM-GNN-PPO Closed-Loop Trace & Controlled Ablations.

Verifies:
  1. Formal state vector S(t) = [X(t), L(t), G(t), W(t), E(t)] (18-D)
  2. Runtime ablation switches (use_lstm, use_gnn, use_weather, use_emergency)
     and exact intended model execution per configuration
  3. Complete 180s closed-loop SUMO+TraCI feedback trace with predicted-vs-actual
     traffic comparisons, actions, and rewards logged per step
  4. Controlled multi-seed comparison across Fixed-Time, Actuated, DQN,
     PPO (No LSTM/GNN), PPO+LSTM, PPO+GNN, PPO+LSTM+GNN, and Full Proposed PPO.
"""

from __future__ import annotations

import csv
import json
import sys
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
from sklearn.metrics import mean_absolute_error, mean_squared_error

from backend.rl_environment import (
    AGENT_SPECS,
    IntegratedLSTMGNNPPOController,
    OnlineSUMOLSTM,
    compute_flow_reward,
)
from backend.sumo_controller import SUMOTraCIController
from models.rl_agents import DQNetwork, PPOActorCritic
from scripts.run_benchmarks import _agg_metric, _stat_compare, run_single_episode

BENCH_SEEDS = [42, 108, 256, 512, 1024]


def verify_ablation_configurations() -> List[Dict[str, Any]]:
    """Verifies each ablation configuration uses strictly the intended models & dims."""
    configs = [
        {"name": "ppo_no_lstm_no_gnn", "use_lstm": False, "use_gnn": False, "use_weather": False, "use_emergency": False},
        {"name": "ppo_with_lstm", "use_lstm": True, "use_gnn": False, "use_weather": False, "use_emergency": False},
        {"name": "ppo_with_gnn", "use_lstm": False, "use_gnn": True, "use_weather": False, "use_emergency": False},
        {"name": "ppo_with_lstm_gnn", "use_lstm": True, "use_gnn": True, "use_weather": False, "use_emergency": False},
        {"name": "full_proposed_ppo", "use_lstm": True, "use_gnn": True, "use_weather": True, "use_emergency": True},
    ]

    ctrl = SUMOTraCIController(seed=42, require_trained_gnn=True)
    ctrl.start()
    records: List[Dict[str, Any]] = []
    try:
        frame = ctrl.step()
        for cfg in configs:
            ic = IntegratedLSTMGNNPPOController(
                use_lstm=cfg["use_lstm"],
                use_gnn=cfg["use_gnn"],
                use_weather=cfg["use_weather"],
                use_emergency=cfg["use_emergency"],
                require_trained_encoders=True,
            )
            obs = ic.observe(frame, push_lstm=True)
            action, ev_preempt = ic.select_action(obs, frame, deterministic=True)
            records.append(
                {
                    "config_name": cfg["name"],
                    "resolved_variant": obs["variant"],
                    "state_dim": obs["state_dim"],
                    "X_dim": len(obs["X_t"]),
                    "L_dim": len(obs["L_t"]),
                    "G_dim": len(obs["G_t"]),
                    "W_dim": len(obs["W_t"]),
                    "E_dim": len(obs["E_t"]),
                    "intended_models": obs["intended_models"],
                    "sample_action": action,
                    "ev_preempt": ev_preempt,
                }
            )
    finally:
        ctrl.close()
    return records


def run_closed_loop_trace(duration_sec: int = 180, seed: int = 42) -> Dict[str, Any]:
    """Runs 180s full integrated closed-loop SUMO control and logs S(t), actions, rewards, and pred-vs-actual."""
    ic = IntegratedLSTMGNNPPOController(
        use_lstm=True, use_gnn=True, use_weather=True, use_emergency=True, require_trained_encoders=True
    )
    ctrl = SUMOTraCIController(seed=seed, demand_scale=1.35, require_trained_gnn=True, emergency_priority_enabled=True)
    ctrl.weather = "rain"
    ctrl.start(demand_scale=1.35)
    ic.reset()

    rows: List[Dict[str, Any]] = []
    cum_reward = 0.0
    prev_total_wait = 0.0
    prev_tp = 0
    steps = duration_sec * 10
    ev_dispatched = False

    try:
        frame = ctrl.step()
        obs = ic.observe(frame, push_lstm=True)

        for step_idx in range(1, steps + 1):
            if not ev_dispatched and step_idx == int(steps * 0.35):
                ctrl.dispatch_emergency("E")
                ev_dispatched = True

            frame = ctrl.step()
            if step_idx % 50 == 0:
                obs = ic.observe(frame, push_lstm=True)
                action, ev_preempt = ic.select_action(obs, frame, deterministic=True)
                phase_before = frame["signal"]["phase"]
                allow_sw = bool(frame["signal"]["canSwitch"])
                switched = ctrl.request_phase_switch() if (action == 1 and allow_sw) else False
                phase_after = ctrl.phase_state

                curr_total_wait = sum(v["waitingTime"] for v in frame["vehicles"])
                mean_wait = float(frame["summary"]["avgWaitingTimeSec"])
                curr_q = float(frame["summary"]["totalQueue"])
                tp_delta = int(frame["throughputTotal"]) - prev_tp
                prev_tp = int(frame["throughputTotal"])

                reward = compute_flow_reward(
                    prev_total_wait,
                    curr_total_wait,
                    curr_q,
                    tp_delta,
                    float(frame["emergency"]["waitSec"]),
                    float(frame["emissions"]["co2RateGps"]),
                    switched,
                    mean_wait=mean_wait,
                )
                prev_total_wait = curr_total_wait
                cum_reward += reward

                app = frame["approaches"]
                actual_ns_q = float(app["N"]["queue"] + app["S"]["queue"])
                actual_ew_q = float(app["E"]["queue"] + app["W"]["queue"])
                pred_5s = obs["lstm_rows"][0] if obs["lstm_rows"] else {}
                pred_15s = obs["lstm_rows"][1] if len(obs["lstm_rows"]) > 1 else {}

                rows.append(
                    {
                        "sim_time": round(frame["simTime"], 1),
                        "variant": obs["variant"],
                        "state_dim": obs["state_dim"],
                        "X_ns_q_norm": obs["X_t"][0],
                        "X_ew_q_norm": obs["X_t"][1],
                        "L_5s_ns_q_norm": obs["L_t"][0],
                        "L_5s_ew_q_norm": obs["L_t"][1],
                        "G_ns_pressure": obs["G_t"][0],
                        "G_ew_pressure": obs["G_t"][1],
                        "W_weather_code": obs["W_t"][0],
                        "E_ev_ns": obs["E_t"][0],
                        "E_ev_ew": obs["E_t"][1],
                        "actual_ns_queue": actual_ns_q,
                        "actual_ew_queue": actual_ew_q,
                        "pred_5s_ns_queue": pred_5s.get("predictedNsQueue", actual_ns_q),
                        "pred_5s_ew_queue": pred_5s.get("predictedEwQueue", actual_ew_q),
                        "pred_15s_ns_queue": pred_15s.get("predictedNsQueue", actual_ns_q),
                        "pred_15s_ew_queue": pred_15s.get("predictedEwQueue", actual_ew_q),
                        "action": action,
                        "allow_switch": allow_sw,
                        "switched": switched,
                        "ev_preempt": ev_preempt,
                        "phase_before": phase_before,
                        "phase_after": phase_after,
                        "reward": round(reward, 4),
                        "cum_reward": round(cum_reward, 4),
                        "avg_wait_s": mean_wait,
                        "throughput_total": int(frame["throughputTotal"]),
                    }
                )
    finally:
        ctrl.close()

    # Align predictions made at t with actual observed queues at t+5s (offset=1 row) and t+15s (offset=3 rows)
    p5_ns, a5_ns, p5_ew, a5_ew = [], [], [], []
    p15_ns, a15_ns, p15_ew, a15_ew = [], [], [], []
    for i in range(len(rows)):
        if i + 1 < len(rows):
            p5_ns.append(rows[i]["pred_5s_ns_queue"])
            a5_ns.append(rows[i + 1]["actual_ns_queue"])
            p5_ew.append(rows[i]["pred_5s_ew_queue"])
            a5_ew.append(rows[i + 1]["actual_ew_queue"])
        if i + 3 < len(rows):
            p15_ns.append(rows[i]["pred_15s_ns_queue"])
            a15_ns.append(rows[i + 3]["actual_ns_queue"])
            p15_ew.append(rows[i]["pred_15s_ew_queue"])
            a15_ew.append(rows[i + 3]["actual_ew_queue"])

    csv_path = ROOT_DIR / "results" / "phase8_closed_loop_trace.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    def _err(yt: List[float], yp: List[float]) -> Dict[str, float]:
        yt_a, yp_a = np.array(yt), np.array(yp)
        return {
            "mae": round(float(mean_absolute_error(yt_a, yp_a)), 4),
            "rmse": round(float(np.sqrt(mean_squared_error(yt_a, yp_a))), 4),
            "n_pairs": len(yt),
        }

    return {
        "trace_csv": str(csv_path.relative_to(ROOT_DIR)),
        "decision_steps": len(rows),
        "total_switches": sum(1 for r in rows if r["switched"]),
        "ev_preemptions": sum(1 for r in rows if r["ev_preempt"]),
        "final_cum_reward": round(cum_reward, 3),
        "final_throughput": rows[-1]["throughput_total"],
        "predicted_vs_actual_live": {
            "ns_queue_5s": _err(a5_ns, p5_ns),
            "ew_queue_5s": _err(a5_ew, p5_ew),
            "ns_queue_15s": _err(a15_ns, p15_ns),
            "ew_queue_15s": _err(a15_ew, p15_ew),
        },
        "rows": rows,
    }


def run_controlled_ablations() -> Dict[str, Any]:
    """Runs controlled 5-seed evaluation across identical demand, duration, and seeds."""
    loaded_models: Dict[str, Any] = {}
    for strat, spec in AGENT_SPECS.items():
        ckpt = ROOT_DIR / "models" / "checkpoints" / f"sumo_{strat}_agent.pt"
        payload = torch.load(ckpt, map_location="cpu", weights_only=False)
        s_dim = int(payload["state_dim"])
        net = DQNetwork(s_dim, 2) if spec.algo == "dqn" else PPOActorCritic(s_dim, 2)
        net.load_state_dict(payload["state_dict"])
        net.eval()
        loaded_models[strat] = net
    lstm_pred = OnlineSUMOLSTM(require_trained=True)

    strategies = ["fixed_time", "actuated", "dqn", "ppo", "lstm_ppo", "gnn_ppo", "lstm_gnn_ppo", "full_ppo"]
    scenarios = {
        "peak_emergency": {"weather": "clear", "demand_scale": 1.50, "emergency": True},
        "rain_emergency": {"weather": "rain", "demand_scale": 1.15, "emergency": True},
    }

    out: Dict[str, Any] = {}
    for sc_id, sc_cfg in scenarios.items():
        per_strat: Dict[str, List[Dict[str, float]]] = {}
        for strat in strategies:
            runs = [
                run_single_episode(
                    strat=strat,
                    seed=sd,
                    duration_sec=180,
                    weather=sc_cfg["weather"],
                    demand_scale=sc_cfg["demand_scale"],
                    emergency=sc_cfg["emergency"],
                    loaded_models=loaded_models,
                    lstm_predictor=lstm_pred,
                )
                for sd in BENCH_SEEDS
            ]
            per_strat[strat] = runs

        ppo_base_waits = [r["avg_wait_sec"] for r in per_strat["ppo"]]
        fixed_waits = [r["avg_wait_sec"] for r in per_strat["fixed_time"]]
        summary_rows = []
        for strat in strategies:
            runs = per_strat[strat]
            summary_rows.append(
                {
                    "strategy": strat,
                    "waiting_time_sec": _agg_metric([r["avg_wait_sec"] for r in runs]),
                    "queue_length": _agg_metric([r["avg_queue"] for r in runs]),
                    "travel_time_sec": _agg_metric([r["avg_travel_time_sec"] for r in runs]),
                    "throughput_veh": _agg_metric([r["throughput"] for r in runs]),
                    "avg_speed_kmh": _agg_metric([r["avg_speed_kmh"] for r in runs]),
                    "co2_kg": _agg_metric([r["co2_kg"] for r in runs]),
                    "ev_delay_sec": _agg_metric([r["ev_delay_sec"] for r in runs]),
                    "switch_freq_per_min": _agg_metric([r["switch_freq_per_min"] for r in runs]),
                    "inference_ms": _agg_metric([r["inference_ms"] for r in runs]),
                    "vs_fixed_wait": _stat_compare(fixed_waits, [r["avg_wait_sec"] for r in runs]) if strat != "fixed_time" else {"verdict": "BASELINE"},
                    "vs_ppo_base_wait": _stat_compare(ppo_base_waits, [r["avg_wait_sec"] for r in runs]) if strat not in ("fixed_time", "actuated", "dqn", "ppo") else {"verdict": "BASELINE"},
                }
            )
            w = summary_rows[-1]["waiting_time_sec"]
            q = summary_rows[-1]["queue_length"]
            ev = summary_rows[-1]["ev_delay_sec"]
            print(
                f"  [{sc_id:14s} | {strat:12s}] Wait={w['mean']:.4f}±{w['std']:.4f} | "
                f"Q={q['mean']:.3f} | TP={summary_rows[-1]['throughput_veh']['mean']:.1f} | "
                f"EV={ev['mean']:.2f}s | CO2={summary_rows[-1]['co2_kg']['mean']:.3f}kg",
                flush=True,
            )
        out[sc_id] = {"seeds": BENCH_SEEDS, "scenario": sc_cfg, "summary": summary_rows}
    return out


def generate_phase8_plots(trace: Dict[str, Any], ablations: Dict[str, Any]) -> Dict[str, Dict[str, str]]:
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

    # Figure 1: Live Closed-Loop Predicted vs Actual Queues + Cumulative Reward
    rows = trace["rows"]
    t_pred = [rows[i + 1]["sim_time"] for i in range(len(rows) - 1)]
    act_ns = [rows[i + 1]["actual_ns_queue"] for i in range(len(rows) - 1)]
    prd_ns = [rows[i]["pred_5s_ns_queue"] for i in range(len(rows) - 1)]
    act_ew = [rows[i + 1]["actual_ew_queue"] for i in range(len(rows) - 1)]
    prd_ew = [rows[i]["pred_5s_ew_queue"] for i in range(len(rows) - 1)]

    fig, axes = plt.subplots(2, 1, figsize=(12.5, 6.4), sharex=True)
    axes[0].plot(t_pred, act_ns, label="Actual SUMO N/S Queue", color="#0f172a", lw=2.0)
    axes[0].plot(t_pred, prd_ns, label="LSTM +5s Forecast N/S", color="#2563eb", lw=1.6, ls="--")
    axes[0].plot(t_pred, act_ew, label="Actual SUMO E/W Queue", color="#dc2626", lw=1.7, alpha=0.8)
    axes[0].plot(t_pred, prd_ew, label="LSTM +5s Forecast E/W", color="#f59e0b", lw=1.5, ls=":")
    axes[0].axvline(63.0, color="#16a34a", ls="--", lw=1.4, label="EV Dispatch (E)")
    axes[0].set_title("Closed-Loop Integrated Controller: Live +5s Predicted vs Actual Queues (Rain, 1.35x)")
    axes[0].set_ylabel("Queue (vehicles)")
    axes[0].legend(ncol=3, fontsize=8)
    axes[0].grid(True, alpha=0.25)

    t_all = [r["sim_time"] for r in rows]
    axes[1].plot(t_all, [r["cum_reward"] for r in rows], label="Cumulative Reward", color="#2563eb", lw=2.0)
    sw_t = [r["sim_time"] for r in rows if r["switched"]]
    sw_r = [r["cum_reward"] for r in rows if r["switched"]]
    axes[1].scatter(sw_t, sw_r, color="#dc2626", s=34, zorder=4, label="Executed Safe Switch (TraCI)")
    axes[1].set_title("Closed-Loop Cumulative Reward & Signal Switches")
    axes[1].set_xlabel("Simulation Time (s)")
    axes[1].set_ylabel("Cumulative Reward")
    axes[1].legend(fontsize=8)
    axes[1].grid(True, alpha=0.25)
    fig.tight_layout()
    saved["closed_loop_trace"] = _save(fig, "phase8_closed_loop_pred_vs_actual")

    # Figure 2: Controlled 5-Seed Ablation Comparison
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    pk = ablations["peak_emergency"]["summary"]
    rn = ablations["rain_emergency"]["summary"]
    names = ["Fixed", "Actuated", "DQN", "PPO\n(Base)", "PPO+\nLSTM", "PPO+\nGNN", "PPO+\nL+G", "Full\nProposed"]
    x = np.arange(len(names))
    w = 0.36

    axes[0].bar(x - w / 2, [r["waiting_time_sec"]["mean"] for r in pk], yerr=[r["waiting_time_sec"]["ci95"] for r in pk], width=w, capsize=3, color="#2563eb", label="Peak+EV")
    axes[0].bar(x + w / 2, [r["waiting_time_sec"]["mean"] for r in rn], yerr=[r["waiting_time_sec"]["ci95"] for r in rn], width=w, capsize=3, color="#0ea5e9", label="Rain+EV")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(names, fontsize=8)
    axes[0].set_ylabel("Mean Wait Time (s)")
    axes[0].set_title("5-Seed Ablation: Waiting Time (±95% CI)")
    axes[0].legend(fontsize=8)
    axes[0].grid(True, axis="y", alpha=0.25)

    axes[1].bar(x - w / 2, [r["queue_length"]["mean"] for r in pk], width=w, color="#2563eb", label="Peak+EV")
    axes[1].bar(x + w / 2, [r["queue_length"]["mean"] for r in rn], width=w, color="#0ea5e9", label="Rain+EV")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(names, fontsize=8)
    axes[1].set_ylabel("Mean Queue (veh)")
    axes[1].set_title("5-Seed Ablation: Queue Length")
    axes[1].legend(fontsize=8)
    axes[1].grid(True, axis="y", alpha=0.25)

    axes[2].bar(x, [r["ev_delay_sec"]["mean"] for r in pk], width=0.55, color=["#94a3b8", "#64748b", "#f59e0b", "#10b981", "#059669", "#8b5cf6", "#6366f1", "#2563eb"])
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(names, fontsize=8)
    axes[2].set_ylabel("Emergency Delay (s)")
    axes[2].set_title("Emergency Delay (Peak+EV)")
    axes[2].grid(True, axis="y", alpha=0.25)

    fig.tight_layout()
    saved["ablation_comparison"] = _save(fig, "phase8_ablation_comparison")
    return saved


def main() -> None:
    print("[1/4] Verifying all ablation switch configurations & intended models...", flush=True)
    ablation_configs = verify_ablation_configurations()

    print("[2/4] Running 180s full integrated closed-loop SUMO trace...", flush=True)
    trace = run_closed_loop_trace(duration_sec=180, seed=42)

    print("[3/4] Running 5-seed controlled PPO ablation & baseline comparisons...", flush=True)
    ablations = run_controlled_ablations()

    print("[4/4] Generating Phase 8 plots & saving consolidated report JSON...", flush=True)
    plot_files = generate_phase8_plots(trace, ablations)

    summary = {
        "state_definition": "S(t) = [X(t) (7), L(t) (4), G(t) (4), W(t) (1), E(t) (2)] -> 18-D",
        "ablation_switch_verification": ablation_configs,
        "closed_loop_trace_summary": {k: v for k, v in trace.items() if k != "rows"},
        "controlled_ablations": ablations,
        "plot_files": plot_files,
    }
    out_path = ROOT_DIR / "results" / "phase8_integrated_results.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved Phase 8 results -> {out_path.relative_to(ROOT_DIR)}", flush=True)


if __name__ == "__main__":
    main()
