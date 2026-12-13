"""Stage 10 — Controlled Multi-Seed Benchmarking Harness for All 8 Mandatory Experiments.

Evaluates on genuine Eclipse SUMO + TraCI under identical network, traffic demand,
simulation duration, weather, emergency timing, and matching random seeds:
  1. fixed_time   : Fixed-Time Control (28s cycle + mandatory clearance)
  2. actuated     : Rule-Based Actuated Control
  3. dqn          : Double-DQN
  4. ppo          : PPO without LSTM / GNN
  5. lstm_ppo     : PPO + LSTM Temporal Predictions
  6. gnn_ppo      : PPO + GNN Spatial Embeddings
  7. lstm_gnn_ppo : PPO + LSTM + GNN
  8. full_ppo     : Full Proposed Model (PPO + LSTM + GNN + Weather & Emergency Awareness)

Reports Mean, SD, 95% Confidence Intervals, Paired t-test, Cohen's d, and Wilcoxon signed-rank p-values.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import numpy as np
import torch
from scipy import stats

from backend.rl_environment import AGENT_SPECS, OnlineSUMOLSTM, build_agent_state
from backend.sumo_controller import SUMOTraCIController
from models.rl_agents import DQNetwork, PPOActorCritic

ALL_8_STRATEGIES = [
    "fixed_time",
    "actuated",
    "dqn",
    "ppo",
    "lstm_ppo",
    "gnn_ppo",
    "lstm_gnn_ppo",
    "full_ppo",
]

STRATEGY_LABELS = {
    "fixed_time": "1. Fixed-Time (28s)",
    "actuated": "2. Actuated Control",
    "dqn": "3. DQN",
    "ppo": "4. PPO (No LSTM)",
    "lstm_ppo": "5. PPO + LSTM",
    "gnn_ppo": "6. PPO + GNN",
    "lstm_gnn_ppo": "7. PPO + LSTM + GNN",
    "full_ppo": "8. Full Proposed (Weather+EV)",
}

SCENARIO_CONFIGS = {
    "normal": {"label": "1. Normal Traffic", "weather": "clear", "demand_scale": 1.0, "emergency": False},
    "peak": {"label": "2. Peak Traffic", "weather": "clear", "demand_scale": 1.55, "emergency": False},
    "low": {"label": "3. Low Traffic", "weather": "clear", "demand_scale": 0.55, "emergency": False},
    "rain": {"label": "4. Rain", "weather": "rain", "demand_scale": 1.0, "emergency": False},
    "fog": {"label": "5. Fog", "weather": "fog", "demand_scale": 1.0, "emergency": False},
    "emergency": {"label": "6. Emergency Vehicle", "weather": "clear", "demand_scale": 1.0, "emergency": True},
    "peak_rain": {"label": "7. Peak + Rain", "weather": "rain", "demand_scale": 1.45, "emergency": False},
    "peak_emergency": {"label": "8. Peak + Emergency", "weather": "clear", "demand_scale": 1.50, "emergency": True},
    "rain_emergency": {"label": "9. Rain + Emergency", "weather": "rain", "demand_scale": 1.15, "emergency": True},
}


def _ci95_halfwidth(vals: List[float]) -> float:
    n = len(vals)
    if n < 2:
        return 0.0
    std = float(np.std(vals, ddof=1))
    se = std / math.sqrt(n)
    t_crit = float(stats.t.ppf(0.975, df=n - 1))
    return t_crit * se


def _stat_compare(baseline: List[float], candidate: List[float]) -> Dict[str, Any]:
    diffs = np.array(candidate, dtype=np.float64) - np.array(baseline, dtype=np.float64)
    n = len(diffs)
    mean_d = float(diffs.mean())
    std_d = float(diffs.std(ddof=1)) if n > 1 else 0.0
    se = std_d / math.sqrt(n) if n > 1 else 0.0
    if n > 1 and std_d > 1e-12:
        t_stat, p_ttest = stats.ttest_rel(candidate, baseline)
        t_stat, p_ttest = float(t_stat), float(p_ttest)
        t_crit = float(stats.t.ppf(0.975, df=n - 1))
        ci95 = t_crit * se
        cohens_d = mean_d / std_d
    else:
        t_stat, p_ttest, ci95, cohens_d = 0.0, 1.0, 0.0, 0.0

    try:
        if np.any(np.abs(diffs) > 1e-9) and n >= 3:
            _, p_wilcoxon = stats.wilcoxon(candidate, baseline)
            p_wilcoxon = float(p_wilcoxon)
        else:
            p_wilcoxon = 1.0
    except Exception:
        p_wilcoxon = p_ttest

    if mean_d < 0 and p_ttest < 0.05:
        verdict = "IMPROVED"
    elif mean_d > 0 and p_ttest < 0.05:
        verdict = "WORSE_THAN_BASELINE"
    else:
        verdict = "NO_SIGNIFICANT_DIFFERENCE"

    return {
        "n_seeds": n,
        "delta_mean": round(mean_d, 4),
        "ci95": round(ci95, 4),
        "t_stat": round(t_stat, 4),
        "p_value_ttest": round(p_ttest, 5),
        "p_value_wilcoxon": round(p_wilcoxon, 5),
        "cohens_d": round(cohens_d, 4),
        "verdict": verdict,
    }


def _agg_metric(vals: List[float]) -> Dict[str, float]:
    mean_v = float(np.mean(vals)) if vals else 0.0
    std_v = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
    ci95 = _ci95_halfwidth(vals)
    return {"mean": round(mean_v, 4), "std": round(std_v, 4), "ci95": round(ci95, 4)}


def run_single_episode(
    strat: str,
    seed: int,
    duration_sec: int,
    weather: str,
    demand_scale: float,
    emergency: bool,
    loaded_models: Dict[str, Any],
    lstm_predictor: Optional[OnlineSUMOLSTM],
) -> Dict[str, float]:
    spec = AGENT_SPECS.get(strat)
    use_gnn = bool(spec and spec.use_gnn)
    use_lstm = bool(spec and spec.use_lstm)
    use_ev = bool(spec and spec.use_emergency)

    ctrl = SUMOTraCIController(
        seed=seed,
        require_trained_gnn=use_gnn,
        demand_scale=demand_scale,
        emergency_priority_enabled=use_ev,
    )
    ctrl.weather = weather
    ctrl.start(demand_scale=demand_scale)
    if lstm_predictor is not None:
        lstm_predictor.reset()

    steps = duration_sec * 10
    waits, queues, speeds, inf_times_ms = [], [], [], []
    ev_dispatched = False
    last_lstm_vec = [0.0, 0.0, 0.0, 0.0]

    try:
        for step in range(steps):
            if emergency and not ev_dispatched and step == int(steps * 0.35):
                ctrl.dispatch_emergency("E")
                ev_dispatched = True

            frame = ctrl.step()
            if use_lstm and lstm_predictor is not None and (step % 50 == 0 or step == 0):
                last_lstm_vec, _ = lstm_predictor.update_and_predict(frame, push_sample=True)

            vehs = frame["vehicles"]
            if vehs:
                waits.append(float(np.mean([v["waitingTime"] for v in vehs])))
                speeds.append(float(np.mean([v["speed"] * 3.6 for v in vehs])))
            queues.append(float(frame["summary"]["totalQueue"]))

            allow_switch = bool(frame["signal"]["canSwitch"])
            ev_urgent = use_ev and ctrl.emergency_svc.needs_preemption_switch(
                frame["signal"]["phase"], allow_switch, True
            )

            if ev_urgent:
                t0 = time.perf_counter()
                ctrl.request_phase_switch()
                inf_times_ms.append((time.perf_counter() - t0) * 1000.0)
            elif step > 0 and step % 50 == 0:
                t0 = time.perf_counter()
                action = 0
                if strat == "fixed_time":
                    if frame["signal"]["phaseTimer"] >= 28.0 and allow_switch:
                        action = 1
                elif strat == "actuated":
                    app = frame["approaches"]
                    ns_q = app["N"]["queue"] + app["S"]["queue"]
                    ew_q = app["E"]["queue"] + app["W"]["queue"]
                    cur_q = ns_q if frame["signal"]["nsColor"] == "green" else ew_q
                    opp_q = ew_q if frame["signal"]["nsColor"] == "green" else ns_q
                    if allow_switch and (opp_q > cur_q + 2 or (cur_q == 0 and opp_q > 0)):
                        action = 1
                elif strat in loaded_models:
                    state, _ = build_agent_state(frame, strat, last_lstm_vec)
                    net = loaded_models[strat]
                    with torch.no_grad():
                        s_t = torch.tensor(state, dtype=torch.float32)
                        if spec and spec.algo == "dqn":
                            action = int(torch.argmax(net(s_t.unsqueeze(0))).item()) if allow_switch else 0
                        else:
                            action, _, _ = net.select_action(s_t, deterministic=True, allow_switch=allow_switch)
                if action == 1 and allow_switch:
                    ctrl.request_phase_switch()
                inf_times_ms.append((time.perf_counter() - t0) * 1000.0)

        sim_min = max(1e-6, duration_sec / 60.0)
        return {
            "seed": float(seed),
            "avg_wait_sec": round(float(np.mean(waits)) if waits else 0.0, 4),
            "avg_queue": round(float(np.mean(queues)) if queues else 0.0, 4),
            "avg_travel_time_sec": round(float(frame["summary"]["avgTravelTimeSec"]), 4),
            "throughput": float(ctrl.throughput_total),
            "avg_speed_kmh": round(float(np.mean(speeds)) if speeds else 0.0, 4),
            "co2_kg": round(ctrl.cumulative_co2_kg, 4),
            "fuel_l": round(ctrl.cumulative_fuel_l, 4),
            "ev_delay_sec": round(ctrl.emergency_wait_accum, 3),
            "switch_freq_per_min": round(ctrl.executed_switches / sim_min, 3),
            "inference_ms": round(float(np.mean(inf_times_ms)) if inf_times_ms else 0.0, 4),
            "executed_switches": float(ctrl.executed_switches),
            "yellow_transitions": float(ctrl.yellow_transitions),
        }
    finally:
        ctrl.close()


def run_native_sumo_benchmark(
    seeds: List[int],
    duration_sec: int = 180,
    scenario_id: str = "peak_emergency",
    run_matrix: bool = False,
) -> None:
    sc = SCENARIO_CONFIGS[scenario_id]
    loaded_models: Dict[str, Any] = {}
    for strat, spec in AGENT_SPECS.items():
        ckpt = f"models/checkpoints/sumo_{strat}_agent.pt"
        if not os.path.exists(ckpt):
            raise FileNotFoundError(
                f"Missing trained checkpoint '{ckpt}'. Run `python scripts/train_sumo_rl.py --agent all` first."
            )
        payload = torch.load(ckpt, map_location="cpu", weights_only=False)
        s_dim = int(payload["state_dim"])
        net = DQNetwork(s_dim, 2) if spec.algo == "dqn" else PPOActorCritic(s_dim, 2)
        net.load_state_dict(payload["state_dict"])
        net.eval()
        loaded_models[strat] = net

    lstm_predictor = OnlineSUMOLSTM(require_trained=True)

    results_by_strat: Dict[str, List[Dict[str, float]]] = {s: [] for s in ALL_8_STRATEGIES}
    for strat in ALL_8_STRATEGIES:
        print(f"[Benchmark: {scenario_id}] Evaluating {STRATEGY_LABELS[strat]} across seeds {seeds} ...", flush=True)
        for seed in seeds:
            ep_m = run_single_episode(
                strat=strat,
                seed=seed,
                duration_sec=duration_sec,
                weather=sc["weather"],
                demand_scale=sc["demand_scale"],
                emergency=sc["emergency"],
                loaded_models=loaded_models,
                lstm_predictor=lstm_predictor,
            )
            results_by_strat[strat].append(ep_m)

    fixed_waits = [r["avg_wait_sec"] for r in results_by_strat["fixed_time"]]
    act_waits = [r["avg_wait_sec"] for r in results_by_strat["actuated"]]
    summary = []
    for strat in ALL_8_STRATEGIES:
        runs = results_by_strat[strat]
        row = {
            "strategy": strat,
            "label": STRATEGY_LABELS[strat],
            "waiting_time_sec": _agg_metric([r["avg_wait_sec"] for r in runs]),
            "queue_length": _agg_metric([r["avg_queue"] for r in runs]),
            "travel_time_sec": _agg_metric([r["avg_travel_time_sec"] for r in runs]),
            "throughput_veh": _agg_metric([r["throughput"] for r in runs]),
            "avg_speed_kmh": _agg_metric([r["avg_speed_kmh"] for r in runs]),
            "co2_kg": _agg_metric([r["co2_kg"] for r in runs]),
            "fuel_l": _agg_metric([r["fuel_l"] for r in runs]),
            "ev_delay_sec": _agg_metric([r["ev_delay_sec"] for r in runs]),
            "switch_freq_per_min": _agg_metric([r["switch_freq_per_min"] for r in runs]),
            "inference_ms": _agg_metric([r["inference_ms"] for r in runs]),
            "vs_fixed_time_wait": (
                _stat_compare(fixed_waits, [r["avg_wait_sec"] for r in runs])
                if strat != "fixed_time"
                else {"verdict": "BASELINE"}
            ),
            "vs_actuated_wait": (
                _stat_compare(act_waits, [r["avg_wait_sec"] for r in runs])
                if strat not in ("fixed_time", "actuated")
                else {"verdict": "BASELINE"}
            ),
        }
        summary.append(row)

    os.makedirs("results", exist_ok=True)
    out = {
        "engine": "native_sumo_traci",
        "scenario": scenario_id,
        "scenario_config": sc,
        "seeds": seeds,
        "duration_sec": duration_sec,
        "summary": summary,
        "per_seed_runs": results_by_strat,
    }
    with open("results/native_sumo_benchmark.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    print("\n=== Native SUMO + TraCI 8-Experiment Benchmark (Identical Demand & Seeds) ===")
    for r in summary:
        w = r["waiting_time_sec"]
        q = r["queue_length"]
        tt = r["travel_time_sec"]
        ev = r["ev_delay_sec"]
        co2 = r["co2_kg"]
        print(
            f"  {r['label']:30s} | Wait={w['mean']:5.2f}±{w['std']:4.2f} (CI±{w['ci95']:4.2f}) | "
            f"Q={q['mean']:4.2f} | TT={tt['mean']:5.2f}s | CO2={co2['mean']:5.3f}kg | "
            f"EV={ev['mean']:4.2f}s | {r['vs_fixed_time_wait']['verdict']}"
        )

    if run_matrix:
        matrix_rows = []
        m_seeds = seeds[:3]
        for sc_id, sc_cfg in SCENARIO_CONFIGS.items():
            f_runs = [
                run_single_episode("fixed_time", s, 150, sc_cfg["weather"], sc_cfg["demand_scale"], sc_cfg["emergency"], loaded_models, lstm_predictor)
                for s in m_seeds
            ]
            p_runs = [
                run_single_episode("full_ppo", s, 150, sc_cfg["weather"], sc_cfg["demand_scale"], sc_cfg["emergency"], loaded_models, lstm_predictor)
                for s in m_seeds
            ]
            matrix_rows.append(
                {
                    "scenario": sc_cfg["label"],
                    "weather": sc_cfg["weather"],
                    "demand_scale": sc_cfg["demand_scale"],
                    "fixed_wait_sec": round(float(np.mean([x["avg_wait_sec"] for x in f_runs])), 3),
                    "full_ppo_wait_sec": round(float(np.mean([x["avg_wait_sec"] for x in p_runs])), 3),
                    "fixed_co2_kg": round(float(np.mean([x["co2_kg"] for x in f_runs])), 3),
                    "full_ppo_co2_kg": round(float(np.mean([x["co2_kg"] for x in p_runs])), 3),
                    "fixed_ev_delay_sec": round(float(np.mean([x["ev_delay_sec"] for x in f_runs])), 3),
                    "full_ppo_ev_delay_sec": round(float(np.mean([x["ev_delay_sec"] for x in p_runs])), 3),
                }
            )
        with open("results/native_sumo_9_scenarios.json", "w", encoding="utf-8") as f:
            json.dump(matrix_rows, f, indent=2)
        print("Saved 9-scenario matrix -> results/native_sumo_9_scenarios.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenario", choices=list(SCENARIO_CONFIGS.keys()), default="peak_emergency")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 108, 256, 512, 1024])
    parser.add_argument("--duration", type=int, default=180)
    parser.add_argument("--matrix", action="store_true", help="Also run all 9 scenario stress matrix")
    args = parser.parse_args()
    run_native_sumo_benchmark(
        seeds=args.seeds,
        duration_sec=args.duration,
        scenario_id=args.scenario,
        run_matrix=args.matrix,
    )
