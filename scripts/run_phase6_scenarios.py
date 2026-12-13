"""Phase 6: Dynamic Traffic Scenario Management (Emergency, Weather, Demand Scaling & Emissions).

Extends the validated Phase 5 integrated controller (`phase5_lstm_gnn_ppo.pt`) inside
`GymSUMOSignalEnv` (with `EmergencyService` preemption/hold and HBEFA3 emissions + NOx):
  - Task 1: Emergency vehicle generation, route tracking, distance-to-intersection, safe transition & release
  - Task 2: Clear / Rain / Fog physics calibration (speed limits, minGap, tau, decel, sigma) & dataset comparison
  - Task 3: Demand scaling sweep (0.5x, 1.0x, 1.5x, 2.0x)
  - Task 4: Normal, Congested, Emergency, Rain, Fog, and Combined scenario comparisons
  - Task 5: EV travel time, EV wait time, general wait, queue length, throughput, CO2, NOx, fuel

NOTE: All evaluated runs are explicitly tagged as SUMO/TraCI simulation-generated experiments.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from backend.emission_calculator import get_weather_profile
from backend.rl_environment import (
    GymSUMOSignalEnv,
    Phase5RLInferenceController,
    RewardWeights,
)

RESULTS_DIR = ROOT_DIR / "results"
PLOTS_DIR = ROOT_DIR / "plots"

SIMULATION_DISCLAIMER = (
    "SIMULATION-GENERATED EXPERIMENT: All traffic trajectories, signal timings, delays, "
    "and HBEFA3 emissions in Phase 6 are generated inside Eclipse SUMO + TraCI rather than real-world field sensors."
)


def _agg(vals: List[float]) -> Dict[str, float]:
    n = len(vals)
    m = float(np.mean(vals)) if vals else 0.0
    s = float(np.std(vals, ddof=1)) if n > 1 else 0.0
    return {"mean": round(m, 4), "std": round(s, 4)}


def inspect_weather_dataset_alignment() -> Dict[str, Any]:
    """Summarizes dataset_c/microscopic_weather_merged empirical metrics vs explicit SUMO physics params."""
    csv_path = ROOT_DIR / "data" / "processed" / "microscopic_weather_merged.csv"
    if not csv_path.is_file():
        csv_path = ROOT_DIR / "data" / "raw" / "dataset_c_weather_aligned.csv"
    df = pd.read_csv(csv_path)
    out: Dict[str, Any] = {"dataset_path": str(csv_path.relative_to(ROOT_DIR)), "conditions": {}}
    for cond in ("clear", "rain", "fog"):
        sub = df[df["weather"] == cond]
        prof = get_weather_profile(cond)
        out["conditions"][cond] = {
            "empirical_rows": int(len(sub)),
            "empirical_avg_speed_kmh": round(float(sub["avg_speed_kmh"].mean()), 3) if not sub.empty else None,
            "empirical_co2_gps": round(float(sub["co2_rate_gps"].mean()), 3) if not sub.empty else None,
            "sumo_physics_params": {
                "edge_max_speed_mps": round(13.89 * prof.speed_limit_factor, 3),
                "speed_limit_factor": prof.speed_limit_factor,
                "decel_factor": prof.decel_factor,
                "headway_factor": prof.headway_factor,
                "tau_car_sec": round(1.0 * prof.headway_factor, 3),
                "min_gap_car_m": round(2.5 * prof.headway_factor, 3),
                "sigma_imperfection": prof.sigma,
                "emission_factor": prof.emission_factor,
            },
        }
    return out


def run_phase6_episode(
    controller_mode: str,
    weather: str,
    demand_scale: float,
    emergency: bool,
    seed: int,
    episode_sec: float = 180.0,
    decision_sec: float = 3.0,
    ppo_ctrl: Optional[Phase5RLInferenceController] = None,
) -> Dict[str, Any]:
    """Executes one 180s simulation episode under fixed_time or integrated Phase 5 controller."""
    use_ev_priority = bool(emergency and controller_mode == "lstm_gnn_ppo")
    env = GymSUMOSignalEnv(
        episode_sec=episode_sec,
        decision_interval_sec=decision_sec,
        seed=seed,
        weather=weather,
        demand_scale=demand_scale,
        reward_weights=RewardWeights("balanced", w_ev=1.0 if use_ev_priority else 0.0),
        ablation_mode="lstm_gnn_ppo" if controller_mode == "lstm_gnn_ppo" else None,
        require_trained_encoders=(controller_mode == "lstm_gnn_ppo"),
    )

    obs, info = env.reset(seed=seed, options={"weather": weather, "demand_scale": demand_scale})
    done = False
    ev_dispatched = False
    ev_trace: List[Dict[str, Any]] = []
    speeds_kmh: List[float] = []
    step_idx = 0
    ev_dispatch_step = int(round(45.0 / decision_sec))  # Dispatch EV at t=45.0s

    try:
        while not done:
            frame = info["frame"]
            allow_sw = bool(info["allow_switch"])

            if frame["vehicles"]:
                speeds_kmh.append(float(np.mean([v["speed"] * 3.6 for v in frame["vehicles"]])))

            ev_act = frame.get("emergencyActive")
            if ev_act is not None and seed == 42 and controller_mode == "lstm_gnn_ppo":
                ev_trace.append(
                    {
                        "sim_time": float(frame["simTime"]),
                        "vehicle_id": ev_act["vehicleId"],
                        "status": ev_act["status"],
                        "distance_m": ev_act["distanceMeters"],
                        "eta_sec": ev_act["etaSec"],
                        "phase": frame["signal"]["phase"],
                        "ns_green": int(frame["signal"]["nsColor"] == "green"),
                    }
                )

            if emergency and not ev_dispatched and step_idx == ev_dispatch_step:
                env.ctrl.dispatch_emergency("N")
                ev_dispatched = True

            # Safe action selection (Fixed-Time vs Phase 5 LSTM+GNN+PPO + EV Priority Layer)
            if controller_mode == "fixed_time":
                act = 1 if (allow_sw and float(frame["signal"]["phaseTimer"]) >= 28.0) else 0
            else:
                if use_ev_priority and env.ctrl.emergency_svc.needs_preemption_switch(
                    frame["signal"]["phase"], allow_sw, True
                ):
                    act = 1
                elif use_ev_priority and env.ctrl.emergency_svc.should_hold_green_for_ev(
                    frame["signal"]["phase"], True
                ):
                    act = 0
                else:
                    assert ppo_ctrl is not None
                    act = ppo_ctrl.select_action(obs, allow_switch=allow_sw)

            obs, _, term, trunc, info = env.step(act)
            done = bool(term or trunc)
            step_idx += 1

        stats = info["episode_statistics"]
        final_frame = info["frame"]
        em = final_frame["emissions"]
        ev_tt = (
            float(env.ctrl.emergency_svc.completed_travel_times[0])
            if env.ctrl.emergency_svc.completed_travel_times
            else (0.0 if not emergency else round(episode_sec - 45.0, 2))
        )
        ev_wait = float(env.ctrl.emergency_wait_accum) if emergency else 0.0

        return {
            "seed": seed,
            "ev_travel_time_sec": round(ev_tt, 3) if emergency else 0.0,
            "ev_wait_time_sec": round(ev_wait, 3) if emergency else 0.0,
            "general_wait_time_sec": float(stats["avg_wait_sec"]),
            "avg_queue_veh": float(stats["avg_queue_veh"]),
            "avg_travel_time_sec": float(stats["avg_travel_time_sec"]),
            "avg_speed_kmh": round(float(np.mean(speeds_kmh)) if speeds_kmh else 0.0, 3),
            "throughput_veh": float(stats["throughput_veh"]),
            "co2_kg": float(em["cumulativeCo2Kg"]),
            "nox_g": float(em["cumulativeNoxG"]),
            "fuel_l": float(em["cumulativeFuelL"]),
            "executed_switches": float(stats["executed_switches"]),
            "blocked_early_switches": float(stats["blocked_early_switches"]),
            "ev_trace": ev_trace,
        }
    finally:
        env.close()


def _summarize_runs(runs: List[Dict[str, Any]]) -> Dict[str, Any]:
    metrics = (
        "ev_travel_time_sec",
        "ev_wait_time_sec",
        "general_wait_time_sec",
        "avg_queue_veh",
        "avg_travel_time_sec",
        "avg_speed_kmh",
        "throughput_veh",
        "co2_kg",
        "nox_g",
        "fuel_l",
        "executed_switches",
        "blocked_early_switches",
    )
    return {m: _agg([float(r[m]) for r in runs]) for m in metrics}


def _save_phase6_plots(demand_res: Dict[str, Any], matrix_res: Dict[str, Any]) -> None:
    scales = [0.5, 1.0, 1.5, 2.0]
    labels = [f"{s:.1f}x" for s in scales]
    x = np.arange(len(scales))
    w = 0.36

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13.5, 4.3))
    for ax, metric, title, ylabel in [
        (ax1, "general_wait_time_sec", "Wait Time vs Demand (Clear)", "General Wait (s)"),
        (ax2, "avg_queue_veh", "Queue Length vs Demand (Clear)", "Avg Queue (veh)"),
        (ax3, "nox_g", "NOx Emissions vs Demand (Clear)", "Cumulative NOx (g)"),
    ]:
        ft_vals = [demand_res[str(s)]["fixed_time"][metric]["mean"] for s in scales]
        rl_vals = [demand_res[str(s)]["lstm_gnn_ppo"][metric]["mean"] for s in scales]
        ax.bar(x - w / 2, ft_vals, width=w, label="Fixed-Time", color="#94a3b8")
        ax.bar(x + w / 2, rl_vals, width=w, label="LSTM+GNN+PPO", color="#2563eb")
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", alpha=0.25)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "phase6_demand_scaling.png", dpi=200)
    fig.savefig(PLOTS_DIR / "phase6_demand_scaling.svg")
    plt.close(fig)

    sc_keys = ["normal", "congested", "emergency", "rain", "fog", "combined_rain_ev", "combined_fog_ev"]
    sc_short = ["Normal", "Congested\n(2.0x)", "EV\n(Clear)", "Rain\n(1.0x)", "Fog\n(1.0x)", "Rain+\n1.5x+EV", "Fog+\n1.5x+EV"]
    x2 = np.arange(len(sc_keys))
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15.0, 4.6))
    for ax, metric, title, ylabel in [
        (ax1, "general_wait_time_sec", "General Wait across Scenarios", "Wait Time (s)"),
        (ax2, "co2_kg", "CO2 Emissions across Scenarios", "Cumulative CO2 (kg)"),
        (ax3, "ev_travel_time_sec", "Emergency Travel Time (EV Runs)", "EV Travel Time (s)"),
    ]:
        ft_vals = [matrix_res[k]["fixed_time"][metric]["mean"] for k in sc_keys]
        rl_vals = [matrix_res[k]["lstm_gnn_ppo"][metric]["mean"] for k in sc_keys]
        ax.bar(x2 - w / 2, ft_vals, width=w, label="Fixed-Time", color="#94a3b8")
        ax.bar(x2 + w / 2, rl_vals, width=w, label="LSTM+GNN+PPO+EV", color="#2563eb")
        ax.set_xticks(x2)
        ax.set_xticklabels(sc_short, fontsize=8)
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", alpha=0.25)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "phase6_scenario_matrix.png", dpi=200)
    fig.savefig(PLOTS_DIR / "phase6_scenario_matrix.svg")
    plt.close(fig)


def run_phase6_pipeline(seeds: Optional[List[int]] = None, episode_sec: float = 180.0) -> Dict[str, Any]:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    eval_seeds = seeds or [42, 108, 256]

    ppo_ctrl = Phase5RLInferenceController(str(ROOT_DIR / "models" / "checkpoints" / "phase5_lstm_gnn_ppo.pt"))
    weather_cal = inspect_weather_dataset_alignment()

    # Scenario definitions covering Task 3 (0.5x, 1.0x, 1.5x, 2.0x) and Task 4
    scenarios_spec = {
        "demand_0.5x": {"weather": "clear", "demand_scale": 0.5, "emergency": False},
        "normal": {"weather": "clear", "demand_scale": 1.0, "emergency": False},
        "demand_1.5x": {"weather": "clear", "demand_scale": 1.5, "emergency": False},
        "congested": {"weather": "clear", "demand_scale": 2.0, "emergency": False},
        "emergency": {"weather": "clear", "demand_scale": 1.0, "emergency": True},
        "rain": {"weather": "rain", "demand_scale": 1.0, "emergency": False},
        "fog": {"weather": "fog", "demand_scale": 1.0, "emergency": False},
        "combined_rain_ev": {"weather": "rain", "demand_scale": 1.5, "emergency": True},
        "combined_fog_ev": {"weather": "fog", "demand_scale": 1.5, "emergency": True},
    }

    raw_results: Dict[str, Dict[str, Any]] = {}
    ev_lifecycle_trace: List[Dict[str, Any]] = []
    for s_key, cfg in scenarios_spec.items():
        raw_results[s_key] = {"config": cfg, "experiment_source": "SUMO_TraCI_simulation_generated"}
        for ctrl_name in ("fixed_time", "lstm_gnn_ppo"):
            runs = [
                run_phase6_episode(
                    controller_mode=ctrl_name,
                    weather=cfg["weather"],
                    demand_scale=cfg["demand_scale"],
                    emergency=cfg["emergency"],
                    seed=sd,
                    episode_sec=episode_sec,
                    ppo_ctrl=ppo_ctrl if ctrl_name == "lstm_gnn_ppo" else None,
                )
                for sd in eval_seeds
            ]
            if s_key == "emergency" and ctrl_name == "lstm_gnn_ppo" and runs[0]["ev_trace"]:
                ev_lifecycle_trace = runs[0]["ev_trace"]
            raw_results[s_key][ctrl_name] = _summarize_runs(runs)
            a = raw_results[s_key][ctrl_name]
            print(
                f"[Phase6 | {s_key:16s} | {ctrl_name:12s}] Wait={a['general_wait_time_sec']['mean']:5.2f}s | "
                f"Q={a['avg_queue_veh']['mean']:4.2f} | TP={a['throughput_veh']['mean']:5.1f} | "
                f"CO2={a['co2_kg']['mean']:5.2f}kg | NOx={a['nox_g']['mean']:5.2f}g | Fuel={a['fuel_l']['mean']:4.2f}L | "
                f"EV_TT={a['ev_travel_time_sec']['mean']:5.2f}s",
                flush=True,
            )

    demand_sweep = {
        "0.5": raw_results["demand_0.5x"],
        "1.0": raw_results["normal"],
        "1.5": raw_results["demand_1.5x"],
        "2.0": raw_results["congested"],
    }
    scenario_matrix = {
        k: raw_results[k]
        for k in ("normal", "congested", "emergency", "rain", "fog", "combined_rain_ev", "combined_fog_ev")
    }

    summary = {
        "data_origin": "simulation_generated_sumo_traci",
        "disclaimer": SIMULATION_DISCLAIMER,
        "eval_seeds": eval_seeds,
        "episode_sec": episode_sec,
        "weather_dataset_alignment": weather_cal,
        "ev_lifecycle_sample_trace": ev_lifecycle_trace,
        "demand_variation_0.5_to_2.0": demand_sweep,
        "scenario_matrix": scenario_matrix,
    }
    (RESULTS_DIR / "phase6_scenario_results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    _save_phase6_plots(demand_sweep, scenario_matrix)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--episode-sec", type=float, default=180.0)
    args = parser.parse_args()
    run_phase6_pipeline(episode_sec=args.episode_sec)
