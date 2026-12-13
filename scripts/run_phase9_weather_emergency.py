"""Phase 9 Orchestrator — Weather Physics, Emergency Corridor Priority & 4-Mode Comparison.

Evaluates genuine Eclipse SUMO + TraCI across:
  1. Weather empirical telemetry calibration vs live SUMO driver physics (clear, rain, fog)
  2. Emergency ambulance lifecycle trace (approaching -> preempting -> hold -> clearing -> cleared)
  3. 4-Mode multi-scenario, multi-seed (5 seeds) controlled comparison:
       - normal_control      (Adaptive LSTM+GNN+PPO; no weather state/ext, no EV priority)
       - weather_aware       (Weather-aware PPO; W(t) + max_green ext, no EV priority)
       - emergency_aware     (Emergency-aware PPO; E(t) + safe preemption/hold, W(t)=0)
       - combined_weather_ev (Full Proposed Weather+Emergency PPO)
"""

from __future__ import annotations

import json
import math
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
import pandas as pd
import torch
from scipy import stats

from backend.emission_calculator import WEATHER_PROFILES, get_weather_profile
from backend.rl_environment import IntegratedLSTMGNNPPOController
from backend.sumo_controller import SUMOTraCIController

SEEDS = [42, 108, 256, 512, 1024]


def _agg(vals: List[float]) -> Dict[str, float]:
    n = len(vals)
    mean_v = float(np.mean(vals)) if vals else 0.0
    std_v = float(np.std(vals, ddof=1)) if n > 1 else 0.0
    ci95 = float(stats.t.ppf(0.975, df=n - 1) * (std_v / math.sqrt(n))) if n > 1 else 0.0
    return {"mean": round(mean_v, 4), "std": round(std_v, 4), "ci95": round(ci95, 4)}


def analyze_weather_dataset_and_sumo_physics() -> Dict[str, Any]:
    df = pd.read_csv(ROOT_DIR / "data" / "processed" / "microscopic_weather_merged.csv")
    emp_stats: Dict[str, Any] = {}
    for cond in ("clear", "rain", "fog"):
        sub = df[df["weather"] == cond]
        prof = get_weather_profile(cond)
        emp_stats[cond] = {
            "empirical_samples": int(len(sub)),
            "empirical_avg_speed_kmh": round(float(sub["avg_speed_kmh"].mean()), 3),
            "empirical_total_queue": round(float(sub["total_queue"].mean()), 3),
            "empirical_avg_wait_s": round(float(sub["avg_wait_s"].mean()), 3),
            "empirical_co2_gps": round(float(sub["co2_rate_gps"].mean()), 3),
            "configured_sumo_params": {
                "precipitation_mm_h": prof.precipitation_mm_h,
                "visibility_m": prof.visibility_m,
                "speed_limit_factor": prof.speed_limit_factor,
                "decel_factor": prof.decel_factor,
                "headway_factor": prof.headway_factor,
                "sigma_imperfection": prof.sigma,
                "emission_factor": prof.emission_factor,
                "effective_min_gap_car_m": round(2.5 * prof.headway_factor, 3),
            },
        }

    # Live SUMO verification (same seed=42, 1.20x demand, actuated control, 120s per weather)
    live_sumo_weather: Dict[str, Any] = {}
    for cond in ("clear", "rain", "fog"):
        ctrl = SUMOTraCIController(seed=42, demand_scale=1.20, require_trained_gnn=False)
        ctrl.weather = cond
        ctrl.start(demand_scale=1.20)
        speeds, queues, waits, max_spds = [], [], [], []
        try:
            for step_i in range(1200):
                frame = ctrl.step()
                vehs = frame["vehicles"]
                if vehs:
                    speeds.append(float(np.mean([v["speed"] * 3.6 for v in vehs])))
                    waits.append(float(np.mean([v["waitingTime"] for v in vehs])))
                    max_spds.append(float(np.mean([v["maxSpeed"] * 3.6 for v in vehs])))
                queues.append(float(frame["summary"]["totalQueue"]))
                if step_i > 0 and step_i % 50 == 0 and ctrl.can_switch_phase():
                    app = frame["approaches"]
                    ns_q = app["N"]["queue"] + app["S"]["queue"]
                    ew_q = app["E"]["queue"] + app["W"]["queue"]
                    cur_q = ns_q if frame["signal"]["nsColor"] == "green" else ew_q
                    opp_q = ew_q if frame["signal"]["nsColor"] == "green" else ns_q
                    if opp_q > cur_q + 2 or (cur_q == 0 and opp_q > 0):
                        ctrl.request_phase_switch()

            live_sumo_weather[cond] = {
                "max_green_sec": ctrl.max_green_sec,
                "mean_allowed_speed_kmh": round(float(np.mean(max_spds)), 2),
                "actual_avg_speed_kmh": round(float(np.mean(speeds)), 2),
                "actual_avg_queue": round(float(np.mean(queues)), 2),
                "actual_avg_wait_s": round(float(np.mean(waits)), 2),
                "throughput_total": ctrl.throughput_total,
                "co2_kg": round(ctrl.cumulative_co2_kg, 4),
                "fuel_l": round(ctrl.cumulative_fuel_l, 4),
            }
        finally:
            ctrl.close()

    return {"empirical_and_params": emp_stats, "live_sumo_verification": live_sumo_weather}


def trace_emergency_corridor_lifecycle() -> Dict[str, Any]:
    """Traces full EV lifecycle: spawn -> detect -> safe switch -> hold green -> clear -> normal resume."""
    ic = IntegratedLSTMGNNPPOController(True, True, True, True, require_trained_encoders=True)
    ctrl = SUMOTraCIController(seed=42, demand_scale=1.25, require_trained_gnn=True, emergency_priority_enabled=True)
    ctrl.weather = "rain"
    ctrl.start(demand_scale=1.25)
    ic.reset()

    ev_trace: List[Dict[str, Any]] = []
    ev_id = None
    statuses_seen: List[str] = []
    resumed_normal_after_clear = False
    ev_travel_time = 0.0

    try:
        frame = ctrl.step()
        for step_i in range(1, 1501):  # 150s
            if step_i == 450:
                ev_id = ctrl.dispatch_emergency("E")

            frame = ctrl.step()
            ev_act = frame.get("emergencyActive")
            if ev_act is not None:
                st = str(ev_act["status"])
                if not statuses_seen or statuses_seen[-1] != st:
                    statuses_seen.append(st)
                if step_i % 5 == 0:
                    ev_veh = next((v for v in frame["vehicles"] if v["id"] == ev_act["vehicleId"]), None)
                    ev_trace.append(
                        {
                            "sim_time": round(frame["simTime"], 1),
                            "status": st,
                            "distance_m": ev_act["distanceMeters"],
                            "speed_kmh": round(ev_veh["speed"] * 3.6, 1) if ev_veh else 0.0,
                            "phase": frame["signal"]["phase"],
                            "ew_green": 1 if frame["signal"]["ewColor"] == "green" else 0,
                        }
                    )

            allow_sw = bool(frame["signal"]["canSwitch"])
            if ctrl.emergency_svc.needs_preemption_switch(frame["signal"]["phase"], allow_sw, True):
                ctrl.request_phase_switch()
            elif step_i % 50 == 0:
                obs = ic.observe(frame, push_lstm=True)
                act, ev_ov = ic.select_action(obs, frame, deterministic=True)
                if act == 1 and allow_sw:
                    ctrl.request_phase_switch()
                if ev_id is not None and ev_act is None and not ev_ov:
                    resumed_normal_after_clear = True

        if ctrl.emergency_svc.completed_travel_times:
            ev_travel_time = ctrl.emergency_svc.completed_travel_times[0]
        ev_wait = round(ctrl.emergency_wait_accum, 2)
        y_cnt = ctrl.yellow_transitions
        ar_cnt = ctrl.all_red_transitions
        blocked = ctrl.blocked_early_switches
    finally:
        ctrl.close()

    return {
        "ev_vehicle_id": ev_id,
        "approach": "E",
        "statuses_observed": statuses_seen,
        "ev_travel_time_sec": ev_travel_time,
        "ev_wait_time_sec": ev_wait,
        "yellow_transitions": y_cnt,
        "all_red_transitions": ar_cnt,
        "blocked_unsafe_switches": blocked,
        "resumed_normal_adaptive_after_clear": resumed_normal_after_clear,
        "trajectory_points": ev_trace,
    }


def run_mode_episode(
    mode: str,
    seed: int,
    weather: str,
    demand_scale: float,
    ev_approach: str,
    ic_full: IntegratedLSTMGNNPPOController,
    ic_base: IntegratedLSTMGNNPPOController,
    duration_sec: int = 180,
) -> Dict[str, float]:
    use_weather = mode in ("weather_aware", "combined_weather_ev")
    use_ev = mode in ("emergency_aware", "combined_weather_ev")
    ic = ic_base if mode == "normal_control" else ic_full

    ctrl = SUMOTraCIController(
        seed=seed,
        demand_scale=demand_scale,
        require_trained_gnn=True,
        emergency_priority_enabled=use_ev,
    )
    ctrl.weather = weather
    ctrl.start(demand_scale=demand_scale)
    # Normal and emergency_aware keep physical weather on SUMO vehicles, but controller
    # receives W(t)=0 and uses base max_green=45.0s without weather-aware extension.
    if not use_weather:
        weather_ext = 6.0 if weather == "fog" else 4.0 if weather == "rain" else 0.0
        ctrl.base_max_green_sec = 45.0 - weather_ext
    ic.reset()

    steps = duration_sec * 10
    waits, queues, speeds = [], [], []
    ev_dispatched = False
    ev_spawn_t = None

    try:
        for step_i in range(steps):
            if step_i == int(steps * 0.30) and not ev_dispatched:
                ctrl.dispatch_emergency(ev_approach)
                ev_dispatched = True
                ev_spawn_t = step_i * 0.1

            frame = ctrl.step()
            vehs = frame["vehicles"]
            if vehs:
                waits.append(float(np.mean([v["waitingTime"] for v in vehs])))
                speeds.append(float(np.mean([v["speed"] * 3.6 for v in vehs])))
            queues.append(float(frame["summary"]["totalQueue"]))

            allow_sw = bool(frame["signal"]["canSwitch"])
            if use_ev and ctrl.emergency_svc.needs_preemption_switch(frame["signal"]["phase"], allow_sw, True):
                ctrl.request_phase_switch()
            elif step_i > 0 and step_i % 50 == 0:
                if mode == "normal_control":
                    obs = ic.observe(frame, push_lstm=True)
                    act, _ = ic.select_action(obs, frame, deterministic=True)
                else:
                    # Mask Weather and/or Emergency dimensions cleanly inside S(t) matching mode
                    obs = ic.observe(frame, push_lstm=True)
                    state_np = obs["state_np"].copy()
                    if not use_weather:
                        state_np[15] = 0.0
                    if not use_ev:
                        state_np[16] = 0.0
                        state_np[17] = 0.0
                    if use_ev and ctrl.emergency_svc.should_hold_green_for_ev(frame["signal"]["phase"], True):
                        act = 0
                    else:
                        with torch.no_grad():
                            act, _, _ = ic.policy.select_action(
                                torch.tensor(state_np, dtype=torch.float32),
                                deterministic=True,
                                allow_switch=allow_sw,
                            )
                if act == 1 and allow_sw:
                    ctrl.request_phase_switch()

        if ctrl.emergency_svc.completed_travel_times:
            ev_tt = float(ctrl.emergency_svc.completed_travel_times[0])
        elif ev_spawn_t is not None:
            ev_tt = round(duration_sec - ev_spawn_t, 2)
        else:
            ev_tt = 0.0

        sim_min = duration_sec / 60.0
        return {
            "seed": float(seed),
            "avg_wait_sec": round(float(np.mean(waits)) if waits else 0.0, 4),
            "avg_queue": round(float(np.mean(queues)) if queues else 0.0, 4),
            "ev_travel_time_sec": round(ev_tt, 3),
            "ev_wait_time_sec": round(float(ctrl.emergency_wait_accum), 3),
            "throughput": float(ctrl.throughput_total),
            "co2_kg": round(ctrl.cumulative_co2_kg, 4),
            "fuel_l": round(ctrl.cumulative_fuel_l, 4),
            "switch_freq_per_min": round(ctrl.executed_switches / sim_min, 3),
            "avg_speed_kmh": round(float(np.mean(speeds)) if speeds else 0.0, 4),
            "blocked_early_switches": float(ctrl.blocked_early_switches),
        }
    finally:
        ctrl.close()


def run_4mode_comparison() -> Dict[str, Any]:
    ic_full = IntegratedLSTMGNNPPOController(True, True, True, True, require_trained_encoders=True)
    ic_base = IntegratedLSTMGNNPPOController(True, True, False, False, require_trained_encoders=True)

    modes = ["normal_control", "weather_aware", "emergency_aware", "combined_weather_ev"]
    scenarios = {
        "clear_ev_E": {"weather": "clear", "demand_scale": 1.35, "ev_approach": "E"},
        "rain_ev_N": {"weather": "rain", "demand_scale": 1.25, "ev_approach": "N"},
        "fog_ev_E": {"weather": "fog", "demand_scale": 1.15, "ev_approach": "E"},
    }
    metrics = [
        "avg_wait_sec",
        "avg_queue",
        "ev_travel_time_sec",
        "ev_wait_time_sec",
        "throughput",
        "co2_kg",
        "fuel_l",
        "switch_freq_per_min",
        "avg_speed_kmh",
    ]

    comparison: Dict[str, Any] = {}
    for sc_id, sc in scenarios.items():
        sc_out: Dict[str, Any] = {}
        for mode in modes:
            runs = [
                run_mode_episode(
                    mode=mode,
                    seed=sd,
                    weather=sc["weather"],
                    demand_scale=sc["demand_scale"],
                    ev_approach=sc["ev_approach"],
                    ic_full=ic_full,
                    ic_base=ic_base,
                    duration_sec=180,
                )
                for sd in SEEDS
            ]
            agg = {m: _agg([r[m] for r in runs]) for m in metrics}
            agg["blocked_early_switches_total"] = int(sum(r["blocked_early_switches"] for r in runs))
            agg["per_seed"] = runs
            sc_out[mode] = agg
            print(
                f"  [{sc_id:10s} | {mode:19s}] Wait={agg['avg_wait_sec']['mean']:.3f}s | "
                f"Q={agg['avg_queue']['mean']:.2f} | EV_TT={agg['ev_travel_time_sec']['mean']:.2f}s | "
                f"EV_Wait={agg['ev_wait_time_sec']['mean']:.2f}s | TP={agg['throughput']['mean']:.1f} | "
                f"CO2={agg['co2_kg']['mean']:.3f}kg | Sw={agg['switch_freq_per_min']['mean']:.2f}/m",
                flush=True,
            )
        comparison[sc_id] = {"scenario": sc, "seeds": SEEDS, "modes": sc_out}
    return comparison


def generate_phase9_plots(
    weather_info: Dict[str, Any],
    ev_lifecycle: Dict[str, Any],
    comp: Dict[str, Any],
) -> Dict[str, Dict[str, str]]:
    plots_dir = ROOT_DIR / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    saved: Dict[str, Dict[str, str]] = {}

    def _save(fig: plt.Figure, stem: str) -> Dict[str, str]:
        p_png = plots_dir / f"{stem}.png"
        p_svg = plots_dir / f"{stem}.svg"
        fig.savefig(p_png, dpi=180, bbox_inches="tight")
        fig.savefig(p_svg, bbox_inches="tight")
        plt.close(fig)
        return {"png": str(p_png.relative_to(ROOT_DIR)), "svg": str(p_svg.relative_to(ROOT_DIR))}

    # Figure 1: Weather Impact + EV Corridor Lifecycle
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    conds = ["clear", "rain", "fog"]
    lbls = ["Clear", "Rain", "Fog"]
    emp_spd = [weather_info["empirical_and_params"][c]["empirical_avg_speed_kmh"] for c in conds]
    sumo_spd = [weather_info["live_sumo_verification"][c]["actual_avg_speed_kmh"] for c in conds]
    x = np.arange(3)
    w = 0.34
    axes[0].bar(x - w / 2, emp_spd, width=w, color="#64748b", label="Dataset C+B Empirical")
    axes[0].bar(x + w / 2, sumo_spd, width=w, color="#2563eb", label="SUMO TraCI Live Physics")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(lbls)
    axes[0].set_ylabel("Mean Speed (km/h)")
    axes[0].set_title("Weather Effect on Speed (Empirical vs Live SUMO)")
    axes[0].legend(fontsize=8)
    axes[0].grid(True, axis="y", alpha=0.25)

    co2_vals = [weather_info["live_sumo_verification"][c]["co2_kg"] for c in conds]
    fuel_vals = [weather_info["live_sumo_verification"][c]["fuel_l"] for c in conds]
    axes[1].bar(x - w / 2, co2_vals, width=w, color="#dc2626", label="CO2 (kg)")
    axes[1].bar(x + w / 2, fuel_vals, width=w, color="#f59e0b", label="Fuel (L)")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(lbls)
    axes[1].set_ylabel("Cumulative Emissions / Fuel")
    axes[1].set_title("Weather Effect on SUMO CO2 & Fuel (120s)")
    axes[1].legend(fontsize=8)
    axes[1].grid(True, axis="y", alpha=0.25)

    pts = ev_lifecycle["trajectory_points"]
    t_ev = [p["sim_time"] for p in pts]
    d_ev = [p["distance_m"] for p in pts]
    s_ev = [p["speed_kmh"] for p in pts]
    axes[2].plot(t_ev, d_ev, color="#dc2626", lw=2.0, label="Dist to J0 Stop Line (m)")
    axes[2].plot(t_ev, s_ev, color="#2563eb", lw=1.8, ls="--", label="Ambulance Speed (km/h)")
    axes[2].set_title(f"Ambulance EV Corridor (TT={ev_lifecycle['ev_travel_time_sec']}s, Wait={ev_lifecycle['ev_wait_time_sec']}s)")
    axes[2].set_xlabel("Simulation Time (s)")
    axes[2].set_ylabel("Meters / km/h")
    axes[2].legend(fontsize=7.5)
    axes[2].grid(True, alpha=0.25)

    fig.tight_layout()
    saved["weather_and_ev"] = _save(fig, "phase9_weather_physics_and_ev_corridor")

    # Figure 2: 4-Mode Scenario Comparison
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8))
    scs = ["clear_ev_E", "rain_ev_N", "fog_ev_E"]
    sc_lbls = ["Clear + EV(E)", "Rain + EV(N)", "Fog + EV(E)"]
    modes = ["normal_control", "weather_aware", "emergency_aware", "combined_weather_ev"]
    m_lbls = ["Normal Control", "Weather-Aware", "Emergency-Aware", "Combined (W+EV)"]
    m_cols = ["#94a3b8", "#f59e0b", "#10b981", "#2563eb"]
    x = np.arange(len(scs))
    wm = 0.19

    for ax, metric, title, ylabel in [
        (axes[0], "ev_wait_time_sec", "Emergency Waiting Time (5-Seed Mean)", "EV Wait (s)"),
        (axes[1], "ev_travel_time_sec", "Emergency Travel Time (5-Seed Mean)", "EV Travel Time (s)"),
        (axes[2], "avg_wait_sec", "All-Traffic Waiting Time (5-Seed Mean)", "Avg Wait (s)"),
    ]:
        for idx_m, (m, ml, col) in enumerate(zip(modes, m_lbls, m_cols)):
            vals = [comp[sc]["modes"][m][metric]["mean"] for sc in scs]
            ax.bar(x + (idx_m - 1.5) * wm, vals, width=wm, color=col, label=ml)
        ax.set_xticks(x)
        ax.set_xticklabels(sc_lbls, fontsize=8.5)
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.legend(fontsize=7.5)
        ax.grid(True, axis="y", alpha=0.25)

    fig.tight_layout()
    saved["scenario_comparison"] = _save(fig, "phase9_scenario_comparison")
    return saved


def main() -> None:
    print("[1/4] Analyzing empirical weather dataset & live SUMO physics...", flush=True)
    weather_info = analyze_weather_dataset_and_sumo_physics()

    print("[2/4] Tracing ambulance emergency corridor lifecycle & safe green hold...", flush=True)
    ev_lifecycle = trace_emergency_corridor_lifecycle()

    print("[3/4] Running 4-mode multi-scenario 5-seed controlled comparisons...", flush=True)
    comp = run_4mode_comparison()

    print("[4/4] Generating Phase 9 plots & saving results JSON...", flush=True)
    plots = generate_phase9_plots(weather_info, ev_lifecycle, comp)

    out = {
        "seeds": SEEDS,
        "weather_analysis": weather_info,
        "emergency_lifecycle": ev_lifecycle,
        "mode_comparison": comp,
        "plot_files": plots,
    }
    out_path = ROOT_DIR / "results" / "phase9_weather_emergency_results.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved Phase 9 results -> {out_path.relative_to(ROOT_DIR)}", flush=True)


if __name__ == "__main__":
    main()
