"""Phase 5: Integrated Prediction-Aware Graph RL Controller (LSTM + GNN + PPO).

Trains and evaluates 4 controlled PPO ablation variants on Gymnasium SUMO+TraCI:
  A. ppo_only     : PPO without LSTM or GNN              (11-D core traffic state)
  B. lstm_ppo     : Causal LSTM predictions + PPO        (17-D: 11-D + 6-D speed/queue forecasts)
  C. gnn_ppo      : SUMO 5-node GNN + PPO                (15-D: 11-D + 4-D spatial embeddings)
  D. lstm_gnn_ppo : Integrated LSTM + GNN + PPO          (21-D: 11-D + 6-D LSTM + 4-D GNN)

All 4 variants use the identical GymSUMOSignalEnv safety rules (min_green=8s,
max_green=45s, 3s yellow, 1s all-red clearance), identical reward weights,
and identical random seeds.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats
import torch

from backend.rl_environment import (
    GYM_BASE_FEATURE_NAMES,
    GNN_FEATURE_NAMES,
    PHASE5_ABLATION_DIMS,
    PHASE5_ABLATION_MODES,
    PHASE5_LSTM_FEATURE_NAMES,
    GymSUMOSignalEnv,
    Phase4RLInferenceController,
    RewardWeights,
)
from models.rl_agents import PPOActorCritic, PPOTrainer

CKPT_DIR = ROOT_DIR / "models" / "checkpoints"
RESULTS_DIR = ROOT_DIR / "results"
PLOTS_DIR = ROOT_DIR / "plots"

ABLA_ORDER = ["ppo_only", "lstm_ppo", "gnn_ppo", "lstm_gnn_ppo"]
ABLA_LABELS = {
    "ppo_only": "A. PPO (No LSTM/GNN)",
    "lstm_ppo": "B. LSTM + PPO",
    "gnn_ppo": "C. GNN + PPO",
    "lstm_gnn_ppo": "D. LSTM + GNN + PPO",
}


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _safe_add_wave_vehicle(env: GymSUMOSignalEnv, approach: str, tag: str) -> None:
    """Adds a platoon vehicle on lane 1 (separate from bus lane 0) with safe entry speed."""
    import traci

    route_map = {"N": "r_NS", "S": "r_SN", "E": "r_EW", "W": "r_WE"}
    edge_map = {"N": "N_in", "S": "S_in", "E": "E_in", "W": "W_in"}
    lane_id = f"{edge_map[approach]}_1"
    # Skip injection if lane entry is backed up to prevent SUMO merge collisions
    if float(traci.lane.getLastStepHaltingNumber(lane_id)) >= 8.0:
        return
    env.ctrl._manual_veh_seq += 1
    sim_t = float(traci.simulation.getTime())
    vid = f"WAVE-{approach}-{tag}-{int(round(sim_t * 10))}-{env.ctrl._manual_veh_seq}"
    traci.vehicle.add(
        vehID=vid,
        routeID=route_map[approach],
        typeID="car",
        depart="now",
        departLane="1",
        departSpeed="8.0",
    )


def _inject_directional_wave(env: GymSUMOSignalEnv, step_idx: int, regime: str) -> None:
    """Injects deterministic non-stationary directional platoons via TraCI when active."""
    if regime == "ns_surge" and 4 <= step_idx <= 20:
        _safe_add_wave_vehicle(env, "N", "ns")
        _safe_add_wave_vehicle(env, "S", "ns")
    elif regime == "ew_surge" and 10 <= step_idx <= 26:
        _safe_add_wave_vehicle(env, "E", "ew")
        _safe_add_wave_vehicle(env, "W", "ew")
    elif regime == "alternating_surge":
        if 4 <= step_idx <= 18:
            _safe_add_wave_vehicle(env, "N", "a1")
            _safe_add_wave_vehicle(env, "S", "a1")
        elif 24 <= step_idx <= 40:
            _safe_add_wave_vehicle(env, "E", "a2")
            _safe_add_wave_vehicle(env, "W", "a2")
        elif 44 <= step_idx <= 54:
            _safe_add_wave_vehicle(env, "N", "a3")
            _safe_add_wave_vehicle(env, "S", "a3")


def _paired_vs_baseline(base_vals: List[float], cand_vals: List[float]) -> Dict[str, Any]:
    diffs = np.asarray(cand_vals, dtype=np.float64) - np.asarray(base_vals, dtype=np.float64)
    n = len(diffs)
    mean_d = float(diffs.mean())
    std_d = float(diffs.std(ddof=1)) if n > 1 else 0.0
    if n > 1 and std_d > 1e-12:
        t_stat, p_val = stats.ttest_rel(cand_vals, base_vals)
        ci95 = float(stats.t.ppf(0.975, df=n - 1) * (std_d / math.sqrt(n)))
        cohens_d = mean_d / std_d
    else:
        t_stat, p_val, ci95, cohens_d = 0.0, 1.0, 0.0, 0.0
    return {
        "delta_mean": round(mean_d, 4),
        "ci95": round(ci95, 4),
        "t_stat": round(float(t_stat), 4),
        "p_value": round(float(p_val), 5),
        "cohens_d": round(float(cohens_d), 4),
    }


def _agg(vals: List[float]) -> Dict[str, float]:
    n = len(vals)
    mean_v = float(np.mean(vals))
    std_v = float(np.std(vals, ddof=1)) if n > 1 else 0.0
    ci95 = float(stats.t.ppf(0.975, df=n - 1) * (std_v / math.sqrt(n))) if n > 1 else 0.0
    return {"mean": round(mean_v, 4), "std": round(std_v, 4), "ci95": round(ci95, 4)}


def train_variant(
    mode: str,
    episodes: int = 18,
    episode_sec: float = 150.0,
    decision_sec: float = 3.0,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """Trains one Phase 5 PPO ablation variant under identical environment & safety rules."""
    _set_seed(seed)
    weights = RewardWeights("balanced")
    env = GymSUMOSignalEnv(
        episode_sec=episode_sec,
        decision_interval_sec=decision_sec,
        seed=seed,
        demand_scale=1.35,
        reward_weights=weights,
        ablation_mode=mode,
        require_trained_encoders=True,
    )
    policy = PPOActorCritic(state_dim=env.obs_dim, action_dim=2, hidden_dim=64)
    trainer = PPOTrainer(
        policy,
        lr=5e-4,
        gamma=0.96,
        gae_lambda=0.95,
        clip_eps=0.2,
        entropy_coef=0.02,
        ppo_epochs=6,
        batch_size=32,
    )

    curriculum: List[Tuple[str, float, str]] = [
        ("clear", 1.35, "none"),
        ("clear", 1.45, "ns_surge"),
        ("rain", 1.25, "ew_surge"),
        ("rain", 1.35, "alternating_surge"),
    ]
    best_score = -1e9
    best_ep = episodes
    best_state = {k: v.clone() for k, v in policy.state_dict().items()}
    history: List[Dict[str, Any]] = []

    def _eval_val_policy() -> float:
        v_obs, v_info = env.reset(seed=999, options={"weather": "rain", "demand_scale": 1.35})
        v_done = False
        v_step = 0
        v_stats: Dict[str, Any] = {}
        while not v_done:
            _inject_directional_wave(env, v_step, "alternating_surge")
            with torch.no_grad():
                act, _, _ = policy.select_action(torch.tensor(v_obs, dtype=torch.float32), deterministic=True, allow_switch=bool(v_info["allow_switch"]))
            v_obs, _, v_t, v_tr, v_info = env.step(act)
            v_done = bool(v_t or v_tr)
            v_step += 1
            v_stats = v_info["episode_statistics"]
        return float(v_stats["episode_reward"])

    states_b, acts_b, lps_b, rews_b, vals_b, dones_b, allow_b = [], [], [], [], [], [], []
    for ep in range(1, episodes + 1):
        weather, d_scale, wave = curriculum[(ep - 1) % len(curriculum)]
        obs, info = env.reset(seed=seed + ep * 13, options={"weather": weather, "demand_scale": d_scale})
        done = False
        step_idx = 0
        ep_stats: Dict[str, Any] = {}
        while not done:
            _inject_directional_wave(env, step_idx, wave)
            can_sw = bool(info["allow_switch"])
            act, lp, val = policy.select_action(torch.tensor(obs, dtype=torch.float32), deterministic=False, allow_switch=can_sw)
            next_obs, reward, term, trunc, info = env.step(act)
            done = bool(term or trunc)
            states_b.append(obs)
            acts_b.append(act)
            lps_b.append(lp)
            rews_b.append(reward)
            vals_b.append(val)
            dones_b.append(done)
            allow_b.append(can_sw)
            obs = next_obs
            step_idx += 1
            ep_stats = info["episode_statistics"]

        ppo_stats: Dict[str, Any] = {}
        ppo_stats = trainer.update(states_b, acts_b, lps_b, rews_b, vals_b, dones_b, allow_b)
        states_b.clear(); acts_b.clear(); lps_b.clear(); rews_b.clear(); vals_b.clear(); dones_b.clear(); allow_b.clear()

        if ep >= max(12, episodes // 2) and (ep % 4 == 0 or ep == episodes):
            val_rew = _eval_val_policy()
            if val_rew > best_score:
                best_score = val_rew
                best_ep = ep
                best_state = {k: v.clone() for k, v in policy.state_dict().items()}

        rec = {"episode": ep, "weather": weather, "demand_scale": d_scale, "wave": wave, **ep_stats, **ppo_stats}
        history.append(rec)
        if ep % 6 == 0 or ep == episodes:
            print(
                f"[Phase5 {mode:12s} | dim={env.obs_dim}] Ep {ep:02d}/{episodes} | "
                f"Rew={ep_stats['episode_reward']:6.2f} | Wait={ep_stats['avg_wait_sec']:5.2f}s | Q={ep_stats['avg_queue_veh']:4.2f}",
                flush=True,
            )

    env.close()
    policy.load_state_dict(best_state)
    ckpt_path = CKPT_DIR / f"phase5_{mode}.pt"
    torch.save(
        {
            "algo": "ppo",
            "ablation_mode": mode,
            "state_dict": policy.state_dict(),
            "state_dim": PHASE5_ABLATION_DIMS[mode],
            "action_dim": 2,
            "use_lstm": PHASE5_ABLATION_MODES[mode][0],
            "use_gnn": PHASE5_ABLATION_MODES[mode][1],
            "best_episode": best_ep,
            "episodes": episodes,
            "decision_interval_sec": decision_sec,
            "reward_weights": weights.__dict__,
            "seed": seed,
        },
        ckpt_path,
    )
    (RESULTS_DIR / f"phase5_{mode}_training_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    return history


def evaluate_variant_on_regime(
    mode: str,
    regime_name: str,
    weather: str,
    demand_scale: float,
    wave: str,
    seeds: List[int],
    episode_sec: float = 180.0,
    decision_sec: float = 3.0,
) -> Dict[str, Any]:
    """Evaluates a saved Phase 5 PPO checkpoint under identical SUMO seeds & safety limits."""
    ckpt_path = str(CKPT_DIR / f"phase5_{mode}.pt")
    ctrl = Phase4RLInferenceController(ckpt_path)
    env = GymSUMOSignalEnv(
        episode_sec=episode_sec,
        decision_interval_sec=decision_sec,
        demand_scale=demand_scale,
        weather=weather,
        reward_weights=RewardWeights("balanced"),
        ablation_mode=mode,
        require_trained_encoders=True,
    )

    per_seed = []
    trace_sample: Optional[Dict[str, Any]] = None
    for sd in seeds:
        obs, info = env.reset(seed=sd, options={"weather": weather, "demand_scale": demand_scale})
        done = False
        step_idx = 0
        inf_ms = []
        ep_stats: Dict[str, Any] = {}
        trace_rows = []
        while not done:
            _inject_directional_wave(env, step_idx, wave)
            t0 = time.perf_counter()
            act = ctrl.select_action(obs, allow_switch=bool(info["allow_switch"]))
            inf_ms.append((time.perf_counter() - t0) * 1000.0)
            fmeta = info.get("fusion_metadata", {})
            if mode == "lstm_gnn_ppo" and sd == seeds[0]:
                frame = info["frame"]
                app = frame["approaches"]
                lrows = fmeta.get("lstm_rows", [])
                trace_rows.append(
                    {
                        "sim_time": float(frame["simTime"]),
                        "actual_speed_kmh": float(frame["summary"]["avgSpeedKmh"]),
                        "actual_ns_queue": float(app["N"]["queue"] + app["S"]["queue"]),
                        "actual_ew_queue": float(app["E"]["queue"] + app["W"]["queue"]),
                        "pred_5s_speed_kmh": float(lrows[0]["predictedAvgSpeedKmh"]) if lrows else float(frame["summary"]["avgSpeedKmh"]),
                        "pred_5s_ns_queue": float(lrows[0]["predictedNsQueue"]) if lrows else 0.0,
                        "pred_5s_ew_queue": float(lrows[0]["predictedEwQueue"]) if lrows else 0.0,
                        "pred_15s_speed_kmh": float(lrows[1]["predictedAvgSpeedKmh"]) if len(lrows) > 1 else float(frame["summary"]["avgSpeedKmh"]),
                        "action": int(act),
                        "allow_switch": bool(info["allow_switch"]),
                    }
                )
            obs, _, term, trunc, info = env.step(act)
            done = bool(term or trunc)
            step_idx += 1
            ep_stats = info["episode_statistics"]

        if trace_rows:
            # Causal timestamp-aligned verification: +6s (=2*3s steps) & +15s (=5*3s steps)
            p6_spd, a6_spd, p15_spd, a15_spd = [], [], [], []
            p6_q, a6_q = [], []
            for i in range(len(trace_rows)):
                if i + 2 < len(trace_rows):
                    p6_spd.append(trace_rows[i]["pred_5s_speed_kmh"])
                    a6_spd.append(trace_rows[i + 2]["actual_speed_kmh"])
                    p6_q.append(trace_rows[i]["pred_5s_ns_queue"] + trace_rows[i]["pred_5s_ew_queue"])
                    a6_q.append(trace_rows[i + 2]["actual_ns_queue"] + trace_rows[i + 2]["actual_ew_queue"])
                if i + 5 < len(trace_rows):
                    p15_spd.append(trace_rows[i]["pred_15s_speed_kmh"])
                    a15_spd.append(trace_rows[i + 5]["actual_speed_kmh"])
            trace_sample = {
                "regime": regime_name,
                "seed": sd,
                "steps": len(trace_rows),
                "speed_5s_mae_kmh": round(float(np.mean(np.abs(np.array(a6_spd) - np.array(p6_spd)))), 4),
                "speed_15s_mae_kmh": round(float(np.mean(np.abs(np.array(a15_spd) - np.array(p15_spd)))), 4),
                "total_queue_5s_mae": round(float(np.mean(np.abs(np.array(a6_q) - np.array(p6_q)))), 4),
            }

        per_seed.append({"seed": sd, **ep_stats, "inference_ms": round(float(np.mean(inf_ms)), 4)})

    env.close()
    agg = {
        m: _agg([float(r[m]) for r in per_seed])
        for m in (
            "avg_wait_sec",
            "avg_queue_veh",
            "avg_delay_sec",
            "avg_travel_time_sec",
            "throughput_veh",
            "episode_reward",
            "executed_switches",
            "inference_ms",
        )
    }
    return {"mode": mode, "label": ABLA_LABELS[mode], "state_dim": PHASE5_ABLATION_DIMS[mode], "aggregate": agg, "per_seed": per_seed, "causal_trace": trace_sample}


def _save_phase5_plots(histories: Dict[str, List[Dict[str, Any]]], eval_results: Dict[str, Any]) -> None:
    colors = {"ppo_only": "#64748b", "lstm_ppo": "#0ea5e9", "gnn_ppo": "#d97706", "lstm_gnn_ppo": "#2563eb"}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.5))
    for m in ABLA_ORDER:
        h = histories[m]
        ax1.plot([r["episode"] for r in h], [r["episode_reward"] for r in h], label=ABLA_LABELS[m], color=colors[m], lw=1.8)
        ax2.plot([r["episode"] for r in h], [r["avg_wait_sec"] for r in h], label=ABLA_LABELS[m], color=colors[m], lw=1.8)
    ax1.set_title("Phase 5 PPO Ablation Training Reward")
    ax1.set_xlabel("Episode")
    ax1.set_ylabel("Episode Reward")
    ax1.grid(alpha=0.25)
    ax1.legend(fontsize=8)
    ax2.set_title("Phase 5 Training Waiting Time (s)")
    ax2.set_xlabel("Episode")
    ax2.set_ylabel("Avg Wait (s)")
    ax2.grid(alpha=0.25)
    ax2.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "phase5_ablation_training_curves.png", dpi=200)
    fig.savefig(PLOTS_DIR / "phase5_ablation_training_curves.svg")
    plt.close(fig)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.5))
    x = np.arange(len(ABLA_ORDER))
    w = 0.36
    stat_res = {v["mode"]: v for v in eval_results["regimes"]["stationary_peak"]["variants"]}
    dyn_res = {v["mode"]: v for v in eval_results["regimes"]["dynamic_surge_rain"]["variants"]}

    ax1.bar(x - w / 2, [stat_res[m]["aggregate"]["avg_wait_sec"]["mean"] for m in ABLA_ORDER], width=w, label="Stationary Peak", color="#64748b")
    ax1.bar(x + w / 2, [dyn_res[m]["aggregate"]["avg_wait_sec"]["mean"] for m in ABLA_ORDER], width=w, label="Dynamic Surge + Rain", color="#2563eb")
    ax1.set_xticks(x)
    ax1.set_xticklabels(["A. PPO\nOnly", "B. LSTM\n+PPO", "C. GNN\n+PPO", "D. LSTM+\nGNN+PPO"], fontsize=8.5)
    ax1.set_ylabel("Avg Waiting Time (s)")
    ax1.set_title("4-Variant Ablation: Waiting Time (5 Seeds)")
    ax1.grid(axis="y", alpha=0.25)
    ax1.legend(fontsize=8)

    ax2.bar(x - w / 2, [stat_res[m]["aggregate"]["avg_queue_veh"]["mean"] for m in ABLA_ORDER], width=w, label="Stationary Peak", color="#64748b")
    ax2.bar(x + w / 2, [dyn_res[m]["aggregate"]["avg_queue_veh"]["mean"] for m in ABLA_ORDER], width=w, label="Dynamic Surge + Rain", color="#2563eb")
    ax2.set_xticks(x)
    ax2.set_xticklabels(["A. PPO\nOnly", "B. LSTM\n+PPO", "C. GNN\n+PPO", "D. LSTM+\nGNN+PPO"], fontsize=8.5)
    ax2.set_ylabel("Avg Queue Length (veh)")
    ax2.set_title("4-Variant Ablation: Queue Length (5 Seeds)")
    ax2.grid(axis="y", alpha=0.25)
    ax2.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "phase5_ablation_comparison.png", dpi=200)
    fig.savefig(PLOTS_DIR / "phase5_ablation_comparison.svg")
    plt.close(fig)


def run_phase5_pipeline(episodes: int = 18, seed: int = 42) -> Dict[str, Any]:
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    histories = {}
    for mode in ABLA_ORDER:
        histories[mode] = train_variant(mode=mode, episodes=episodes, episode_sec=150.0, decision_sec=3.0, seed=seed)

    eval_seeds = [42, 108, 256, 512, 1024]
    regimes_spec = {
        "stationary_peak": {"weather": "clear", "demand_scale": 1.45, "wave": "none"},
        "dynamic_surge_rain": {"weather": "rain", "demand_scale": 1.35, "wave": "alternating_surge"},
    }

    regimes_out: Dict[str, Any] = {}
    causal_traces = []
    for rname, rcfg in regimes_spec.items():
        variants = [
            evaluate_variant_on_regime(
                mode=m,
                regime_name=rname,
                weather=rcfg["weather"],
                demand_scale=rcfg["demand_scale"],
                wave=rcfg["wave"],
                seeds=eval_seeds,
            )
            for m in ABLA_ORDER
        ]
        base_waits = [r["avg_wait_sec"] for r in variants[0]["per_seed"]]
        base_queues = [r["avg_queue_veh"] for r in variants[0]["per_seed"]]
        for v in variants:
            if v["causal_trace"] is not None:
                causal_traces.append(v["causal_trace"])
            if v["mode"] != "ppo_only":
                v["vs_ppo_only"] = {
                    "wait": _paired_vs_baseline(base_waits, [r["avg_wait_sec"] for r in v["per_seed"]]),
                    "queue": _paired_vs_baseline(base_queues, [r["avg_queue_veh"] for r in v["per_seed"]]),
                }
            else:
                v["vs_ppo_only"] = {"verdict": "BASELINE"}
        regimes_out[rname] = {"config": rcfg, "variants": variants}

    summary = {
        "feature_fusion": {
            "core_features_11d": list(GYM_BASE_FEATURE_NAMES),
            "lstm_features_6d": list(PHASE5_LSTM_FEATURE_NAMES),
            "gnn_features_4d": list(GNN_FEATURE_NAMES),
            "sumo_graph_nodes": ["J0", "N_in", "S_in", "E_in", "W_in"],
            "ablation_dims": dict(PHASE5_ABLATION_DIMS),
        },
        "eval_seeds": eval_seeds,
        "episode_sec": 180.0,
        "causal_prediction_traces": causal_traces,
        "regimes": regimes_out,
    }
    (RESULTS_DIR / "phase5_integrated_rl_results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    _save_phase5_plots(histories, summary)

    print("=== Phase 5 4-Variant Ablation Results (5 Seeds x 180s) ===")
    for rname, rblock in regimes_out.items():
        print(f"  Regime: {rname}")
        for v in rblock["variants"]:
            a = v["aggregate"]
            print(
                f"    {v['mode']:12s} ({v['state_dim']}D) | Wait={a['avg_wait_sec']['mean']:5.2f}s | "
                f"Q={a['avg_queue_veh']['mean']:4.2f} | Delay={a['avg_delay_sec']['mean']:4.2f}s | "
                f"TT={a['avg_travel_time_sec']['mean']:5.2f}s | TP={a['throughput_veh']['mean']:5.1f} | Rew={a['episode_reward']['mean']:6.2f}"
            )
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=18)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    run_phase5_pipeline(episodes=args.episodes, seed=args.seed)
