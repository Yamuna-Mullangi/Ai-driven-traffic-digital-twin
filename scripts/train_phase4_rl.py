"""Phase 4: Safe Adaptive Traffic Signal Control Using PPO & 5-Controller Evaluation.

Trains PPO and DQN directly inside `GymSUMOSignalEnv` (SUMO + TraCI), runs
reward-weight sensitivity experiments, and benchmarks all 5 required controllers:
  1. fixed_time
  2. actuated
  3. max_pressure (TraCI inbound queue minus half outbound edge halting load)
  4. dqn (checkpoint-loaded Double-DQN)
  5. ppo (checkpoint-loaded Clipped PPO + GAE)

All 5 baselines are evaluated under identical demand, simulation duration, and random seeds.
"""

from __future__ import annotations

import argparse
import json
import os
import random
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
import traci

from backend.rl_environment import GymSUMOSignalEnv, Phase4RLInferenceController, RewardWeights
from models.rl_agents import PPOActorCritic, PPOTrainer, ReplayDQNAgent

CKPT_DIR = ROOT_DIR / "models" / "checkpoints"
RESULTS_DIR = ROOT_DIR / "results"
PLOTS_DIR = ROOT_DIR / "plots"

REWARD_PROFILES: Dict[str, RewardWeights] = {
    "balanced": RewardWeights("balanced", w_queue=0.45, w_wait=0.35, w_throughput=0.55, w_switch=0.25),
    "queue_heavy": RewardWeights("queue_heavy", w_queue=0.80, w_wait=0.35, w_throughput=0.35, w_switch=0.25),
    "throughput_heavy": RewardWeights("throughput_heavy", w_queue=0.25, w_wait=0.25, w_throughput=0.95, w_switch=0.20),
}


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _max_pressure_action(frame: Dict[str, Any]) -> int:
    """Computes genuine Varaiya-style Max-Pressure using TraCI inbound - 0.5*outbound queues."""
    if not frame["signal"]["canSwitch"]:
        return 0
    app = frame["approaches"]
    q_in_ns = float(app["N"]["queue"] + app["S"]["queue"])
    q_in_ew = float(app["E"]["queue"] + app["W"]["queue"])

    try:
        q_out_ns = float(
            traci.edge.getLastStepHaltingNumber("N_out")
            + traci.edge.getLastStepHaltingNumber("S_out")
        )
        q_out_ew = float(
            traci.edge.getLastStepHaltingNumber("E_out")
            + traci.edge.getLastStepHaltingNumber("W_out")
        )
    except Exception:
        q_out_ns = 0.0
        q_out_ew = 0.0

    p_ns = q_in_ns - 0.5 * q_out_ns
    p_ew = q_in_ew - 0.5 * q_out_ew
    if frame["signal"]["nsColor"] == "green":
        return 1 if p_ew > p_ns + 1.0 else 0
    return 1 if p_ns > p_ew + 1.0 else 0


def _rule_action(strategy: str, frame: Dict[str, Any]) -> int:
    allow_switch = bool(frame["signal"]["canSwitch"])
    if strategy == "fixed_time":
        return 1 if (allow_switch and float(frame["signal"]["phaseTimer"]) >= 28.0) else 0
    if strategy == "actuated":
        if not allow_switch:
            return 0
        app = frame["approaches"]
        ns_q = app["N"]["queue"] + app["S"]["queue"]
        ew_q = app["E"]["queue"] + app["W"]["queue"]
        cur_q = ns_q if frame["signal"]["nsColor"] == "green" else ew_q
        opp_q = ew_q if frame["signal"]["nsColor"] == "green" else ns_q
        return 1 if (opp_q > cur_q + 2 or (cur_q == 0 and opp_q > 0)) else 0
    if strategy == "max_pressure":
        return _max_pressure_action(frame)
    raise ValueError(f"Unknown rule strategy: {strategy}")


def train_phase4_ppo(
    episodes: int = 36,
    episode_sec: float = 180.0,
    decision_sec: float = 3.0,
    seed: int = 42,
    weights: RewardWeights = REWARD_PROFILES["balanced"],
    ckpt_name: str = "phase4_ppo_agent.pt",
) -> List[Dict[str, Any]]:
    _set_seed(seed)
    env = GymSUMOSignalEnv(
        episode_sec=episode_sec,
        decision_interval_sec=decision_sec,
        seed=seed,
        demand_scale=1.35,
        reward_weights=weights,
    )
    policy = PPOActorCritic(state_dim=env.obs_dim, action_dim=2, hidden_dim=64)
    trainer = PPOTrainer(policy, lr=6e-4, gamma=0.96, gae_lambda=0.95, clip_eps=0.2, entropy_coef=0.02)

    demand_cycle = [1.0, 1.35, 1.65, 1.25]
    best_score = -1e9
    best_state = {k: v.clone() for k, v in policy.state_dict().items()}
    best_ep = 1
    history: List[Dict[str, Any]] = []

    states_b, acts_b, lps_b, rews_b, vals_b, dones_b, allow_b = [], [], [], [], [], [], []
    for ep in range(1, episodes + 1):
        d_scale = demand_cycle[(ep - 1) % len(demand_cycle)]
        obs, info = env.reset(seed=seed + ep * 13, options={"demand_scale": d_scale, "weather": "clear"})
        done = False
        ep_stats: Dict[str, Any] = {}
        while not done:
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
            ep_stats = info["episode_statistics"]

        ppo_stats: Dict[str, Any] = {}
        if ep % 2 == 0 or ep == episodes:
            ppo_stats = trainer.update(states_b, acts_b, lps_b, rews_b, vals_b, dones_b, allow_b)
            states_b.clear(); acts_b.clear(); lps_b.clear(); rews_b.clear(); vals_b.clear(); dones_b.clear(); allow_b.clear()

        if ep >= 6 and ep_stats["episode_reward"] > best_score:
            best_score = float(ep_stats["episode_reward"])
            best_ep = ep
            best_state = {k: v.clone() for k, v in policy.state_dict().items()}

        rec = {"episode": ep, "demand_scale": d_scale, **ep_stats, **ppo_stats}
        history.append(rec)
        if ep % 6 == 0 or ep == episodes:
            print(
                f"[Phase4 PPO ({weights.name})] Ep {ep:02d}/{episodes} | Reward={ep_stats['episode_reward']:7.2f} | "
                f"Wait={ep_stats['avg_wait_sec']:5.2f}s | Q={ep_stats['avg_queue_veh']:4.2f} | TP={ep_stats['throughput_veh']}",
                flush=True,
            )

    env.close()
    policy.load_state_dict(best_state)
    torch.save(
        {
            "algo": "ppo",
            "state_dict": policy.state_dict(),
            "state_dim": env.obs_dim,
            "action_dim": 2,
            "include_extensions": False,
            "best_episode": best_ep,
            "episodes": episodes,
            "decision_interval_sec": decision_sec,
            "reward_weights": weights.__dict__,
            "seed": seed,
        },
        CKPT_DIR / ckpt_name,
    )
    return history


def train_phase4_dqn(
    episodes: int = 36,
    episode_sec: float = 180.0,
    decision_sec: float = 3.0,
    seed: int = 42,
    weights: RewardWeights = REWARD_PROFILES["balanced"],
) -> List[Dict[str, Any]]:
    _set_seed(seed)
    env = GymSUMOSignalEnv(
        episode_sec=episode_sec,
        decision_interval_sec=decision_sec,
        seed=seed,
        demand_scale=1.35,
        reward_weights=weights,
    )
    agent = ReplayDQNAgent(state_dim=env.obs_dim, action_dim=2, lr=1e-3, gamma=0.96, batch_size=64)
    demand_cycle = [1.0, 1.35, 1.65, 1.25]
    best_score = -1e9
    best_state = {k: v.clone() for k, v in agent.q_net.state_dict().items()}
    best_ep = 1
    history: List[Dict[str, Any]] = []

    for ep in range(1, episodes + 1):
        d_scale = demand_cycle[(ep - 1) % len(demand_cycle)]
        eps = max(0.05, 1.0 - 0.95 * (ep / max(1, int(episodes * 0.85))))
        obs, info = env.reset(seed=seed + ep * 17, options={"demand_scale": d_scale, "weather": "clear"})
        done = False
        ep_losses: List[float] = []
        ep_stats: Dict[str, Any] = {}
        while not done:
            can_sw = bool(info["allow_switch"])
            act = agent.select_action(obs, epsilon=eps, allow_switch=can_sw)
            next_obs, reward, term, trunc, info = env.step(act)
            done = bool(term or trunc)
            agent.store(obs, act, reward, next_obs, done)
            ep_losses.append(agent.train_step())
            obs = next_obs
            ep_stats = info["episode_statistics"]

        if ep >= 6 and ep_stats["episode_reward"] > best_score:
            best_score = float(ep_stats["episode_reward"])
            best_ep = ep
            best_state = {k: v.clone() for k, v in agent.q_net.state_dict().items()}

        rec = {
            "episode": ep,
            "demand_scale": d_scale,
            "epsilon": round(eps, 4),
            "avg_td_loss": round(float(np.mean(ep_losses)) if ep_losses else 0.0, 5),
            **ep_stats,
        }
        history.append(rec)
        if ep % 6 == 0 or ep == episodes:
            print(
                f"[Phase4 DQN] Ep {ep:02d}/{episodes} | Reward={ep_stats['episode_reward']:7.2f} | "
                f"Wait={ep_stats['avg_wait_sec']:5.2f}s | Q={ep_stats['avg_queue_veh']:4.2f} | TP={ep_stats['throughput_veh']}",
                flush=True,
            )

    env.close()
    agent.q_net.load_state_dict(best_state)
    torch.save(
        {
            "algo": "dqn",
            "state_dict": agent.q_net.state_dict(),
            "state_dim": env.obs_dim,
            "action_dim": 2,
            "include_extensions": False,
            "best_episode": best_ep,
            "episodes": episodes,
            "decision_interval_sec": decision_sec,
            "reward_weights": weights.__dict__,
            "seed": seed,
        },
        CKPT_DIR / "phase4_dqn_agent.pt",
    )
    return history


def evaluate_controller_on_seeds(
    strategy: str,
    seeds: List[int],
    demand_scale: float = 1.45,
    episode_sec: float = 180.0,
    decision_sec: float = 3.0,
    weights: RewardWeights = REWARD_PROFILES["balanced"],
    checkpoint_path: str | None = None,
) -> Dict[str, Any]:
    env = GymSUMOSignalEnv(
        episode_sec=episode_sec,
        decision_interval_sec=decision_sec,
        demand_scale=demand_scale,
        reward_weights=weights,
    )
    inf_ctrl = Phase4RLInferenceController(checkpoint_path) if checkpoint_path else None
    per_seed = []

    for sd in seeds:
        obs, info = env.reset(seed=sd, options={"demand_scale": demand_scale, "weather": "clear"})
        done = False
        ep_stats: Dict[str, Any] = {}
        inf_times_ms: List[float] = []
        while not done:
            frame = info["frame"]
            allow_sw = bool(info["allow_switch"])
            t0 = time.perf_counter()
            if inf_ctrl is not None:
                act = inf_ctrl.select_action(obs, allow_switch=allow_sw)
            else:
                act = _rule_action(strategy, frame)
            inf_times_ms.append((time.perf_counter() - t0) * 1000.0)
            obs, _, term, trunc, info = env.step(act)
            done = bool(term or trunc)
            ep_stats = info["episode_statistics"]

        per_seed.append(
            {
                "seed": int(sd),
                **ep_stats,
                "inference_ms": round(float(np.mean(inf_times_ms)), 4),
            }
        )
    env.close()

    agg = {}
    for metric in (
        "avg_wait_sec",
        "avg_queue_veh",
        "avg_delay_sec",
        "avg_travel_time_sec",
        "throughput_veh",
        "episode_reward",
        "executed_switches",
        "inference_ms",
    ):
        vals = [float(r[metric]) for r in per_seed]
        agg[metric] = {
            "mean": round(float(np.mean(vals)), 4),
            "std": round(float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0, 4),
        }
    return {"strategy": strategy, "aggregate": agg, "per_seed": per_seed}


def run_phase4_pipeline(episodes: int = 36, seed: int = 42) -> Dict[str, Any]:
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    ppo_hist = train_phase4_ppo(episodes=episodes, seed=seed, weights=REWARD_PROFILES["balanced"], ckpt_name="phase4_ppo_agent.pt")
    (RESULTS_DIR / "phase4_ppo_training_history.json").write_text(json.dumps(ppo_hist, indent=2), encoding="utf-8")

    dqn_hist = train_phase4_dqn(episodes=episodes, seed=seed, weights=REWARD_PROFILES["balanced"])
    (RESULTS_DIR / "phase4_dqn_training_history.json").write_text(json.dumps(dqn_hist, indent=2), encoding="utf-8")

    # Task 4: Reward Sensitivity Experiment (train matched-horizon variants for queue_heavy & throughput_heavy)
    sens_episodes = max(12, episodes // 2)
    sens_seeds = [42, 108, 256]
    sensitivity = {}
    for pname, pw in REWARD_PROFILES.items():
        if pname == "balanced":
            ckpt_p = str(CKPT_DIR / "phase4_ppo_agent.pt")
        else:
            c_name = f"phase4_ppo_{pname}.pt"
            train_phase4_ppo(episodes=sens_episodes, seed=seed, weights=pw, ckpt_name=c_name)
            ckpt_p = str(CKPT_DIR / c_name)
        res = evaluate_controller_on_seeds(f"ppo_{pname}", sens_seeds, demand_scale=1.45, weights=pw, checkpoint_path=ckpt_p)
        sensitivity[pname] = {"weights": pw.__dict__, **res["aggregate"]}

    # Task 6 & 7: 5-Controller Identical-Seed Benchmark
    eval_seeds = [42, 108, 256, 512, 1024]
    controllers_spec = [
        ("fixed_time", None),
        ("actuated", None),
        ("max_pressure", None),
        ("dqn", str(CKPT_DIR / "phase4_dqn_agent.pt")),
        ("ppo", str(CKPT_DIR / "phase4_ppo_agent.pt")),
    ]
    benchmarks = [
        evaluate_controller_on_seeds(name, eval_seeds, demand_scale=1.45, checkpoint_path=ckpt)
        for name, ckpt in controllers_spec
    ]

    summary = {
        "gym_env": "GymSUMOSignalEnv (11-D core + 22-D extension-ready, Discrete(2), 3.0s decision step)",
        "eval_seeds": eval_seeds,
        "demand_scale": 1.45,
        "episode_sec": 180.0,
        "reward_sensitivity": sensitivity,
        "baseline_comparison": benchmarks,
    }
    (RESULTS_DIR / "phase4_rl_results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    _save_phase4_plots(ppo_hist, dqn_hist, benchmarks)

    print("=== Phase 4 Baseline Comparison (5 Seeds x 180s, demand=1.45) ===")
    for b in benchmarks:
        a = b["aggregate"]
        print(
            f"  {b['strategy']:12s} | Wait={a['avg_wait_sec']['mean']:5.2f}s | Q={a['avg_queue_veh']['mean']:4.2f} | "
            f"Delay={a['avg_delay_sec']['mean']:4.2f}s | TT={a['avg_travel_time_sec']['mean']:5.2f}s | "
            f"TP={a['throughput_veh']['mean']:5.1f} | Rew={a['episode_reward']['mean']:6.2f}"
        )
    return summary


def _save_phase4_plots(
    ppo_hist: List[Dict[str, Any]],
    dqn_hist: List[Dict[str, Any]],
    benchmarks: List[Dict[str, Any]],
) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4))
    ax1.plot([r["episode"] for r in ppo_hist], [r["episode_reward"] for r in ppo_hist], label="PPO Episode Reward", color="#2563eb", linewidth=2)
    ax1.plot([r["episode"] for r in dqn_hist], [r["episode_reward"] for r in dqn_hist], label="DQN Episode Reward", color="#d97706", linewidth=1.8)
    ax1.set_title("Phase 4 PPO vs DQN Episode Reward (GymSUMOSignalEnv)")
    ax1.set_xlabel("Episode")
    ax1.set_ylabel("Episode Reward")
    ax1.grid(alpha=0.25)
    ax1.legend()

    ax2.plot([r["episode"] for r in ppo_hist], [r["avg_wait_sec"] for r in ppo_hist], label="PPO Avg Wait (s)", color="#2563eb", linewidth=2)
    ax2.plot([r["episode"] for r in dqn_hist], [r["avg_wait_sec"] for r in dqn_hist], label="DQN Avg Wait (s)", color="#d97706", linewidth=1.8)
    ax2.set_title("Waiting Time Evolution During Training")
    ax2.set_xlabel("Episode")
    ax2.set_ylabel("Avg Waiting Time (s)")
    ax2.grid(alpha=0.25)
    ax2.legend()
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "phase4_rl_training_curves.png", dpi=200)
    fig.savefig(PLOTS_DIR / "phase4_rl_training_curves.svg")
    plt.close(fig)

    names = [b["strategy"] for b in benchmarks]
    waits = [b["aggregate"]["avg_wait_sec"]["mean"] for b in benchmarks]
    queues = [b["aggregate"]["avg_queue_veh"]["mean"] for b in benchmarks]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.4))
    colors = ["#94a3b8", "#64748b", "#0ea5e9", "#d97706", "#2563eb"]
    ax1.bar(names, waits, color=colors)
    ax1.set_title("Average Waiting Time across 5 Seeds (s)")
    ax1.set_ylabel("Avg Waiting Time (s)")
    ax1.grid(axis="y", alpha=0.25)

    ax2.bar(names, queues, color=colors)
    ax2.set_title("Average Queue Length across 5 Seeds (veh)")
    ax2.set_ylabel("Avg Queue (veh)")
    ax2.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "phase4_baseline_comparison.png", dpi=200)
    fig.savefig(PLOTS_DIR / "phase4_baseline_comparison.svg")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=36)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    run_phase4_pipeline(episodes=args.episodes, seed=args.seed)
