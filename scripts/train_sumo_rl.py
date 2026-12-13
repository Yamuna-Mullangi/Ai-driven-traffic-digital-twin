"""Stage 5 / Phase 7 — Closed-Loop Native SUMO RL Trainer for DQN & All PPO Variants.

Trains reproducible checkpoints on genuine Eclipse SUMO + TraCI:
  - dqn          : Double-DQN (7-dim local state)
  - ppo          : PPO without LSTM/GNN (7-dim local state)
  - lstm_ppo     : PPO + trained SUMO LSTM predictions (11-dim)
  - gnn_ppo      : PPO + trained SUMO GNN spatial embeddings (11-dim)
  - lstm_gnn_ppo : PPO + trained SUMO LSTM + GNN (15-dim)
  - full_ppo     : Full Proposed Model (PPO + LSTM + GNN + Weather & EV awareness, 18-dim)
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from pathlib import Path
from typing import Any, Dict, List

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import numpy as np
import torch

from backend.rl_environment import AGENT_SPECS, SUMOTrafficRLEnv
from models.rl_agents import PPOActorCritic, PPOTrainer, ReplayDQNAgent


def train_native_sumo_rl(
    agent_type: str = "full_ppo",
    episodes: int = 36,
    episode_sec: int = 150,
    decision_interval_sec: float = 5.0,
    seed: int = 42,
) -> Dict[str, Any]:
    if agent_type not in AGENT_SPECS:
        raise ValueError(f"Unsupported agent '{agent_type}'. Choose from {list(AGENT_SPECS)}.")

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    spec = AGENT_SPECS[agent_type]
    state_dim = spec.state_dim
    n_decisions = max(10, int(round(episode_sec / decision_interval_sec)))
    steps_per_dec = max(10, int(round(decision_interval_sec * 10)))

    if spec.algo == "ppo":
        policy = PPOActorCritic(state_dim=state_dim, action_dim=2, hidden_dim=64)
        trainer = PPOTrainer(
            policy,
            lr=1e-3,
            gamma=0.96,
            gae_lambda=0.95,
            clip_eps=0.2,
            entropy_coef=0.025,
            ppo_epochs=6,
            batch_size=32,
        )
        dqn = None
        algo_cfg: Dict[str, Any] = {
            "algo": "Clipped-PPO+GAE",
            "lr": 1e-3,
            "gamma": 0.96,
            "gae_lambda": 0.95,
            "clip_eps": 0.2,
            "entropy_coef": 0.025,
            "ppo_epochs": 6,
            "batch_size": 32,
            "rollout_episodes": 2,
        }
    else:
        policy = None
        trainer = None
        dqn = ReplayDQNAgent(
            state_dim=state_dim,
            action_dim=2,
            lr=1e-3,
            gamma=0.96,
            buffer_size=12000,
            batch_size=64,
            target_sync_every=60,
        )
        algo_cfg = {
            "algo": "Double-DQN",
            "lr": 1e-3,
            "gamma": 0.96,
            "buffer_size": 12000,
            "batch_size": 64,
            "target_sync_every": 60,
            "epsilon_start": 1.0,
            "epsilon_end": 0.05,
        }

    curriculum = [
        ("clear", 1.00),
        ("clear", 1.30),
        ("rain", 1.15),
        ("fog", 0.95),
    ]
    history: List[Dict[str, Any]] = []

    env = SUMOTrafficRLEnv(
        agent_type=agent_type,
        decision_interval_sec=decision_interval_sec,
        seed=seed,
        require_trained_encoders=True,
    )

    rollout_states, rollout_actions, rollout_lps, rollout_rewards, rollout_values, rollout_dones, rollout_allow_sw = (
        [], [], [], [], [], [], []
    )
    rollout_episodes = 2  # 18 PPO updates over 36 episodes

    best_score = -float("inf")
    best_state_dict = None
    best_episode = episodes

    try:
        for ep in range(1, episodes + 1):
            weather, scale = curriculum[(ep - 1) % len(curriculum)]
            state, info0 = env.reset(seed=seed + ep * 13, weather=weather, demand_scale=scale)
            frame = info0["frame"]

            ep_rewards: List[float] = []
            wait_samples: List[float] = []
            queue_samples: List[float] = []
            speed_samples: List[float] = []
            td_losses: List[float] = []
            epsilon = max(0.05, 1.0 - (ep / max(1, int(episodes * 0.8))) * 0.95)
            ev_schedule = (
                (int(n_decisions * steps_per_dec * 0.35), "E" if ep % 2 == 0 else "N")
                if (ep % 3 == 0)
                else None
            )

            for dec_idx in range(n_decisions):
                allow_switch = bool(frame["signal"]["canSwitch"])
                ev_info = frame["emergency"]
                ev_needs_switch = (
                    spec.use_emergency
                    and ev_info["active"]
                    and allow_switch
                    and (
                        (ev_info["approach"] in ("N", "S") and frame["signal"]["nsColor"] != "green")
                        or (ev_info["approach"] in ("E", "W") and frame["signal"]["ewColor"] != "green")
                    )
                )

                if dqn is not None:
                    action = (
                        1
                        if ev_needs_switch
                        else dqn.select_action(state, epsilon=epsilon, allow_switch=allow_switch)
                    )
                    next_state, reward, step_info = env.step(
                        action,
                        ev_dispatch_at_step=ev_schedule,
                        current_step_base=dec_idx * steps_per_dec,
                    )
                    is_done = dec_idx == n_decisions - 1
                    dqn.store(state, action, reward, next_state, is_done)
                    td_l = dqn.train_step()
                    if td_l > 0.0:
                        td_losses.append(td_l)
                    ep_rewards.append(reward)
                else:
                    assert policy is not None
                    action, log_p, val = policy.select_action(
                        torch.tensor(state, dtype=torch.float32),
                        deterministic=False,
                        allow_switch=allow_switch,
                    )
                    if ev_needs_switch:
                        action = 1
                    next_state, reward, step_info = env.step(
                        action,
                        ev_dispatch_at_step=ev_schedule,
                        current_step_base=dec_idx * steps_per_dec,
                    )
                    rollout_states.append(state)
                    rollout_actions.append(action)
                    rollout_lps.append(log_p)
                    rollout_rewards.append(reward)
                    rollout_values.append(val)
                    rollout_dones.append(dec_idx == n_decisions - 1)
                    rollout_allow_sw.append(allow_switch)
                    ep_rewards.append(reward)

                state = next_state
                frame = step_info["frame"]
                wait_samples.append(step_info["mean_wait"])
                queue_samples.append(step_info["mean_queue"])
                speed_samples.append(float(frame["summary"]["avgSpeedKmh"]))

            diag = {
                "executed_switches": env.ctrl.executed_switches,
                "yellow_transitions": env.ctrl.yellow_transitions,
                "all_red_transitions": env.ctrl.all_red_transitions,
                "blocked_early_switches": env.ctrl.blocked_early_switches,
            }
            throughput_ep = int(env.ctrl.throughput_total)
            ev_delay_ep = round(float(env.ctrl.emergency_wait_accum), 2)
            env.close()

            update_info: Dict[str, Any] = {}
            if trainer is not None and (ep % rollout_episodes == 0 or ep == episodes):
                update_info = trainer.update(
                    rollout_states,
                    rollout_actions,
                    rollout_lps,
                    rollout_rewards,
                    rollout_values,
                    rollout_dones,
                    allow_switches=rollout_allow_sw,
                )
                rollout_states.clear()
                rollout_actions.clear()
                rollout_lps.clear()
                rollout_rewards.clear()
                rollout_values.clear()
                rollout_dones.clear()
                rollout_allow_sw.clear()
            elif dqn is not None:
                update_info = {
                    "epsilon": round(epsilon, 4),
                    "avg_td_loss": round(float(np.mean(td_losses)) if td_losses else 0.0, 5),
                }

            ep_total_r = float(sum(ep_rewards))
            # Track best policy in second half of training (after exploration & curriculum cycles)
            if ep >= episodes // 2:
                # Normalize reward slightly by demand scale so heavy-demand isn't penalized unfairly
                score = ep_total_r / max(0.8, scale)
                if score > best_score:
                    best_score = score
                    best_episode = ep
                    best_state_dict = {
                        k: v.clone()
                        for k, v in (policy.state_dict() if policy is not None else dqn.q_net.state_dict()).items()
                    }

            rec: Dict[str, Any] = {
                "episode": ep,
                "agent": agent_type,
                "weather": weather,
                "demand_scale": scale,
                "total_reward": round(ep_total_r, 2),
                "avg_wait_sec": round(float(np.mean(wait_samples)) if wait_samples else 0.0, 2),
                "avg_queue": round(float(np.mean(queue_samples)) if queue_samples else 0.0, 2),
                "avg_speed_kmh": round(float(np.mean(speed_samples)) if speed_samples else 0.0, 2),
                "throughput": throughput_ep,
                "ev_delay_sec": ev_delay_ep,
                "diagnostics": diag,
                **update_info,
            }
            history.append(rec)
            print(
                f"[{agent_type.upper():12s}] Ep {ep:02d}/{episodes} ({weather:5s}, {scale:.2f}x) | "
                f"R={rec['total_reward']:7.2f} | Wait={rec['avg_wait_sec']:4.2f}s | "
                f"Q={rec['avg_queue']:4.2f} | TP={throughput_ep:2d} | Sw={diag['executed_switches']:2d}",
                flush=True,
            )
    finally:
        env.close()

    os.makedirs("models/checkpoints", exist_ok=True)
    os.makedirs("results", exist_ok=True)
    ckpt_path = f"models/checkpoints/sumo_{agent_type}_agent.pt"
    ckpt_meta = {
        "agent": agent_type,
        "state_dim": state_dim,
        "episodes": episodes,
        "episode_sec": episode_sec,
        "decision_interval_sec": decision_interval_sec,
        "seed": seed,
        "best_episode": best_episode,
        "use_lstm": spec.use_lstm,
        "use_gnn": spec.use_gnn,
        "use_weather": spec.use_weather,
        "use_emergency": spec.use_emergency,
        "config": algo_cfg,
    }
    final_sd = best_state_dict if best_state_dict is not None else (
        policy.state_dict() if policy is not None else dqn.q_net.state_dict()
    )
    torch.save({"state_dict": final_sd, **ckpt_meta}, ckpt_path)

    hist_path = f"results/sumo_{agent_type}_training_history.json"
    with open(hist_path, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)
    print(f"Saved trained native SUMO checkpoint -> {ckpt_path} (best_ep={best_episode})", flush=True)
    return {"checkpoint": ckpt_path, "metadata": ckpt_meta, "history": history}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--agent",
        choices=[*AGENT_SPECS.keys(), "all", "all_ppo"],
        default="full_ppo",
    )
    parser.add_argument("--episodes", type=int, default=36)
    parser.add_argument("--duration", type=int, default=150, help="Episode duration in seconds")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.agent == "all":
        targets = list(AGENT_SPECS.keys())
    elif args.agent == "all_ppo":
        targets = [k for k in AGENT_SPECS.keys() if k != "dqn"]
    else:
        targets = [args.agent]
    for ag in targets:
        train_native_sumo_rl(ag, episodes=args.episodes, episode_sec=args.duration, seed=args.seed)
