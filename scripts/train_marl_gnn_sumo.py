"""Multi-Agent Reinforcement Learning (CTDE MAPPO + Inter-Intersection GNN) Trainer on SUMO 2x2 Grid.

Trains 4 interacting intersection agents (J0, J1, J2, J3) jointly with:
- MultiIntersectionGridGNN (2-layer inter-intersection GCN message passing across adjacent junctions)
- Shared-parameter decentralized actor conditioned on [local_obs_i (8) + GNN_neighbor_msg_i (8)] = 16 dims
- Clipped PPO + GAE updates over cooperative neighbor-coupled rewards
- Saves models/checkpoints/marl_grid_gnn.pt and models/checkpoints/marl_grid_mappo.pt

Usage (Windows PowerShell with Eclipse SUMO installed):
  netconvert --node-files=sumo/grid_2x2.nod.xml --edge-files=sumo/grid_2x2.edg.xml --output-file=sumo/grid_2x2.net.xml
  python scripts/train_marl_gnn_sumo.py --episodes 40 --duration 240
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn

from backend.marl_sumo_env import MultiIntersectionSUMOEnv
from models.gnn_encoder import GRID_2X2_JUNCTIONS, MultiIntersectionGridGNN
from models.rl_agents import PPOActorCritic, PPOTrainer


def ensure_grid_network() -> None:
    if not os.path.exists("sumo/grid_2x2.net.xml"):
        subprocess.run(
            [
                "netconvert",
                "--node-files=sumo/grid_2x2.nod.xml",
                "--edge-files=sumo/grid_2x2.edg.xml",
                "--output-file=sumo/grid_2x2.net.xml",
            ],
            check=True,
        )


def train_marl_gnn(episodes: int = 40, duration_sec: int = 240, decision_sec: float = 5.0, seed: int = 42) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)
    ensure_grid_network()

    gnn = MultiIntersectionGridGNN(in_dim=8, hidden_dim=32, out_dim=8)
    gnn_opt = torch.optim.Adam(gnn.parameters(), lr=5e-3)
    gnn_loss_fn = nn.MSELoss()

    # Shared-parameter CTDE MAPPO actor-critic: [8 local features + 8 GNN neighbor message dims]
    policy = PPOActorCritic(state_dim=16, action_dim=2, hidden_dim=64)
    trainer = PPOTrainer(policy, lr=3e-4, gamma=0.96, gae_lambda=0.95, clip_eps=0.2)

    weathers = ["clear", "clear", "rain", "fog"]
    n_decisions = max(10, int(duration_sec / decision_sec))
    history: List[Dict] = []

    for ep in range(1, episodes + 1):
        weather = weathers[(ep - 1) % len(weathers)]
        env = MultiIntersectionSUMOEnv(seed=seed + ep * 19, weather=weather, coop_weight=0.35)
        obs = env.reset()

        states_buf, actions_buf, lp_buf, rew_buf, val_buf, done_buf = [], [], [], [], [], []
        gnn_x_seq, gnn_y_seq = [], []
        ep_queues = []

        for step_idx in range(n_decisions):
            x_t = torch.tensor(obs, dtype=torch.float32)  # (4, 8)
            with torch.no_grad():
                gnn_msg, _ = gnn(x_t)  # (4, 8)
            gnn_np = gnn_msg.numpy()

            actions: Dict[str, int] = {}
            step_records = []
            for i, j_id in enumerate(GRID_2X2_JUNCTIONS):
                joint_s = np.concatenate([obs[i], gnn_np[i]], axis=0)  # (16,)
                can_sw = env.fsms[j_id].can_switch()
                act, lp, val = policy.select_action(
                    torch.tensor(joint_s, dtype=torch.float32),
                    deterministic=False,
                    allow_switch=can_sw,
                )
                actions[j_id] = act
                step_records.append((j_id, joint_s, act, lp, val))

            next_obs, coop_rewards, info = env.step_decision(actions, decision_sec=decision_sec)
            ep_queues.append(info["total_queue"])

            # Supervised GNN next-step inter-junction queue target (4, 2)
            gnn_x_seq.append(obs.copy())
            gnn_y_seq.append(next_obs[:, :2].copy())

            is_last = step_idx == n_decisions - 1
            for j_id, joint_s, act, lp, val in step_records:
                states_buf.append(joint_s)
                actions_buf.append(act)
                lp_buf.append(lp)
                rew_buf.append(coop_rewards[j_id])
                val_buf.append(val)
                done_buf.append(is_last)

            obs = next_obs

        env.close()

        # 1. Supervised update of MultiIntersectionGridGNN on inter-junction spillback transitions
        gx_t = torch.tensor(np.array(gnn_x_seq, dtype=np.float32))
        gy_t = torch.tensor(np.array(gnn_y_seq, dtype=np.float32))
        gnn.train()
        for _ in range(5):
            gnn_opt.zero_grad()
            _, pred_q = gnn(gx_t)
            g_loss = gnn_loss_fn(pred_q, gy_t)
            g_loss.backward()
            gnn_opt.step()
        gnn.eval()

        # 2. Clipped MAPPO policy update across all 4 junction trajectories
        ppo_stats = trainer.update(states_buf, actions_buf, lp_buf, rew_buf, val_buf, done_buf)

        rec = {
            "episode": ep,
            "weather": weather,
            "mean_network_queue": round(float(np.mean(ep_queues)), 2),
            "mean_coop_reward": round(float(np.mean(rew_buf)), 3),
            "gnn_spillback_rmse": round(float(np.sqrt(g_loss.item())), 4),
            **ppo_stats,
        }
        history.append(rec)
        print(
            f"[MARL GNN+MAPPO 2x2] Ep {ep:02d}/{episodes} ({weather:5s}) | "
            f"GridQueue={rec['mean_network_queue']:5.2f} | CoopReward={rec['mean_coop_reward']:6.3f} | "
            f"GNN_RMSE={rec['gnn_spillback_rmse']:.4f}"
        )

    os.makedirs("models/checkpoints", exist_ok=True)
    os.makedirs("results", exist_ok=True)
    torch.save({"state_dict": gnn.state_dict(), "junctions": GRID_2X2_JUNCTIONS, "trained": True}, "models/checkpoints/marl_grid_gnn.pt")
    torch.save({"state_dict": policy.state_dict(), "state_dim": 16, "junctions": GRID_2X2_JUNCTIONS}, "models/checkpoints/marl_grid_mappo.pt")
    with open("results/marl_grid_training_history.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)
    print("Saved trained 4-intersection MARL+GNN checkpoints -> models/checkpoints/marl_grid_*.pt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=40)
    parser.add_argument("--duration", type=int, default=240)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    train_marl_gnn(episodes=args.episodes, duration_sec=args.duration, seed=args.seed)
