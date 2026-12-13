"""PyTorch Clipped PPO Actor-Critic and Experience-Replay DQN Signal Control Agents.

Fixes critical RL control bugs:
- Clean 2-action space: 0 = KEEP_CURRENT_GREEN, 1 = SWITCH_PHASE (via yellow + all-red clearance)
  eliminating dead/no-op actions.
- Genuine Clipped PPO objective (clip_eps=0.2) + GAE(lambda=0.95) + entropy regularization
  + multi-epoch mini-batch updates (replaces single-step vanilla REINFORCE).
- Genuine DQN with experience replay buffer, target network, Huber loss, and epsilon decay.
"""

from __future__ import annotations

import random
from collections import deque
from typing import Deque, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical


def _orthogonal_init(layer: nn.Linear, gain: float = np.sqrt(2.0)) -> nn.Linear:
    nn.init.orthogonal_(layer.weight, gain=gain)
    nn.init.constant_(layer.bias, 0.0)
    return layer


class PPOActorCritic(nn.Module):
    """Clipped PPO Actor-Critic for discrete traffic-signal phase control."""

    def __init__(self, state_dim: int, action_dim: int = 2, hidden_dim: int = 64):
        super().__init__()
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.actor_net = nn.Sequential(
            _orthogonal_init(nn.Linear(state_dim, hidden_dim)),
            nn.Tanh(),
            _orthogonal_init(nn.Linear(hidden_dim, hidden_dim)),
            nn.Tanh(),
            _orthogonal_init(nn.Linear(hidden_dim, action_dim), gain=0.01),
        )
        self.critic_net = nn.Sequential(
            _orthogonal_init(nn.Linear(state_dim, hidden_dim)),
            nn.Tanh(),
            _orthogonal_init(nn.Linear(hidden_dim, hidden_dim)),
            nn.Tanh(),
            _orthogonal_init(nn.Linear(hidden_dim, 1), gain=1.0),
        )

    def forward(self, state: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        logits = self.actor_net(state)
        value = self.critic_net(state).squeeze(-1)
        return logits, value

    @torch.no_grad()
    def select_action(
        self,
        state: torch.Tensor,
        deterministic: bool = False,
        allow_switch: bool = True,
    ) -> Tuple[int, float, float]:
        logits, value = self.forward(state.unsqueeze(0))
        logits = logits.squeeze(0)
        if not allow_switch:
            # Mask SWITCH action cleanly when min_green has not elapsed
            logits = logits.clone()
            logits[1] = -1e9
        dist = Categorical(logits=logits)
        action = torch.argmax(logits) if deterministic else dist.sample()
        return int(action.item()), float(dist.log_prob(action).item()), float(value.item())


class PPOTrainer:
    """Computes GAE advantages and runs clipped PPO mini-batch updates."""

    def __init__(
        self,
        policy: PPOActorCritic,
        lr: float = 1e-3,
        gamma: float = 0.96,
        gae_lambda: float = 0.95,
        clip_eps: float = 0.2,
        entropy_coef: float = 0.025,
        value_coef: float = 0.5,
        ppo_epochs: int = 6,
        batch_size: int = 32,
    ):
        self.policy = policy
        self.optimizer = torch.optim.Adam(policy.parameters(), lr=lr, eps=1e-5)
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_eps = clip_eps
        self.entropy_coef = entropy_coef
        self.value_coef = value_coef
        self.ppo_epochs = ppo_epochs
        self.batch_size = batch_size

    def update(
        self,
        states: List[np.ndarray],
        actions: List[int],
        old_log_probs: List[float],
        rewards: List[float],
        values: List[float],
        dones: List[bool],
        allow_switches: Optional[List[bool]] = None,
    ) -> dict:
        if len(states) < 4:
            return {"policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0}

        scaled_rewards = [r * 0.1 for r in rewards]

        # Generalized Advantage Estimation (GAE)
        n = len(scaled_rewards)
        advantages = np.zeros(n, dtype=np.float32)
        last_gae = 0.0
        for t in reversed(range(n)):
            next_val = 0.0 if (t == n - 1 or dones[t]) else values[t + 1]
            mask = 0.0 if dones[t] else 1.0
            delta = scaled_rewards[t] + self.gamma * next_val * mask - values[t]
            last_gae = delta + self.gamma * self.gae_lambda * mask * last_gae
            advantages[t] = last_gae

        returns = advantages + np.array(values, dtype=np.float32)
        adv_mean, adv_std = advantages.mean(), advantages.std() + 1e-6
        advantages = (advantages - adv_mean) / adv_std

        states_t = torch.tensor(np.array(states, dtype=np.float32))
        actions_t = torch.tensor(actions, dtype=torch.long)
        old_lp_t = torch.tensor(old_log_probs, dtype=torch.float32)
        adv_t = torch.tensor(advantages, dtype=torch.float32)
        ret_t = torch.tensor(returns, dtype=torch.float32)
        allow_sw_t = torch.tensor(
            allow_switches if allow_switches is not None else [True] * n,
            dtype=torch.bool,
        )

        p_losses, v_losses, entropies = [], [], []
        indices = np.arange(n)

        for _ in range(self.ppo_epochs):
            np.random.shuffle(indices)
            for start in range(0, n, self.batch_size):
                mb = indices[start : start + self.batch_size]
                logits, val_pred = self.policy(states_t[mb])
                mb_allow = allow_sw_t[mb]
                if not torch.all(mb_allow):
                    logits = logits.clone()
                    logits[~mb_allow, 1] = -1e9

                dist = Categorical(logits=logits)
                new_lp = dist.log_prob(actions_t[mb])

                if torch.any(mb_allow):
                    ratio = torch.exp(new_lp[mb_allow] - old_lp_t[mb][mb_allow])
                    adv_m = adv_t[mb][mb_allow]
                    surr1 = ratio * adv_m
                    surr2 = torch.clamp(ratio, 1.0 - self.clip_eps, 1.0 + self.clip_eps) * adv_m
                    policy_loss = -torch.min(surr1, surr2).mean()
                    entropy = dist.entropy()[mb_allow].mean()
                else:
                    policy_loss = torch.tensor(0.0)
                    entropy = torch.tensor(0.0)

                value_loss = F.smooth_l1_loss(val_pred, ret_t[mb])
                loss = policy_loss + self.value_coef * value_loss - self.entropy_coef * entropy

                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.policy.parameters(), 0.5)
                self.optimizer.step()

                p_losses.append(float(policy_loss.item()))
                v_losses.append(float(value_loss.item()))
                entropies.append(float(entropy.item()))

        return {
            "policy_loss": round(float(np.mean(p_losses)), 5),
            "value_loss": round(float(np.mean(v_losses)), 5),
            "entropy": round(float(np.mean(entropies)), 5),
        }


class DQNetwork(nn.Module):
    def __init__(self, state_dim: int, action_dim: int = 2, hidden_dim: int = 64):
        super().__init__()
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.net = nn.Sequential(
            _orthogonal_init(nn.Linear(state_dim, hidden_dim)),
            nn.ReLU(),
            _orthogonal_init(nn.Linear(hidden_dim, hidden_dim)),
            nn.ReLU(),
            _orthogonal_init(nn.Linear(hidden_dim, action_dim), gain=0.1),
        )

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        return self.net(state)


class ReplayDQNAgent:
    """Double-DQN with experience replay, target network, Huber loss, and action masking."""

    def __init__(
        self,
        state_dim: int,
        action_dim: int = 2,
        lr: float = 1e-3,
        gamma: float = 0.96,
        buffer_size: int = 12000,
        batch_size: int = 64,
        target_sync_every: int = 60,
    ):
        self.q_net = DQNetwork(state_dim, action_dim)
        self.target_net = DQNetwork(state_dim, action_dim)
        self.target_net.load_state_dict(self.q_net.state_dict())
        self.optimizer = torch.optim.Adam(self.q_net.parameters(), lr=lr)
        self.gamma = gamma
        self.batch_size = batch_size
        self.target_sync_every = target_sync_every
        self.buffer: Deque[Tuple[np.ndarray, int, float, np.ndarray, bool]] = deque(maxlen=buffer_size)
        self.train_steps = 0

    @torch.no_grad()
    def select_action(
        self,
        state: np.ndarray,
        epsilon: float = 0.0,
        allow_switch: bool = True,
    ) -> int:
        if not allow_switch:
            return 0
        if random.random() < epsilon:
            return random.randint(0, 1)
        q_vals = self.q_net(torch.tensor(state, dtype=torch.float32).unsqueeze(0)).squeeze(0)
        return int(torch.argmax(q_vals).item())

    def store(self, s: np.ndarray, a: int, r: float, s_next: np.ndarray, done: bool) -> None:
        self.buffer.append((s, a, r, s_next, done))

    def train_step(self) -> float:
        if len(self.buffer) < self.batch_size:
            return 0.0
        batch = random.sample(self.buffer, self.batch_size)
        s_b, a_b, r_b, sn_b, d_b = zip(*batch)

        s_t = torch.tensor(np.array(s_b, dtype=np.float32))
        a_t = torch.tensor(a_b, dtype=torch.long).unsqueeze(1)
        r_t = torch.tensor(r_b, dtype=torch.float32)
        sn_t = torch.tensor(np.array(sn_b, dtype=np.float32))
        d_t = torch.tensor(d_b, dtype=torch.float32)

        q_pred = self.q_net(s_t).gather(1, a_t).squeeze(1)
        with torch.no_grad():
            # Double-DQN target reduces overestimation bias
            best_next_actions = self.q_net(sn_t).argmax(dim=1, keepdim=True)
            q_next = self.target_net(sn_t).gather(1, best_next_actions).squeeze(1)
            q_target = r_t + self.gamma * (1.0 - d_t) * q_next

        loss = F.smooth_l1_loss(q_pred, q_target)
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.q_net.parameters(), 1.0)
        self.optimizer.step()

        self.train_steps += 1
        if self.train_steps % self.target_sync_every == 0:
            self.target_net.load_state_dict(self.q_net.state_dict())

        return float(loss.item())
